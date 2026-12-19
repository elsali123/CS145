"""Run Marigold on every image and record what each U-Net layer holds for each sphere.

Marigold encodes the image, then uses its U-Net to turn random noise into a depth map. For every
U-Net layer, the layer's activation map is averaged over the pixels of each sphere. That gives one
feature vector per sphere and layer, which is what the probes are trained on. For test images,
Marigold's own depth map is averaged over each sphere the same way.

By default Marigold runs the U-Net four times (passes), feeding its latest depth guess back in each
time. Only the first pass is run here. Its depth input is pure noise, so anything a layer knows
about depth was worked out from the image, not copied from an earlier guess.

This is the slow step (about 1.5 hours on an Apple-silicon Mac). It saves every 25 images and can
be stopped at any time: running it again carries on from the last save, and probe.py works on
however many images are done. The first run downloads Marigold (2.6 GB) into models/.

Run:  python extract.py               all images
      python extract.py --limit 100   only the first 100
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import MarigoldDepthPipeline
from huggingface_hub import snapshot_download
from PIL import Image

import stimuli

ROOT = Path(__file__).parent
MODEL = ROOT / "models" / "marigold-depth-v1-1"
MODEL_ID = "prs-eth/marigold-depth-v1-1"  # on Hugging Face
OUT = ROOT / "features"
RESOLUTION = 768   # Marigold's default working resolution
CHUNK = 25         # images per output file
DEPTH_SIZE = 192   # side of the depth maps kept on disk


def download_marigold():
    """Fetch the half-precision weights and the configs, if they are not on disk yet."""
    if not (MODEL / "model_index.json").exists():
        snapshot_download(MODEL_ID, local_dir=MODEL,
                          allow_patterns=["*.json", "*.txt", "*.fp16.safetensors"])


def pick_device():
    """The results were made on an Apple GPU (mps) in half precision. Other machines work too,
    but their numbers can differ slightly."""
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def load_marigold(device, dtype):
    pipe = MarigoldDepthPipeline.from_pretrained(MODEL, variant="fp16", dtype=dtype,
                                                 local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    tokens = pipe.tokenizer("", padding="do_not_pad", return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        pipe.empty_text_embedding = pipe.text_encoder(tokens)[0].to(dtype)
    pipe.text_encoder = None  # Marigold always uses the empty prompt
    return pipe


def unet_layers(unet):
    """Every residual and attention layer of the U-Net, in the order they run."""
    layers = [("in", unet.conv_in)]

    def add(prefix, block):
        attentions = getattr(block, "attentions", None) or []
        for j, res in enumerate(block.resnets):
            layers.append((f"{prefix}.res{j + 1}", res))
            if j < len(attentions):
                layers.append((f"{prefix}.attn{j + 1}", attentions[j]))

    for i, block in enumerate(unet.down_blocks):
        add(f"down{i + 1}", block)
    add("mid", unet.mid_block)
    for i, block in enumerate(unet.up_blocks):
        add(f"up{i + 1}", block)
    return layers


class SpherePooler:
    """Hooks every layer and averages its activation map over each sphere."""

    def __init__(self, unet):
        self.names = []
        self.masks = None
        self.pooled = []
        for name, module in unet_layers(unet):
            self.names.append(name)
            module.register_forward_hook(self.hook)

    def set_masks(self, masks):
        """masks: (2, RESOLUTION, RESOLUTION), one per sphere, 1 inside the sphere."""
        self.masks, self.weights = masks, {}

    def hook(self, module, inputs, output):
        maps = output if torch.is_tensor(output) else output[0]
        maps = maps[0].float()                                      # channels, height, width
        size = maps.shape[-1]
        if size not in self.weights:
            # Share of each cell covered by the sphere, scaled to sum to 1.
            w = F.avg_pool2d(self.masks[None], RESOLUTION // size)[0]
            self.weights[size] = w / w.sum((1, 2), keepdim=True)
        self.pooled.append(torch.einsum("chw,ohw->oc", maps, self.weights[size]))

    def take(self):
        """The features collected in one pass: 2 spheres x all layers' channels side by side."""
        out = torch.cat(self.pooled, dim=1)
        self.widths = [p.shape[1] for p in self.pooled]
        self.pooled = []
        return out


@torch.no_grad()
def run_marigold(pipe, image, seed, decode=True):
    """The first pass of Marigold's standard inference loop. Returns its depth map, scaled 0 (near)
    to 1 (far), at RESOLUTION x RESOLUTION. Decoding the depth map takes about as long as all the
    rest, so it can be skipped when only the layers are needed."""
    device, dtype = pipe.unet.device, pipe.unet.dtype
    pixels, _, _ = pipe.image_processor.preprocess(image, RESOLUTION, "bilinear", device, dtype)
    size = RESOLUTION // 8
    noise = torch.randn((1, 4, size, size), generator=torch.Generator().manual_seed(seed))
    image_latent, noise = pipe.prepare_latents(pixels, noise.to(device, dtype), None, 1, 1)
    pipe.scheduler.set_timesteps(1, device=device)
    t = pipe.scheduler.timesteps[0]
    out = pipe.unet(torch.cat([image_latent, noise], 1), t,
                    encoder_hidden_states=pipe.empty_text_embedding, return_dict=False)[0]
    if not decode:
        return None
    guess = pipe.scheduler.step(out, t, noise).pred_original_sample
    return pipe.decode_prediction(guess)[0, 0]


def noise_seed(row):
    """The three versions of a scene share the same starting noise."""
    return zlib.crc32(f"{row['set']}_{row['scene']}".encode())


def sphere_masks(name, device):
    label = torch.from_numpy(np.array(Image.open(stimuli.DATA / "labels" / f"{name}.png")))
    masks = torch.stack([(label == tag).float() for tag in stimuli.SPHERE])
    return F.interpolate(masks[None], size=(RESOLUTION, RESOLUTION), mode="nearest")[0].to(device)


def process(pipe, pooler, row):
    """Features (spheres, channels). For test images also Marigold's depth on each sphere and its
    depth map, reduced in size."""
    masks = sphere_masks(row["name"], pipe.unet.device)
    pooler.set_masks(masks)
    image = Image.open(stimuli.DATA / "images" / f"{row['name']}.png").convert("RGB")
    depth_map = run_marigold(pipe, image, noise_seed(row), decode=row["split"] == "test")
    features = pooler.take().cpu().numpy().astype(np.float16)
    if depth_map is None:
        return features, np.full(2, np.nan, np.float32), None
    depth_map = depth_map.float()
    on_sphere = torch.einsum("hw,ohw->o", depth_map, masks) / masks.sum((1, 2))
    small = F.interpolate(depth_map[None, None].cpu(), size=(DEPTH_SIZE, DEPTH_SIZE), mode="area")
    return (features, on_sphere.cpu().numpy().astype(np.float32),
            small[0, 0].numpy().astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description="Extract per-sphere features from Marigold.")
    parser.add_argument("--limit", type=int, help="only process this many images")
    args = parser.parse_args()
    rows = json.loads((stimuli.DATA / "images.json").read_text())[:args.limit]
    OUT.mkdir(exist_ok=True)
    download_marigold()
    device, dtype = pick_device()
    pipe = load_marigold(device, dtype)
    pooler = SpherePooler(pipe.unet)

    start, done = time.time(), 0
    for first in range(0, len(rows), CHUNK):
        path = OUT / f"chunk_{first:05d}.npz"
        chunk = rows[first:first + CHUNK]
        if path.exists() and list(np.load(path)["names"]) == [row["name"] for row in chunk]:
            continue
        features, depth, maps = zip(*[process(pipe, pooler, row) for row in chunk])
        if not all(np.isfinite(f).all() for f in features):
            raise RuntimeError(f"Marigold produced NaN or inf features in {path.name}")
        maps = np.array([m for m in maps if m is not None], np.float16)  # test images only
        partial = path.with_suffix(".tmp.npz")
        np.savez(partial, features=np.stack(features), depth=np.stack(depth),
                 maps=maps.reshape(-1, DEPTH_SIZE, DEPTH_SIZE),
                 names=np.array([row["name"] for row in chunk]))
        partial.rename(path)
        layers = {"names": pooler.names, "widths": pooler.widths}
        (OUT / "layers.json").write_text(json.dumps(layers))
        if device == "mps":
            torch.mps.empty_cache()
        done += len(chunk)
        pace = (time.time() - start) / done
        left = (len(rows) - first - len(chunk)) * pace / 60
        print(f"{first + len(chunk)}/{len(rows)} images, {pace:.1f} s each, "
              f"about {left:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
