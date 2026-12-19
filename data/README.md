# Data

This project uses no downloaded dataset and no private data. The data come from two places:

1. **Images I generate.** Every image is synthetic. A small NumPy ray-tracer, `stimuli.py`, draws them.
2. **The Marigold depth model,** which `extract.py` downloads from Hugging Face.

None of the data are committed, because they are large and anyone can regenerate them. To make all of them and rerun the analysis, run this from the top folder of the repository:

```
pip install -r requirements.txt     # Python 3.13
bash reproduce.sh
```

The parts below explain each step and what it writes.

## 1. Synthetic images: `python stimuli.py`

This step takes about 8 minutes and writes about 15 MB into this folder. It is fully deterministic: the same code always draws the same 670 images, pixel for pixel.

Each scene is a room with a checkerboard floor and two colored spheres, A (left) and B (right), at different depths. They stand on a thin post (`pedestal` scenes) or on a post on a box (`platform` scenes). Each scene is drawn in up to three versions, and only the sphere sizes change between them:

- `consistent`: the nearer sphere looks bigger.
- `same_size`: both spheres look the same size.
- `reversed`: the farther sphere looks bigger.

Scenes are split into training scenes (0 to 105) and test scenes (201 to 253), so no scene is in both. Training scenes are always drawn `consistent`, and two thirds of them are also drawn in one conflict version. Test scenes are drawn in all three versions. That makes 352 training images and 318 test images.

| File | Contents |
|---|---|
| `images/<set>_<scene>_<condition>.png` | the 518 x 518 RGB image |
| `labels/<same name>.png` | label for each pixel: 0 background, 1 and 2 spheres A and B, 3 and 4 their posts, 5 and 6 their boxes |
| `images.json` | one entry per image, described below |
| `preview.png` | one sample scene per set (made only by `python stimuli.py --preview`) |

Fields in `images.json`:

| Field | Meaning |
|---|---|
| `name`, `split`, `set`, `scene`, `condition` | which image this is (`split` is `train` or `test`) |
| `near` | which sphere is really closer: 0 = A, 1 = B |
| `ratio` | depth of the far sphere divided by depth of the near one |
| `depth` | true depth of A and B in metres, averaged over each sphere's visible surface (the probes learn this) |
| `center_depth` | depth of each sphere's center, in metres |
| `area` | number of pixels each sphere covers |

## 2. Marigold model

The model is [Marigold Depth v1.1](https://huggingface.co/prs-eth/marigold-depth-v1-1) (`prs-eth/marigold-depth-v1-1`). The first time `extract.py` runs, it downloads the half-precision weights (about 2.6 GB) into `models/marigold-depth-v1-1/`. Downloading it needs no account or API key. The model's license and paper are listed on its Hugging Face page.

## 3. Layer features: `python extract.py`

This step runs Marigold once on every image and keeps what each of the U-Net's 39 layers holds for each sphere. Its output, about 160 MB, goes into `features/` in the top folder:

| File | Contents |
|---|---|
| `features/chunk_NNNNN.npz` | 25 images per file. `features` (image x sphere x channels of all 39 layers, float16); `depth`: Marigold's own depth for each sphere (test images only); `maps`: Marigold's 192 x 192 depth map for each test image; `names` |
| `features/layers.json` | each layer's name and number of channels, in the order the layers run |

The step takes about 1.5 hours on an Apple-silicon Mac. It also runs on an NVIDIA GPU or on a CPU (the CPU is much slower), but other hardware can change the last digits of the numbers. It saves every 25 images, so if it is stopped, running it again carries on where it left off.

## 4. Results

`probe.py`, `plot.py` and `slides.py` read the files above and write `results/`. Those files are small, so they are committed.
