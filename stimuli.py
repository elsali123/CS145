"""Forced-perspective images from a small NumPy ray-tracer.

Every scene is a box room (8 m wide, 16 m deep, 3.4 m tall) with a black-and-white checkerboard
floor (60 cm tiles) and plain gray and beige walls. Two flat-colored spheres, A (left) and
B (right), stand at different depths. The camera is 1.5 m off the floor: 518 x 518 px, 60 deg FOV.

Scene sets (what holds the spheres up):
    pedestal      a thin post down to the floor
    platform      a post standing on a box

Cue conditions (how big each sphere looks; depths, positions and colors do not change):
    consistent    both spheres are really the same size, so the nearer one looks bigger
    same_size     the farther sphere is really bigger, so both look the same size
    reversed      the farther sphere is bigger still, so the farther one looks bigger

Run:  python stimuli.py             render the whole dataset into data/
      python stimuli.py --preview   render one contact sheet into data/preview.png
"""
import argparse
import colorsys
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).parent / "data"

# Camera and room, in metres. x is right, y is up, z is into the room.
SIZE = 518
FOV_DEG = 60.0
FOCAL = (SIZE / 2) / np.tan(np.radians(FOV_DEG / 2))  # pixels
CAMERA = np.array([0.0, 1.5, 0.0])
ROOM_LO = np.array([-4.0, 0.0, -0.3])  # the camera stands 30 cm in front of the front wall
ROOM_HI = np.array([4.0, 3.4, 15.7])
TILE = 0.6

SETS = ("pedestal", "platform")
CONDITIONS = ("consistent", "same_size", "reversed")
TRAIN_SCENES, TEST_SCENES = 106, 53  # per scene set: 670 images in all
FIRST_TEST_SCENE = 201  # fixed, so changing the number of scenes never mixes the two splits

# Per-pixel object labels (A, B).
BACKGROUND, SPHERE, POST, BOX = 0, (1, 2), (3, 4), (5, 6)

# One overhead light, infinitely far away so that brightness never depends on depth.
LIGHT = np.array([0.30, 1.0, -0.45])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
AMBIENT, DIFFUSE = 0.45, 0.60
WALL_COLORS = np.array([
    [0.58, 0.58, 0.58], [0.64, 0.64, 0.64],  # left, right: gray
    [0.00, 0.00, 0.00], [0.80, 0.80, 0.78],  # floor (painted separately), ceiling
    [0.50, 0.50, 0.50], [0.82, 0.75, 0.62],  # front (behind the camera), back: beige
])
WOOD = np.array([0.50, 0.36, 0.25])
FLOOR_FACE = 2
EPS = 1e-6


# ---------------------------------------------------------------- scenes

@dataclass
class Layout:
    """A scene with everything fixed except how big the spheres are."""
    scene: int
    kind: str
    near: int           # which sphere is really closer: 0 = A (left), 1 = B (right)
    depth: tuple        # depth of each sphere's centre along the viewing axis, metres
    xy: tuple           # image position of each centre, in units of focal length
    size_mid: float     # apparent radius shared by both spheres in the same_size condition
    ratio: float        # depth of the far sphere / depth of the near sphere
    colors: tuple
    box_height: tuple


@dataclass
class Item:
    """One sphere and whatever holds it up, in world coordinates."""
    center: np.ndarray
    radius: float
    color: np.ndarray
    post_radius: float
    box_height: float   # 0 means no box
    box_half: float


def sample_layout(scene, kind, seed=0):
    """Draw a random layout. Image position, apparent size and box height are all drawn
    independently of depth, so none of them gives away which sphere is nearer."""
    rng = np.random.default_rng([seed, SETS.index(kind), scene])
    near = int(rng.integers(2))
    ratio = rng.uniform(1.3, 2.0)
    size_mid = rng.uniform(20, 28) / FOCAL
    z_mid = rng.uniform(4.3, 6.4)
    z_near, z_far = z_mid / np.sqrt(ratio), z_mid * np.sqrt(ratio)
    xy = tuple((side * rng.uniform(0.12, 0.33), rng.uniform(0.0, 0.10)) for side in (-1, 1))
    hue = rng.uniform()
    hues = (hue, (hue + rng.uniform(0.2, 0.8)) % 1.0)
    colors = tuple(colorsys.hsv_to_rgb(h, rng.uniform(0.6, 0.95), rng.uniform(0.65, 0.95))
                   for h in hues)
    boxes = tuple(rng.uniform(0.2, 0.55, size=2)) if kind == "platform" else (0.0, 0.0)
    depth = (z_near, z_far) if near == 0 else (z_far, z_near)
    return Layout(scene, kind, near, depth, xy, size_mid, ratio, colors, boxes)


def apparent_sizes(layout, condition):
    """Apparent radius (real radius / depth) of A and B. The consistent and reversed conditions
    use the same two sizes, swapped."""
    big, small = layout.size_mid * np.sqrt(layout.ratio), layout.size_mid / np.sqrt(layout.ratio)
    near, far = {"consistent": (big, small),
                 "same_size": (layout.size_mid, layout.size_mid),
                 "reversed": (small, big)}[condition]
    return (near, far) if layout.near == 0 else (far, near)


# The camera looks straight ahead, level with the floor.
RIGHT, UP, FORWARD = np.eye(3)


def build_items(layout, condition):
    """Place both spheres in the room. Posts and boxes scale with their sphere, so their width
    carries the same (possibly misleading) size cue and only floor contact shows the true depth."""
    items = []
    for i, size in enumerate(apparent_sizes(layout, condition)):
        z, (x, y) = layout.depth[i], layout.xy[i]
        radius = size * z
        center = CAMERA + z * (x * RIGHT + y * UP + FORWARD)
        items.append(Item(center, radius, np.array(layout.colors[i]), 0.13 * radius,
                          layout.box_height[i], 0.9 * radius))
    return items


# ---------------------------------------------------------------- ray-tracer

def camera_rays(supersample):
    """One ray per (sub)pixel. Directions have length 1 along the viewing axis, so the distance
    travelled along a ray is the usual depth-map depth."""
    n = SIZE * supersample
    ticks = ((np.arange(n) + 0.5) / supersample - SIZE / 2) / FOCAL
    x, y = np.meshgrid(ticks, -ticks)
    return (x[..., None] * RIGHT + y[..., None] * UP + FORWARD).reshape(-1, 3)


def hit_quadratic(a, b, c):
    """Both roots of a t^2 + 2 b t + c = 0, inf where there are none."""
    disc = b * b - a * c
    root = np.sqrt(np.maximum(disc, 0))
    miss = disc <= 0
    return np.where(miss, np.inf, (-b - root) / a), np.where(miss, np.inf, (-b + root) / a)


def hit_sphere(o, d, item):
    oc = o - item.center
    t, _ = hit_quadratic((d * d).sum(-1), (d * oc).sum(-1), (oc * oc).sum(-1) - item.radius ** 2)
    return np.where(t > EPS, t, np.inf)


def hit_post(o, d, item):
    """A vertical cylinder from the box top (or the floor) up into the sphere."""
    ox, oz = o[..., 0] - item.center[0], o[..., 2] - item.center[2]
    dx, dz = d[..., 0], d[..., 2]
    best = np.inf
    roots = hit_quadratic(dx * dx + dz * dz, ox * dx + oz * dz,
                          ox * ox + oz * oz - item.post_radius ** 2)
    for t in roots:
        with np.errstate(invalid="ignore"):
            y = o[..., 1] + t * d[..., 1]
            ok = (t > EPS) & (y >= item.box_height) & (y <= item.center[1])
        best = np.minimum(best, np.where(ok, t, np.inf))
    return best


def slabs(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (lo - o) / d, (hi - o) / d
    return np.fmin(t0, t1), np.fmax(t0, t1)


def hit_box(o, d, item):
    if item.box_height == 0:
        return np.inf
    x, _, z = item.center
    lo = np.array([x - item.box_half, 0.0, z - item.box_half])
    hi = np.array([x + item.box_half, item.box_height, z + item.box_half])
    enter, leave = slabs(o, d, lo, hi)
    enter, leave = enter.max(-1), leave.min(-1)
    return np.where((leave >= enter) & (enter > EPS), enter, np.inf)


def trace(layout, condition, supersample=1):
    """Follow every ray to the first thing it hits: depth, object label, wall index, rays."""
    d = camera_rays(supersample)
    _, leave = slabs(CAMERA, d, ROOM_LO, ROOM_HI)
    axis = leave.argmin(-1)
    depth = leave.min(-1)
    face = 2 * axis + (np.take_along_axis(d, axis[:, None], -1)[:, 0] > 0)
    label = np.zeros(len(d), np.uint8)
    for i, item in enumerate(build_items(layout, condition)):
        for tag, hit in ((SPHERE[i], hit_sphere), (POST[i], hit_post), (BOX[i], hit_box)):
            t = hit(CAMERA, d, item)
            first = t < depth
            depth = np.where(first, t, depth)
            label[first] = tag
    return depth, label, face, d


def render(layout, condition, supersample=3):
    """Returns the image (uint8 RGB), the object label map, and the true depth map."""
    depth, label, face, d = trace(layout, condition, supersample)
    items = build_items(layout, condition)
    p = CAMERA + depth[:, None] * d

    color = WALL_COLORS[face]
    floor = (label == BACKGROUND) & (face == FLOOR_FACE)
    tiles = (np.floor(p[floor, 0] / TILE) + np.floor(p[floor, 2] / TILE)) % 2
    color[floor] = np.where(tiles[:, None] == 0, 0.95, 0.06)

    normal = np.zeros_like(p)
    normal[floor, 1] = 1.0
    for i, item in enumerate(items):
        on = label == SPHERE[i]
        normal[on] = (p[on] - item.center) / item.radius
        color[on] = item.color
        on = label == POST[i]
        normal[on] = (p[on] - item.center) * [1, 0, 1] / item.post_radius
        color[on] = WOOD
        on = label == BOX[i]
        middle = np.array([item.center[0], item.box_height / 2, item.center[2]])
        half = np.array([item.box_half, max(item.box_height, EPS) / 2, item.box_half])
        q = (p[on] - middle) / half  # the face that was hit is the axis where |q| is 1
        side = np.abs(q).argmax(-1)
        normal[np.flatnonzero(on), side] = np.sign(np.take_along_axis(q, side[:, None], -1)[:, 0])
        color[on] = WOOD

    # Walls are plain. The floor and the objects get light from the lamp unless it is blocked.
    lit = np.flatnonzero(floor | (label != BACKGROUND))
    facing = np.maximum(normal[lit] @ LIGHT, 0)
    # Start just off the surface. The offset scales with depth so that it leaves no depth cue.
    start = p[lit] + 5e-4 * depth[lit, None] * normal[lit]
    blocked = np.zeros(len(lit), bool)
    for item in items:
        for hit in (hit_sphere, hit_post, hit_box):
            blocked |= np.isfinite(hit(start, LIGHT[None], item))
    color[lit] *= (AMBIENT + DIFFUSE * facing * ~blocked)[:, None]

    n, s = SIZE, supersample
    image = color.reshape(n, s, n, s, 3).mean((1, 3))
    middle = (slice(s // 2, None, s),) * 2
    return (np.round(image.clip(0, 1) * 255).astype(np.uint8),
            label.reshape(n * s, n * s)[middle], depth.reshape(n * s, n * s)[middle])


# ---------------------------------------------------------------- dataset

def image_list():
    """Every image in the dataset as (split, kind, scene, condition).

    Training scenes are always rendered cue-consistent (for the main probe). Two thirds of them
    are also rendered in one conflict condition (for the control probe). Test scenes are rendered
    in all three conditions. No scene is in both splits. The order mixes sets and splits, so the
    first part of the list is always a balanced, smaller version of the whole dataset."""
    out = []
    for step in range(max(TEST_SCENES, (TRAIN_SCENES + 1) // 2)):
        for kind in SETS:
            for scene in range(2 * step, min(2 * step + 2, TRAIN_SCENES)):
                out.append(("train", kind, scene, "consistent"))
                if CONDITIONS[scene % 3] != "consistent":
                    out.append(("train", kind, scene, CONDITIONS[scene % 3]))
            if step < TEST_SCENES:
                out += [("test", kind, FIRST_TEST_SCENE + step, c) for c in CONDITIONS]
    return out


def render_to_disk(job):
    split, kind, scene, condition = job
    name = f"{kind}_{scene:03d}_{condition}"
    layout = sample_layout(scene, kind)
    image, label, depth = render(layout, condition)
    Image.fromarray(image).save(DATA / "images" / f"{name}.png")
    Image.fromarray(label).save(DATA / "labels" / f"{name}.png")
    on = [label == tag for tag in SPHERE]
    return {"name": name, "split": split, "set": kind, "scene": scene, "condition": condition,
            "near": layout.near, "ratio": layout.ratio,
            "depth": [float(depth[m].mean()) for m in on],      # mean over the visible surface
            "center_depth": [float(z) for z in layout.depth],
            "area": [int(m.sum()) for m in on]}


def preview():
    """One scene from each set (rows) in each condition (columns)."""
    rows = []
    for kind in SETS:
        layout = sample_layout(1, kind)
        rows.append(np.hstack([render(layout, c)[0] for c in CONDITIONS]))
    DATA.mkdir(exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(DATA / "preview.png")


def main():
    parser = argparse.ArgumentParser(description="Render the forced-perspective dataset.")
    parser.add_argument("--preview", action="store_true", help="only render a contact sheet")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.preview:
        return preview()
    for folder in ("images", "labels"):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    jobs = image_list()
    with Pool(args.workers) as pool:
        rows = []
        for row in pool.imap(render_to_disk, jobs, chunksize=4):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(jobs)} images", flush=True)
    (DATA / "images.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {len(rows)} images to {DATA}")


if __name__ == "__main__":
    main()
