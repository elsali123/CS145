"""Draw slide-sized versions of the results: large text, one message per picture.

    results/slides/1_setup.png                one pedestal scene in its three versions
    results/slides/1_setup_platforms.png      the same for a platform scene
    results/slides/2_marigold_is_fooled.png   Marigold's own depth map, and how often it is right
    results/slides/3_layer_by_layer.png       the main result
    results/slides/4_scene_types.png          pedestals and platforms apart
    results/slides/5_control_probe.png        where the true depth can still be read

Each picture fits under the title of a 16:9 slide. The numbers come from probe.py.

Run:  python slides.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import stimuli
from plot import COLOR, GRID, MUTED, NAME, NEAR_TO_FAR, pick, read_table
from probe import FEATURES, GROUPS, RESULTS
from stimuli import CONDITIONS

OUT = RESULTS / "slides"
SCENE = stimuli.FIRST_TEST_SCENE  # the examples are simply the first test scene
WIDE, TALL = 12.4, 5.6            # inches
LAST = 39                         # layers are numbered 1 to 39 in the order they run
NUMBERED = [1, 5, 10, 15, 20, 25, 30, 35, LAST]  # the layer numbers written under the axis
END = LAST + 2.5                  # right end of the layer axis, with room for a number

plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "figure.constrained_layout.h_pad": 0.08})
ON_WHITE = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # keeps lines off the text


def load_image(kind, condition):
    return Image.open(stimuli.DATA / "images" / f"{kind}_{SCENE}_{condition}.png")


def load_depth_map(name):
    """Marigold's depth map for one test image, and the depth it gives each sphere."""
    rows = json.loads((stimuli.DATA / "images.json").read_text())
    split = {r["name"]: r["split"] for r in rows}
    for path in FEATURES.glob("chunk_?????.npz"):
        data = np.load(path)
        names = [str(n) for n in data["names"]]
        if name in names:
            tested = [n for n in names if split[n] == "test"]
            return data["maps"][tested.index(name)].astype(float), data["depth"][names.index(name)]
    raise SystemExit(f"no depth map for {name}; run extract.py first")


def tag_spheres(ax, kind, condition, texts):
    """Write a short text above each sphere."""
    label = np.array(Image.open(stimuli.DATA / "labels" / f"{kind}_{SCENE}_{condition}.png"))
    for tag, text in zip(stimuli.SPHERE, texts):
        y, x = np.nonzero(label == tag)
        ax.text(x.mean(), y.min() - 12, text, ha="center", va="bottom", fontsize=15,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def true_distances(kind):
    """"near" or "far" and the true distance, for the left and the right sphere."""
    layout = stimuli.sample_layout(SCENE, kind)
    return [f"{'near' if i == layout.near else 'far'}: {z:.1f} m"
            for i, z in enumerate(layout.depth)]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


# ---------------------------------------------------------------- the layer axis

def layer_axis(ax, middle="middle"):
    """Percent correct against layer number: a tick for every layer, a row of layer numbers, and
    the parts of the U-Net named underneath."""
    for x in (15.5, 18.5):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    ax.axhline(50, color=MUTED, lw=1.5, ls=(0, (5, 3.5)), zorder=1)
    ax.set_xticks(NUMBERED + [8, 17, 29],
                  NUMBERED + ["\nencoder", f"\n{middle}", "\ndecoder"])
    ax.set_xticks(range(1, LAST + 1), minor=True)
    ax.xaxis.remove_overlapping_locs = False  # keep the ticks of the numbered layers too
    ax.tick_params(axis="x", which="minor", length=4, width=1, color=MUTED)
    ax.tick_params(axis="x", which="major", pad=7)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(0, END)
    ax.set_ylim(-4, 104)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def draw(ax, table, sets, source, condition):
    """One line: the accuracy at every layer."""
    accuracy = [t["accuracy"] for t in pick(table, sets, source, condition)]
    ax.plot(range(1, LAST + 1), accuracy, color=COLOR[condition],
            lw=7 if condition == "consistent" else 3, zorder=3, solid_capstyle="round",
            solid_joinstyle="round")
    return accuracy


def name_layers(ax):
    ax.set_xlabel("Layers of Marigold's U-Net, first to last", color=MUTED)


def name_line(ax, condition, y, x=0.9):
    """The name of a line next to a short stroke in its color."""
    ax.plot([x, x + 1.4], [y, y], color=COLOR[condition], lw=5, solid_capstyle="round")
    ax.text(x + 2, y, NAME[condition], va="center")


def coin_flip(ax):
    ax.text(END + 0.3, 50, "coin\nflip", color=MUTED, fontsize=14, va="center")


# ---------------------------------------------------------------- the pictures

def setup(kind, name):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 4.9), layout="constrained")
    for ax, condition in zip(axes, CONDITIONS):
        ax.imshow(load_image(kind, condition))
        tag_spheres(ax, kind, condition, true_distances(kind))
        title, _, detail = NAME[condition].replace(" (", ": ").rstrip(")").partition(": ")
        ax.set_title(f"{title}\n", fontweight="bold")
        ax.text(0.5, 1.03, detail, transform=ax.transAxes, ha="center", va="bottom")
        bare(ax)
    save(fig, name)


def marigold_is_fooled(table):
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(WIDE, 4.9), layout="constrained",
                                              width_ratios=[1, 1, 1])
    left.imshow(load_image("pedestal", "reversed"))
    tag_spheres(left, "pedestal", "reversed", true_distances("pedestal"))
    left.set_title("What Marigold sees")
    bare(left)
    depth_map, on_sphere = load_depth_map(f"pedestal_{SCENE}_reversed")
    middle.imshow(depth_map, cmap=NEAR_TO_FAR, vmin=0, vmax=1, interpolation="bilinear",
                  extent=(0, stimuli.SIZE, stimuli.SIZE, 0))
    says = ["nearer" if i == int(np.argmin(on_sphere)) else "farther" for i in range(2)]
    tag_spheres(middle, "pedestal", "reversed", says)
    middle.set_title("Its depth map (dark = near)")
    bare(middle)

    sets = GROUPS["visible"]
    for y, condition in zip((2, 1, 0), CONDITIONS):
        t = pick(table, sets, "marigold_output", condition)[0]
        right.barh(y, t["accuracy"], height=0.36, color=COLOR[condition])
        right.text(0, y + 0.25, NAME[condition], va="bottom", fontsize=15, bbox=ON_WHITE, zorder=4)
        right.text(t["accuracy"] + 2, y, f"{t['accuracy']:.0f}%", va="center", fontsize=18,
                   fontweight="bold")
    right.plot([50, 50], [-0.3, 2.2], color=MUTED, lw=1.5, ls=(0, (5, 3.5)), zorder=3)
    right.text(50, -0.36, "coin flip", ha="center", va="top", color=MUTED, fontsize=14)
    right.set_xlim(0, 122)
    right.set_ylim(-0.6, 2.75)
    right.set_box_aspect(1)
    right.set_title("How often it gets the order right")
    bare(right)
    save(fig, "2_marigold_is_fooled.png")


def layer_by_layer(table):
    fig, ax = plt.subplots(figsize=(WIDE, TALL), layout="constrained")
    sets = GROUPS["visible"]
    layer_axis(ax)
    draw(ax, table, sets, "main", "consistent")
    draw(ax, table, sets, "main", "same_size")
    accuracy = draw(ax, table, sets, "main", "reversed")
    for condition, y in zip(CONDITIONS, (33, 22, 11)):
        name_line(ax, condition, y, x=23.9)
    jump = int(np.argmax(np.diff(accuracy))) + 1
    peak = int(np.argmax(accuracy))
    ax.text(jump + 0.3, 63, f"layer {jump + 1}:\n{accuracy[jump - 1]:.0f}% to "
            f"{accuracy[jump]:.0f}%", ha="right", va="center", bbox=ON_WHITE, zorder=2)
    ax.text(peak + 1.5, accuracy[peak] + 1, f"{accuracy[peak]:.0f}%", va="bottom")
    ax.text(LAST + 0.1, accuracy[-1] + 1, f"{accuracy[-1]:.0f}%", va="bottom", ha="left",
            bbox=ON_WHITE, zorder=2)
    coin_flip(ax)
    ax.set_ylabel("Correct about which is closer")
    name_layers(ax)
    save(fig, "3_layer_by_layer.png")


def scene_types(table):
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, TALL), layout="constrained", sharey=True)
    for ax, kind in zip(axes, GROUPS["visible"]):
        layer_axis(ax, middle="mid")
        accuracy = draw(ax, table, (kind,), "main", "reversed")
        picture = ax.inset_axes((1.2, 54, 20, 46), transform=ax.transData)
        picture.imshow(np.array(load_image(kind, "reversed"))[120:518, 60:458])
        picture.set_anchor("W")
        bare(picture)
        peak = int(np.argmax(accuracy))
        ax.text(peak + 1.8, min(accuracy[peak] + 1, 91), f"{accuracy[peak]:.0f}%", va="bottom")
        if kind == "platform":  # only this line gets a number at its end
            ax.text(LAST - 0.4, accuracy[-1] - 3, f"{accuracy[-1]:.0f}%", ha="right", va="top",
                    bbox=ON_WHITE, zorder=2)
        ax.set_title(kind.capitalize() + "s", fontweight="bold")
    coin_flip(axes[1])
    axes[0].set_ylabel("Correct about which is closer")
    fig.supxlabel("Layers of Marigold's U-Net, first to last", color=MUTED, fontsize=16)
    save(fig, "4_scene_types.png")


def control_probe(table):
    fig, ax = plt.subplots(figsize=(WIDE, TALL), layout="constrained")
    sets = GROUPS["visible"]
    layer_axis(ax)
    accuracy = draw(ax, table, sets, "control", "all")
    # a layer counts once its whole 95% interval is above what sphere color alone gets
    by_color = pick(table, sets, "color_only", "all")[0]["accuracy"]
    lines = pick(table, sets, "control", "all")
    first = next(i for i, t in enumerate(lines) if t["low"] > by_color)
    ax.annotate(f"true depth readable\nfrom layer {first + 1} on", (first + 1, accuracy[first]),
                (first + 0.4, 94), ha="right", va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.2, "shrinkB": 6})
    ax.text(LAST - 0.3, 92, f"last layer: {accuracy[-1]:.0f}%", ha="right", va="top")
    coin_flip(ax)
    ax.set_ylabel("Correct, all images together")
    name_layers(ax)
    save(fig, "5_control_probe.png")


def main():
    done, total = json.loads((RESULTS / "summary.json").read_text())["images"]
    if done < total:
        raise SystemExit(f"only {done} of {total} images are done; finish extract.py first")
    OUT.mkdir(exist_ok=True)
    table = read_table()
    setup("pedestal", "1_setup.png")
    setup("platform", "1_setup_platforms.png")
    marigold_is_fooled(table)
    layer_by_layer(table)
    scene_types(table)
    control_probe(table)
    print(f"slide figures written to {OUT}")


if __name__ == "__main__":
    main()
