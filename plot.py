"""Draw the figures from the files probe.py wrote.

    results/accuracy_by_layer.png               main result: accuracy at every layer
    results/accuracy_by_layer_scene_types.png   the main probe on pedestals and platforms apart
    results/examples.png                        what Marigold sees and the depth map it returns

Run:  python plot.py
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import stimuli
from probe import FEATURES, GROUPS, RESULTS, switch_layer
from stimuli import CONDITIONS

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"consistent": "#257de0", "reversed": "#f47230", "same_size": "#00b894", "all": INK}
NAME = {"consistent": "Consistent (nearer looks bigger)",
        "same_size": "Conflict: both look the same size",
        "reversed": "Conflict: farther looks bigger",
        "all": "All three kinds of image together"}
NEAR_TO_FAR = LinearSegmentedColormap.from_list("", ["#0e3d7e", "#257de0", "#84b9f3", "#e6f1fe"])
HEADING = {"x": 0.012, "ha": "left", "fontsize": 13.5, "fontweight": "bold"}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.facecolor": "white",
})


def read_table():
    """accuracy.csv as a list of dicts, with accuracies in percent."""
    with open(RESULTS / "accuracy.csv") as f:
        table = list(csv.DictReader(f))
    for t in table:
        for key in ("accuracy", "low", "high"):
            t[key] = 100 * float(t[key])
    return table


def pick(table, sets, source, condition):
    """The lines for some scene sets, one probe and one condition, in layer order."""
    return [t for t in table if t["set"] == "+".join(sets)
            and t["source"] == source and t["condition"] == condition]


def save(fig, path):
    """Save a figure, marking it as preliminary if Marigold has not seen every image yet."""
    done, total = json.loads((RESULTS / "summary.json").read_text())["images"]
    if done < total:
        fig.text(0.99, 0.985, f"PRELIMINARY: {done} of {total} images", ha="right", va="top",
                 fontsize=9, fontweight="bold", color="#b3282a")
    fig.savefig(path)
    plt.close(fig)


def mark_blocks(ax, layers, extra=()):
    """Label the x axis by U-Net block, with a hairline between blocks."""
    blocks = [name.split(".")[0] for name in layers]
    starts = [i for i, b in enumerate(blocks) if i == 0 or b != blocks[i - 1]] + [len(blocks)]
    for s in starts[1:]:
        ax.axvline(s - 0.5, color=GRID, lw=0.8, zorder=0)
    centers = [(a + b - 1) / 2 for a, b in zip(starts, starts[1:])]
    labels = [blocks[s] for s in starts[:-1]]
    ax.set_xticks(centers + [x for x, _ in extra], labels + [text for _, text in extra])


def label_turns(ax, line):
    """Name the layer with the biggest jump in accuracy and, if there is one, the switch layer."""
    layers, accuracy = [t["layer"] for t in line], [t["accuracy"] for t in line]
    jump = int(np.argmax(np.diff(accuracy))) + 1
    if accuracy[jump] - accuracy[jump - 1] > 30:
        ax.text(jump - 0.9, 62, f"biggest jump:\n{layers[jump]}", ha="right", va="center",
                fontsize=9)
    switch, _ = switch_layer([dict(t, low=t["low"] / 100, high=t["high"] / 100) for t in line])
    if switch:
        at = layers.index(switch)
        ax.annotate(f"follows the illusion\nfrom {switch} on", (at, accuracy[at]), (at, 7),
                    ha="center", va="center", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 4})


def draw_lines(ax, table, sets, source, conditions, layers):
    """Accuracy per layer with 95% intervals, then Marigold's own depth map as dots on the right.
    The consistent line is drawn wider and underneath, because the others often cover it."""
    end = len(layers) + 1.5
    ax.axhline(50, color=MUTED, lw=1.2, ls=(0, (5, 3.5)), zorder=1)
    ax.text(end + 1.2, 50, "coin flip\n50%", color=MUTED, fontsize=8.5, va="center")
    for c in conditions:
        line, wide = pick(table, sets, source, c), c == "consistent"
        x = np.arange(len(line))
        ax.fill_between(x, [t["low"] for t in line], [t["high"] for t in line],
                        color=COLOR[c], alpha=0.13, lw=0)
        ax.plot(x, [t["accuracy"] for t in line], color=COLOR[c], lw=5 if wide else 2,
                label=NAME[c], zorder=3, solid_capstyle="round", solid_joinstyle="round")
        out = pick(table, sets, "marigold_output", c)[0]
        ax.plot([end, end], [out["low"], out["high"]], color=COLOR[c], lw=2, alpha=0.45, zorder=3)
        ax.plot(end, out["accuracy"], "o", ms=13 if wide else 8, color=COLOR[c], mec="white",
                mew=1.5, zorder=4, clip_on=False)
    if source == "main":
        label_turns(ax, pick(table, sets, source, "reversed"))
    mark_blocks(ax, layers, [(end, "depth\nmap")])
    ax.set_xlim(-0.5, end + 1)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Correct about which is closer")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def show_legend(ax):
    ax.legend(loc="lower left", bbox_to_anchor=(-0.008, 1.0), ncol=3, frameon=False, fontsize=9.5,
              handlelength=1.4, columnspacing=1.8, borderaxespad=0.2)


def accuracy_by_layer(table, layers, sets, title, path):
    """The main figure: main probe on top, control probe below."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 7.6), height_ratios=[1.35, 1])
    draw_lines(top, table, sets, "main", CONDITIONS, layers)
    draw_lines(bottom, table, sets, "control", ("all",), layers)
    by_color = pick(table, sets, "color_only", "all")[0]["accuracy"]
    if abs(by_color - 50) > 10:  # worth showing only where it is not just another coin flip
        bottom.axhline(by_color, color=MUTED, lw=1.2, ls=(0, (1, 2)), zorder=1)
        bottom.text(len(layers) + 2.7, by_color + 1, f"color alone\n{by_color:.0f}%", color=MUTED,
                    fontsize=8.5, va="center")
    top.set_title("Main probe, trained only on cue-consistent images", loc="left", fontsize=11,
                  pad=30)
    show_legend(top)
    bottom.set_title("Control probe, trained where size says nothing about depth; "
                     "all three kinds of test image pooled", loc="left", fontsize=11, pad=10)
    bottom.set_xlabel("U-Net layers in the order they run, first pass", labelpad=8)
    fig.suptitle(title, **HEADING)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.2)
    save(fig, path)


def scene_types(table, layers, path):
    """The main probe again, with pedestal and platform scenes scored separately."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.4))
    titles = {"pedestal": "Pedestal scenes: a thin post down to the floor",
              "platform": "Platform scenes: a post standing on a box"}
    for ax, (kind, title) in zip(axes, titles.items()):
        draw_lines(ax, table, (kind,), "main", CONDITIONS, layers)
        ax.set_title(title, loc="left", fontsize=11, pad=30 if ax is axes[0] else 10)
    show_legend(axes[0])
    axes[1].set_xlabel("U-Net layers in the order they run, first pass", labelpad=8)
    fig.suptitle("Main probe: the two scene types end differently", **HEADING)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.2)
    save(fig, path)


def examples(path, scene=stimuli.FIRST_TEST_SCENE):
    """The first test scene of each set: image and Marigold's depth map, per condition."""
    rows = {r["name"]: r for r in json.loads((stimuli.DATA / "images.json").read_text())}
    maps, depth = {}, {}
    for chunk in sorted(FEATURES.glob("chunk_?????.npz")):
        data = np.load(chunk)
        names = [str(n) for n in data["names"]]
        depth.update(zip(names, data["depth"]))
        maps.update(zip([n for n in names if rows[n]["split"] == "test"], data["maps"]))
    side = ("left", "right")
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.8))
    for r, kind in enumerate(GROUPS["visible"]):
        for c, condition in enumerate(CONDITIONS):
            name = f"{kind}_{scene:03d}_{condition}"
            left, right = axes[r, 2 * c], axes[r, 2 * c + 1]
            left.imshow(Image.open(stimuli.DATA / "images" / f"{name}.png"))
            right.imshow(maps[name].astype(float), cmap=NEAR_TO_FAR, vmin=0, vmax=1)
            left.set_xlabel(f"really closer: {side[rows[name]['near']]}", fontsize=9, color=INK)
            says = side[int(np.argmin(depth[name]))]
            right.set_xlabel(f"Marigold says: {says}", fontsize=9, color=INK)
            if r == 0:
                left.set_title(NAME[condition], loc="left", fontsize=10, pad=8)
        axes[r, 0].set_ylabel(kind.replace("_", " "), fontsize=10, color=INK)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Example scenes and Marigold's depth map after the first pass (dark = near)",
                 **HEADING)
    fig.tight_layout(rect=(0, 0, 1, 0.98), w_pad=0.6, h_pad=1.0)
    save(fig, path)


def main():
    table = read_table()
    layers = [t["layer"] for t in pick(table, GROUPS["visible"], "main", "reversed")]
    accuracy_by_layer(table, layers, GROUPS["visible"],
                      "Probe accuracy at every layer, pedestals and platforms together",
                      RESULTS / "accuracy_by_layer.png")
    scene_types(table, layers, RESULTS / "accuracy_by_layer_scene_types.png")
    examples(RESULTS / "examples.png")
    print(f"figures written to {RESULTS}")


if __name__ == "__main__":
    main()
