"""Train linear probes on Marigold's layers and ask each layer which sphere is closer.

A probe is a ridge regression from one sphere's feature vector (one layer) to that sphere's true
depth in metres. To answer "which is closer", the probe predicts a depth for A and for B
separately, and the smaller prediction wins. There is a separate probe for every layer, and two
kinds of probe that differ only in their training images:

    main      trained only on cue-consistent images
    control   trained on the same scenes, but a third of them are rendered cue-consistent, a
              third same_size and a third reversed. Across that mix, looking bigger says nothing
              about being closer, so this probe cannot get by on size. If it finds the true depth
              in a layer where the main probe fails, the layer still holds the true depth.

Both use the same number of images and are tested on the same scenes, which neither trained on.

How a layer is judged (fixed before looking at any results):
    main probe, accuracy on reversed images
        follows the true depth   the 95% interval is entirely above 50%
        follows the illusion     the 95% interval is entirely below 50%
        switch layer             the first layer that follows the illusion, as does every layer
                                 after it, with at least one earlier layer following the truth
    control probe, accuracy on all test images (equal thirds of the three conditions)
        holds the true depth     the 95% interval is entirely above 50%
        Pooling matters: an answer based only on size, whichever way round, is right on one of
        consistent and reversed and wrong on the other, so it cannot beat 50% overall.

Added after seeing the results:
    color_only   the control probe given nothing but each sphere's color. Colors were drawn at
                  random, but in the platform test scenes they happen to line up with depth, so
                  even this beats 50%. A layer only shows that it holds the true depth if it also
                  beats this score.
    scene types   pedestal and platform scenes are also judged separately, by the same rule,
                  because the layers treat them differently.

Run:  python probe.py     writes results/accuracy.csv, summary.json and predictions.npz
"""
import csv
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import stimuli
from stimuli import CONDITIONS

ROOT = Path(__file__).parent
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
GROUPS = {"visible": ("pedestal", "platform")}  # the scene sets that get probes
PROBES = ("main", "control")
PENALTIES = np.logspace(0, 6, 7)
JOBS = 6


# ---------------------------------------------------------------- data

def load():
    """Everything extract.py has finished so far, in the order of data/images.json, without the
    scene sets that no group uses."""
    rows = json.loads((stimuli.DATA / "images.json").read_text())
    total = sum(r["set"] in sum(GROUPS.values(), ()) for r in rows)
    chunks = [np.load(p) for p in sorted(FEATURES.glob("chunk_?????.npz"))]
    names = [str(n) for c in chunks for n in c["names"]]
    rows = rows[:len(names)]
    if not names or names != [r["name"] for r in rows]:
        raise SystemExit("features do not match data/images.json; run extract.py first")
    layers = json.loads((FEATURES / "layers.json").read_text())
    features = np.concatenate([c["features"] for c in chunks])  # image, sphere, channel
    depth = np.concatenate([c["depth"] for c in chunks])        # image, sphere
    maps = np.concatenate([c["maps"] for c in chunks])          # test image, y, x
    used = [r["set"] in sum(GROUPS.values(), ()) for r in rows]
    used_maps = [u for u, r in zip(used, rows) if r["split"] == "test"]
    rows = [r for u, r in zip(used, rows) if u]
    if len(rows) < total:
        print(f"PARTIAL RUN: only {len(rows)} of {total} images have features so far")
    return rows, total, layers, features[used], depth[used], maps[used_maps]


def training_images(rows, sets, probe):
    """Indices of the images a probe trains on: one image per training scene."""
    def wanted(scene):
        return "consistent" if probe == "main" else CONDITIONS[scene % 3]
    return [i for i, r in enumerate(rows)
            if r["split"] == "train" and r["set"] in sets and r["condition"] == wanted(r["scene"])]


def test_images(rows, sets):
    return [i for i, r in enumerate(rows) if r["split"] == "test" and r["set"] in sets]


# ---------------------------------------------------------------- probes

def fit_predict(x_train, y_train, image_ids, x_test):
    """Ridge regression on standardised features. The penalty is picked by 5-fold
    cross-validation that keeps the two spheres of an image in the same fold."""
    folds = list(GroupKFold(5).split(x_train, y_train, image_ids))
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=PENALTIES, cv=folds))
    return model.fit(x_train, y_train).predict(x_test)


def run_probes(rows, layers, features):
    """Predicted depth of both spheres in every test image, per (group, probe, layer)."""
    y = np.array([r["depth"] for r in rows])
    edges = np.concatenate([[0], np.cumsum(layers["widths"])])
    keys = [(group, probe, k) for group in GROUPS for probe in PROBES
            for k in range(len(layers["names"]))]

    def job(group, probe, k):
        train = training_images(rows, GROUPS[group], probe)
        x = features[:, :, edges[k]:edges[k + 1]]
        x_train, x_test = (x[on].reshape(-1, x.shape[-1]).astype(np.float32)
                           for on in (train, test_images(rows, GROUPS[group])))
        return delayed(fit_predict)(x_train, y[train].reshape(-1), np.repeat(train, 2), x_test)

    predictions = Parallel(n_jobs=JOBS, verbose=1)(job(*key) for key in keys)
    return {key: pred.reshape(-1, 2) for key, pred in zip(keys, predictions)}


def color_only(rows, group):
    """Predicted depths from the control probe when it is given only each sphere's color."""
    y = np.array([r["depth"] for r in rows])
    x = np.array([stimuli.sample_layout(r["scene"], r["set"]).colors for r in rows])
    train, test = training_images(rows, GROUPS[group], "control"), test_images(rows, GROUPS[group])
    return fit_predict(x[train].reshape(-1, 3), y[train].reshape(-1), np.repeat(train, 2),
                       x[test].reshape(-1, 3)).reshape(-1, 2)


# ---------------------------------------------------------------- scoring

def wilson(share, n, z=1.96):
    """95% interval for an accuracy measured on n independent scenes."""
    d = 1 + z * z / n
    mid = (share + z * z / (2 * n)) / d
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def score(pred, truth, scenes):
    """Accuracy at "which is closer", and how much of the true depth gap is recovered:
    1 = all of it, 0 = both spheres put at the same depth, below 0 = order flipped.
    Versions of the same scene are not independent, so the interval counts each scene once."""
    gap, true_gap = pred[:, 1] - pred[:, 0], truth[:, 1] - truth[:, 0]
    accuracy = float(((gap > 0) == (true_gap > 0)).mean())
    low, high = wilson(accuracy, len(set(scenes)))
    return {"images": len(gap), "accuracy": accuracy, "low": low, "high": high,
            "gap": float((gap * true_gap).sum() / (true_gap ** 2).sum())}


def tabulate(rows, layers, predictions, depth):
    """One line per group, scene set, source, layer and condition ("all" pools them)."""
    table = []
    y = np.array([r["depth"] for r in rows])
    area = np.array([r["area"] for r in rows], float)

    def add(group, source, layer, pred):
        test = test_images(rows, GROUPS[group])
        subsets = [GROUPS[group]]
        if len(GROUPS[group]) > 1:
            subsets += [(kind,) for kind in GROUPS[group]]
        for sets in subsets:
            for c in CONDITIONS + ("all",):
                on = [j for j, i in enumerate(test)
                      if rows[i]["set"] in sets and c in (rows[i]["condition"], "all")]
                scenes = [(rows[test[j]]["set"], rows[test[j]]["scene"]) for j in on]
                line = score(pred[on], y[test][on], scenes)
                if source == "bigger_is_closer":
                    line["gap"] = ""  # this baseline ranks the spheres but predicts no depth
                table.append({"floor": group, "set": "+".join(sets), "source": source,
                              "layer": layer, "condition": c, **line})

    for group, sets in GROUPS.items():
        test = test_images(rows, sets)
        add(group, "bigger_is_closer", "", -area[test])
        add(group, "color_only", "", color_only(rows, group))
        add(group, "marigold_output", "output", depth[test])
        for (g, probe, k), pred in predictions.items():
            if g == group:
                add(group, probe, layers["names"][k], pred)
    return table


def verdict(line):
    return "truth" if line["low"] > 0.5 else "illusion" if line["high"] < 0.5 else "unclear"


def switch_layer(lines):
    """Apply the rule at the top of this file to the main probe's reversed-image accuracies."""
    calls = [verdict(line) for line in lines]
    start = len(calls)
    while start > 0 and calls[start - 1] == "illusion":
        start -= 1
    found = start < len(calls) and "truth" in calls[:start]
    return (lines[start]["layer"] if found else None), calls


def depth_map_error(row, predicted):
    """How well Marigold's depth map matches the true one after the usual scale-and-shift fit:
    mean relative error, and the share of pixels within 25% of the true depth."""
    truth = stimuli.trace(stimuli.sample_layout(row["scene"], row["set"]), row["condition"])[0]
    truth = truth.reshape(stimuli.SIZE, stimuli.SIZE)
    at = ((np.arange(predicted.shape[-1]) + 0.5) * stimuli.SIZE / predicted.shape[-1]).astype(int)
    truth, predicted = truth[np.ix_(at, at)].ravel(), predicted.astype(float).ravel()
    scale, shift = np.polyfit(predicted, truth, 1)
    fitted = np.maximum(scale * predicted + shift, 1e-3)
    ratio = np.maximum(fitted / truth, truth / fitted)
    return (np.abs(fitted - truth) / truth).mean(), (ratio < 1.25).mean()


def summarise(rows, total, layers, table, maps):
    """The headline numbers: verdict per layer, Marigold's own accuracy, depth-map quality."""
    summary = {"images": [len(rows), total], "main_probe": {}, "control_probe": {},
               "marigold_output": {}, "depth_map": {}}
    names = layers["names"]
    subsets = {f"floor {group}": sets for group, sets in GROUPS.items()}
    subsets.update({f"{kind} scenes only": (kind,) for kind in GROUPS["visible"]})
    for key, sets in subsets.items():
        lines = [t for t in table if t["set"] == "+".join(sets)]
        layer, calls = switch_layer([t for t in lines if (t["source"], t["condition"])
                                     == ("main", "reversed")])
        summary["main_probe"][key] = {"switch_layer": layer}
        for call in ("truth", "unclear", "illusion"):
            summary["main_probe"][key][call] = [n for n, c in zip(names, calls) if c == call]
        pooled = {t["layer"]: t for t in lines
                  if t["source"] in ("control", "color_only") and t["condition"] == "all"}
        color = pooled.pop("")["accuracy"]
        holds = [n for n, t in pooled.items() if verdict(t) == "truth"]
        summary["control_probe"][key] = {
            "holds_true_depth": holds, "does_not": [n for n in names if n not in holds],
            "color_only_accuracy": round(color, 3),
            "also_beats_color_only": [n for n in holds if pooled[n]["low"] > color]}
        for t in lines:
            if t["source"] == "marigold_output":
                summary["marigold_output"][f"{key}, {t['condition']}"] = round(t["accuracy"], 3)

    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    errors = np.array(Parallel(n_jobs=JOBS)(delayed(depth_map_error)(rows[i], depth_map)
                                            for i, depth_map in zip(test, maps)))
    for kind in GROUPS["visible"]:
        for c in CONDITIONS:
            on = [j for j, i in enumerate(test)
                  if (rows[i]["set"], rows[i]["condition"]) == (kind, c)]
            error, close = errors[on].mean(0).round(3).tolist()
            summary["depth_map"][f"{kind}, {c}"] = {"mean_relative_error": error,
                                                    "share_within_25_percent": close}
    return summary


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, total, layers, features, depth, maps = load()
    predictions = run_probes(rows, layers, features)
    table = tabulate(rows, layers, predictions, depth)
    summary = summarise(rows, total, layers, table, maps)

    with open(RESULTS / "accuracy.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(RESULTS / "predictions.npz", **{
        f"{group}_{probe}_{layers['names'][k]}": pred
        for (group, probe, k), pred in predictions.items()})

    print(json.dumps({key: summary[key] for key in ("marigold_output", "depth_map")}, indent=1))
    for key, value in summary["main_probe"].items():
        control = summary["control_probe"][key]
        print(f"{key}: switch layer {value['switch_layer']}. Of {len(layers['names'])} layers, the "
              f"main probe follows the truth in {len(value['truth'])} and the illusion in "
              f"{len(value['illusion'])}; the control probe finds true depth in "
              f"{len(control['holds_true_depth'])}, of which "
              f"{len(control['also_beats_color_only'])} also beat color alone "
              f"({control['color_only_accuracy']:.0%}).")


if __name__ == "__main__":
    main()
