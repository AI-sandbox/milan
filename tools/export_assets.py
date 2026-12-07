"""Export ensemble 5 weights and absolute conformal radii from trusted research files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def export(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    members = []
    original = json.loads((source / "best_checkpoints.json").read_text())
    if set(original) != set(map(str, range(8))):
        raise ValueError("Expected eight ensemble-5 seeds")
    for seed, item in sorted(original.items()):
        state = torch.load(item["path"], map_location="cpu", weights_only=False)["model_state"]
        path = dest / f"seed-{seed}.pt"
        torch.save(state, path)
        members.append(dict(seed=int(seed), iteration=item["iteration"], file=path.name,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_json(dest / "ensemble.json", dict(version="v66_w_c_r", ensemble=5, members=members))

    export_intervals(source, dest)


# Table 3 and Figures 7–8, plot_conformal_final.ipynb.
PAPER_FACTOR = 1.3
BOUNDS = {
    "class_balanced_accuracy": (0, 1), "class_accuracy": (0, 1),
    "class_auc": (0, 1), "class_cross_entropy_loss": (0, None),
    "reg_rmse": (0, None), "reg_mae": (0, None),
    "reg_r2": (None, 1), "reg_pearson": (-1, 1),
}
SETUPS = ("baseline", "difficulty_scores", "test_size", "test_size_difficulty_scores")
LEVELS = {"0.95", "0.9", "0.7", "0.5", "0.3", "0.1", "0.05"}


def export_intervals(source, dest):
    radii = {}
    prs_auc = {}
    for path in sorted((source / "conformal/SplitConformal_absolute").glob("*/bounds_*.pkl")):
        frame = pd.read_pickle(path)
        lower = (frame.y_pred_test - frame.lower).to_numpy()
        upper = (frame.upper - frame.y_pred_test).to_numpy()
        finite = np.isfinite(lower) & np.isfinite(upper)
        radius = float(np.median(lower[finite]))
        if radius < 0 or not all(np.allclose(a[finite], radius) for a in (lower, upper)):
            raise ValueError(f"Expected a fixed symmetric radius in {path}")
        level = str(round(1 - float(path.parent.name), 8))
        group = path.stem.removeprefix("bounds_")
        radii.setdefault(group, {})[level] = PAPER_FACTOR * radius
        if group == "baseline_class_auc":
            # Table 4 transfers the mean clipped full width to each UKB AUC.
            center = frame.y_pred_test.to_numpy()
            lo = np.clip(center - PAPER_FACTOR * lower, 0, 1)
            hi = np.clip(center + PAPER_FACTOR * upper, 0, 1)
            prs_auc[level] = float(np.nanmean(hi - lo)) / 2

    expected = {f"{setup}_{metric}" for setup in SETUPS for metric in BOUNDS}
    if set(radii) != expected or any(set(levels) != LEVELS for levels in radii.values()):
        raise ValueError("Incomplete paper interval grid (8 metrics × 4 setups × 7 levels)")
    common = dict(ensemble="v66_w_c_r/5", regression_preprocessing="standardized",
                  source="SplitConformal_absolute", source_margin_multiplier=PAPER_FACTOR)
    write_json(dest / "intervals.json", dict(**common, metric_bounds=BOUNDS, radii=radii))
    write_json(dest / "prs_intervals.json", dict(**common, metric_bounds={"class_auc": (0, 1)},
               radii={"baseline_class_auc": prs_auc}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
