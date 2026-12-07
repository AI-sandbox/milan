"""Shared membership weights and optional fixed-radius interval lookup."""
import json

import numpy as np

from ._ensemble import ASSETS, infer_weights
from ._inputs import vector


def weights(y, p, contamination=None, difficulty_scores=None, device=None):
    if contamination is not None and (np.ndim(contamination) or not 0 <= contamination <= 1):
        raise ValueError("contamination must be a training-row fraction between 0 and 1")
    difficulty = None
    if difficulty_scores is not None:
        difficulty = vector(difficulty_scores, "difficulty_scores", numeric=True)
        if len(y) != len(difficulty) or (difficulty < 0).any() or (difficulty > 1).any():
            raise ValueError("Provide one difficulty percentile in [0, 1] per row")
    result = infer_weights(y, p, None if contamination is None else 1 - contamination, difficulty, device)
    if not np.isfinite(result).all() or result.sum() <= 0:
        raise ValueError("MILAN requires finite weights with positive total weight")
    return result


def report(score, key, options, confidence_level=None, *,
           scale=1.0, convention=None, calibrated=True):
    score = float(score)
    if confidence_level is None:
        return score
    if not calibrated:
        raise ValueError("Intervals require the calibrated metric definition")
    if not np.isfinite(score):
        raise ValueError("An undefined score cannot receive an interval")
    table = json.loads((ASSETS / "intervals.json").read_text())
    if table["ensemble"] != "v66_w_c_r/5":
        raise ValueError("Interval table must match ensemble v66_w_c_r/5")
    if convention and table["regression_preprocessing"] != convention:
        raise ValueError("The calibration table requires the training target scaler or standardized inputs")
    setup = []
    if options.get("contamination") is not None:
        setup.append("test_size")
    if options.get("difficulty_scores") is not None:
        setup.append("difficulty_scores")
    group = "_".join(setup or ["baseline"]) + "_" + key
    levels = table["radii"].get(group, {})
    level = float(confidence_level)
    if not 0 < level < 1 or str(level) not in levels:
        raise ValueError(f"Available confidence levels for {group}: {list(levels)}")
    radius = float(levels[str(level)]) * scale
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("The calibration radius must be finite and nonnegative")
    lower, upper = score - radius, score + radius
    bounds = table.get("metric_bounds", {}).get(key)
    if bounds is not None:
        lower, upper = np.clip([lower, upper], *bounds)
    return score, (float(lower), float(upper))
