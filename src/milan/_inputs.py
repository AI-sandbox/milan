"""Validate public arrays and translate them to ensemble inputs."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def vector(value, name, numeric=False):
    a = np.asarray(value, dtype=np.float64 if numeric else None)
    if a.ndim != 1 or not a.size:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if numeric and not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite values")
    return a


def encode(labels, classes):
    positions = {label: i for i, label in enumerate(classes)}
    if len(positions) != len(classes):
        raise ValueError("classes must contain unique labels in probability-column order")
    try:
        return np.array([positions[label] for label in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unknown label {exc.args[0]!r}. Supply classes in probability-column order.") from exc


def classification(y_true, y_proba, classes):
    y = vector(y_true, "y_true")
    if y_proba is None:
        raise ValueError("MILAN requires probabilities. Supply y_proba=classifier.predict_proba(X).")
    p = np.asarray(y_proba, dtype=float)
    if p.ndim == 1:
        p = np.column_stack((1 - p, p))
    if p.ndim != 2 or p.shape[0] != len(y) or not 2 <= p.shape[1] <= 100:
        raise ValueError("Expected probabilities of shape (n_samples, 2..100) or a binary probability vector")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("Probability rows must be finite, in [0, 1], and sum to one")
    if classes is None:
        classes = np.unique(y)
        if len(classes) != p.shape[1]:
            raise ValueError("Supply classes in column order when some classes are absent from y_true")
    classes = vector(classes, "classes")
    if len(classes) != p.shape[1]:
        raise ValueError("classes must have one entry per probability column")
    return encode(y, classes), p, classes


def regression(y_true, y_pred, target_scale):
    y = vector(y_true, "y_true", numeric=True)
    p = vector(y_pred, "y_pred", numeric=True)
    if p.shape != y.shape:
        raise ValueError("y_pred and y_true must have equal length")
    if isinstance(target_scale, str):
        if target_scale == "standardized":
            return y, p, y, p, 1.0, "standardized"
        if target_scale != "auto":
            raise ValueError("Use target_scale='auto', 'standardized', or a fitted StandardScaler")
        scaler = StandardScaler().fit(y[:, None])
        convention = "auto"
    else:
        scaler = target_scale
        if not isinstance(scaler, StandardScaler) or getattr(scaler, "n_features_in_", 0) != 1:
            raise ValueError("Provide a StandardScaler fitted on a single target")
        if not scaler.with_mean or not scaler.with_std:
            raise ValueError("The target scaler must center and standardize")
        convention = "standardized"
    return (y, p, scaler.transform(y[:, None]).ravel(), scaler.transform(p[:, None]).ravel(),
            float(scaler.scale_[0]), convention)
