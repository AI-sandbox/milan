"""Corrected metrics. Shared keywords are documented in docs/metrics.md."""
import numpy as np
from sklearn import metrics as sk

from ._correction import report, weights
from ._inputs import classification, encode, regression, vector

__all__ = ["accuracy_score", "balanced_accuracy_score", "roc_auc_score", "log_loss",
           "mean_absolute_error", "root_mean_squared_error", "r2_score", "pearson_correlation",
           "classification_weights", "regression_weights"]


def classification_weights(y_true, y_proba, *, classes=None, contamination=None,
                           difficulty_scores=None, device=None):
    """Return one MILAN weight per row for use with weighted classification metrics."""
    y, p, _ = classification(y_true, y_proba, classes)
    return weights(y, p, contamination=contamination, difficulty_scores=difficulty_scores, device=device)


def regression_weights(y_true, y_pred, *, target_scale="auto", contamination=None,
                       difficulty_scores=None, device=None):
    """Return one MILAN weight per row for scoring predictions in their original units."""
    _, _, y_model, p_model, _, _ = regression(y_true, y_pred, target_scale)
    return weights(y_model, p_model, contamination=contamination, difficulty_scores=difficulty_scores, device=device)


def _classification(key, y_true, y_proba, classes, options, *, decisions=None, adjusted=False):
    confidence_level = options.pop("confidence_level", None)
    y, p, classes = classification(y_true, y_proba, classes)
    w = weights(y, p, **options)
    calibrated = True
    if key in ("accuracy", "balanced_accuracy"):
        predicted = p.argmax(axis=1)
        if decisions is not None:
            explicit = encode(vector(decisions, "y_pred"), classes)
            calibrated = np.array_equal(predicted, explicit)
            predicted = explicit
        if key == "accuracy":
            score = sk.accuracy_score(y, predicted, sample_weight=w)
        else:
            score = sk.balanced_accuracy_score(y, predicted, sample_weight=w, adjusted=adjusted)
            calibrated = calibrated and not adjusted
    elif key == "auc":
        if len(np.unique(y[w > 0])) != p.shape[1]:
            raise ValueError("ROC AUC requires positive-weight observations for every probability column")
        scores = p[:, 1] if p.shape[1] == 2 else p
        score = sk.roc_auc_score(y, scores, sample_weight=w, multi_class="ovr")
    else:
        # Match the validation loss, including its epsilon for zero probabilities.
        score = np.average(-np.log(p[np.arange(len(y)), y] + 1e-12), weights=w)
    return report(score, "class_" + key, options, confidence_level, calibrated=calibrated)


def accuracy_score(y_true, y_pred=None, *, y_proba=None, classes=None, **kwargs):
    """Corrected accuracy. Supply probabilities. Optional y_pred overrides argmax decisions."""
    return _classification("accuracy", y_true, y_proba, classes, kwargs, decisions=y_pred)


def balanced_accuracy_score(y_true, y_pred=None, *, y_proba=None, classes=None, **kwargs):
    """Corrected mean per-class recall. Pass adjusted=True to adjust for chance."""
    adjusted = kwargs.pop("adjusted", False)
    return _classification("balanced_accuracy", y_true, y_proba, classes, kwargs,
                           decisions=y_pred, adjusted=adjusted)


def roc_auc_score(y_true, y_score, *, classes=None, **kwargs):
    """Corrected binary or macro one-vs-rest multiclass ROC AUC from probabilities."""
    return _classification("auc", y_true, y_score, classes, kwargs)


def log_loss(y_true, y_proba, *, classes=None, **kwargs):
    """Corrected mean cross-entropy using validation's log(p_true + 1e-12)."""
    return _classification("cross_entropy_loss", y_true, y_proba, classes, kwargs)


def _regression(key, y_true, y_pred, *, target_scale="auto", confidence_level=None, **options):
    y, p, y_model, p_model, scale, convention = regression(y_true, y_pred, target_scale)
    w = weights(y_model, p_model, **options)
    if key == "pearson":
        a = y - np.average(y, weights=w)
        b = p - np.average(p, weights=w)
        denom = np.sqrt(np.dot(w, a*a) * np.dot(w, b*b))
        score = np.dot(w, a*b) / denom if denom else 0.0
    elif key == "r2":
        score = sk.r2_score(y, p, sample_weight=w) if len(y) >= 2 else 0.0
    elif key == "mae":
        score = sk.mean_absolute_error(y, p, sample_weight=w)
    else:
        score = sk.root_mean_squared_error(y, p, sample_weight=w)
    return report(score, "reg_" + key, options, confidence_level,
                  scale=scale if key in ("mae", "rmse") else 1.0, convention=convention)


def mean_absolute_error(y_true, y_pred, **kwargs):
    """Corrected mean absolute error in the supplied target units."""
    return _regression("mae", y_true, y_pred, **kwargs)


def root_mean_squared_error(y_true, y_pred, **kwargs):
    """Corrected root mean squared error in the supplied target units."""
    return _regression("rmse", y_true, y_pred, **kwargs)


def r2_score(y_true, y_pred, **kwargs):
    """Corrected coefficient of determination."""
    return _regression("r2", y_true, y_pred, **kwargs)


def pearson_correlation(y_true, y_pred, **kwargs):
    """Weighted Pearson correlation, with zero for constant inputs as in validation."""
    return _regression("pearson", y_true, y_pred, **kwargs)
