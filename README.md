# MILAN metrics

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

<img src="docs/milan-banner.png" alt="MILAN logo" width="100%">

**MILAN** is a scikit-learn-style Python library for estimating clean performance on potentially contaminated tabular classification and regression benchmarks. A benchmark is contaminated when some of its examples were used to train the model. MILAN uses predictions and ground-truth outcomes to estimate how likely each example is to be held out, then weights examples by those probabilities to estimate the score on the held-out portion of the benchmark. [NeurIPS 2026 paper](https://openreview.net/pdf?id=NwYunMgkJx)

> [!NOTE]
> MILAN assumes the benchmark contains at least some evaluation examples the model did not see during training.

## Install

MILAN requires Python 3.10 or later and runs on CPU on Linux, macOS, and Windows. On Linux and Windows, a CUDA GPU is **highly recommended** for faster execution.

In the cloned repository, create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv venv
```

For a CPU-only install, run

```sh
uv pip install --python .venv --torch-backend cpu .
```

For CUDA, run the following on the GPU machine so uv can detect its driver. If uv finds no supported GPU, it selects a CPU build.

```sh
uv pip install --python .venv --torch-backend auto .
```

To add CUDA support to an existing CPU installation, run this on the GPU machine using the same environment.

```sh
uv pip install --python .venv --torch-backend auto --reinstall-package torch .
```

## Quick start

MILAN is easy to use with predictions you already have. Pass the ground-truth labels and class probabilities, or the observed and predicted regression targets, to a scikit-learn-style metric function. A single call returns the corrected score.

```python
from milan.metrics import balanced_accuracy_score, root_mean_squared_error

# Binary classification. Each probability is the predicted probability of class 1.
score = balanced_accuracy_score(
    y_true=[0, 1, 1, 0],
    y_proba=[0.10, 0.85, 0.40, 0.25],
    classes=[0, 1],
)

# Regression. Both arrays use the same target units.
rmse = root_mean_squared_error(y_true=[2.0, 5.0, 8.0], y_pred=[2.4, 4.8, 7.1])
```

> [!TIP]
> Score the full evaluation set in one call. MILAN estimates each example’s weight from patterns across the set, so averaging scores from separate batches can give a different result.

For model selection with corrected scores, see the [scikit-learn pipeline examples](docs/metrics.md#model-selection-with-scikit-learn).

## Supported metrics

Import these functions from `milan.metrics`.

| Task | Metric | Function call |
| --- | --- | --- |
| Classification | Accuracy | `accuracy_score(y_true, y_proba=y_proba)` |
| Classification | Balanced accuracy | `balanced_accuracy_score(y_true, y_proba=y_proba)` |
| Classification | Area under the ROC curve (ROC AUC) | `roc_auc_score(y_true, y_score=y_proba)` |
| Classification | Log loss | `log_loss(y_true, y_proba)` |
| Regression | Mean absolute error (MAE) | `mean_absolute_error(y_true, y_pred)` |
| Regression | Root mean squared error (RMSE) | `root_mean_squared_error(y_true, y_pred)` |
| Regression | Coefficient of determination (R²) | `r2_score(y_true, y_pred)` |
| Regression | Pearson correlation | `pearson_correlation(y_true, y_pred)` |

> [!NOTE]
> **For a regression score**, pass observed and predicted values in their original units. MILAN handles scaling internally. For example, if both arrays are in dollars, RMSE is also in dollars. **For a regression interval**, also pass `target_scale=scaler`, where `scaler` is a `StandardScaler` fitted on the training targets. If both arrays are already standardized with that scaler, use `target_scale="standardized"`.

Use `classification_weights` or `regression_weights` to compute a custom weighted metric. See the [F1 example](docs/metrics.md#custom-metrics).

## Parameters

| Input | What to pass |
| --- | --- |
| `y_true` | Observed class labels or numeric targets of shape `(n,)`, where `n` is the number of evaluation rows. |
| `y_proba` | Class probabilities of shape `(n, k)`, where `n` is the number of evaluation rows and `k` is the number of classes (2–100). Rows sum to one. For binary classification, you can pass one probability of the second class per row. ROC AUC calls this `y_score`. |
| `classes` | Optional labels of shape `(k,)`, where `k` is the number of classes. Use probability-column order, usually `classifier.classes_`. Omit only when all classes appear in `y_true` and the columns follow their sorted order. |
| `y_pred` | Predictions of shape `(n,)`, where `n` is the number of evaluation rows. Required for regression. For accuracy and balanced accuracy, optional predicted labels override the highest-probability class. |

| Optional keyword | Meaning and default |
| --- | --- |
| `contamination` | Fraction of evaluation rows used for training, from 0 to 1. Omit when unknown. |
| `difficulty_scores` | One difficulty percentile in [0, 1] per row. Higher means harder. Omit when unknown. |
| `confidence_level` | Built-in metrics only. Omit to return a float. Pass a calibrated level such as `0.95` to return `(score, (lower, upper))`. |
| `device` | PyTorch device, such as `"cpu"` or `"cuda:0"`. Defaults to CUDA when available, otherwise CPU. |
| `**kwargs` | Extra keyword arguments supported by the selected metric. |

See the [metric reference](docs/metrics.md) for metric-specific options and confidence interval requirements.

## Citation

If you use MILAN in your research, please cite our [NeurIPS 2026 paper](https://openreview.net/pdf?id=NwYunMgkJx).

```bibtex
@inproceedings{barrabesrecovering,
  title={Recovering Clean Evaluation Metrics from Contaminated Benchmarks},
  author={Barrab{\'e}s, M{\'\i}riam and Montserrat, Daniel Mas and Perera, Maria and Ioannidis, Alexander G},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```

## License

© Contributors, 2026. Licensed under the [Apache-2.0](https://github.com/AI-sandbox/iLTM/blob/main/LICENSE) license.
