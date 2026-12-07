# Metric reference

Import these functions from `milan.metrics`. Pass the entire evaluation set in one call and keep outcomes, predictions, and per-row options in the same order.

## Classification

| Input | What to pass |
| --- | --- |
| `y_true` | Observed class labels of shape `(n,)`, where `n` is the number of evaluation rows. |
| `y_proba` (`y_score` for ROC AUC) | Probabilities of shape `(n, k)`, where `n` is the number of evaluation rows and `k` is the number of classes (2–100). Rows must sum to one. For binary classification, a vector can give the second class’s probability for each row. |
| `classes` | Optional labels of shape `(k,)`, where `k` is the number of classes. Use probability-column order. Defaults to the sorted unique labels in `y_true`. |
| `y_pred` | For accuracy and balanced accuracy, optionally provide one predicted label per evaluation row. The default is the highest-probability class. Both metrics require probabilities to estimate weights. |

| Call | Returns |
| --- | --- |
| `accuracy_score(y_true, y_proba=p)` | Weighted fraction of correct predictions. |
| `balanced_accuracy_score(y_true, y_proba=p)` | Mean of the weighted per-class recalls. |
| `roc_auc_score(y_true, y_score)` | Binary or macro one-vs-rest multiclass AUC. Every class needs a positive-weight observation. |
| `log_loss(y_true, y_proba)` | Weighted mean of `-log(p_true + 1e-12)`. |

Pass `adjusted=True` as an extra keyword to `balanced_accuracy_score` to adjust for chance.

## Regression

Pass `y_true` (observed targets) and `y_pred` (predicted targets) as finite numeric vectors in the same units, with one value per evaluation row.

| Call | Returns |
| --- | --- |
| `mean_absolute_error(y_true, y_pred)` | Weighted mean absolute error in target units. |
| `root_mean_squared_error(y_true, y_pred)` | Weighted root mean squared error in target units. |
| `r2_score(y_true, y_pred)` | Weighted coefficient of determination. |
| `pearson_correlation(y_true, y_pred)` | Weighted Pearson correlation. Returns zero for constant inputs. |

Regression functions accept `target_scale` as an extra keyword. The default (`"auto"`) fits a scaler on `y_true` to estimate weights. For raw inputs, pass the centering and scaling `StandardScaler` fitted on the training target. Pass `"standardized"` when both arrays already use that training scale. Scores use the supplied target units.

## Shared options

| Keyword | Meaning |
| --- | --- |
| `contamination` | Fraction of evaluation rows used for training, from 0 to 1. Omit when unknown. |
| `difficulty_scores` | One difficulty percentile in [0, 1] per row. Higher means harder. Omit when unknown. |
| `device` | PyTorch device, such as `"cpu"` or `"cuda:0"`. Defaults to CUDA when available, otherwise CPU. |

## Confidence intervals

Built-in metrics return a float by default. Pass `confidence_level` to return `(score, (lower, upper))`. The bundled calibration supports 0.05, 0.10, 0.30, 0.50, 0.70, 0.90, and 0.95. Intervals apply to evaluation sets comparable to the calibration data. MILAN selects a radius based on the metric and which weighting options you supply, then clips the endpoints to the metric’s bounds.

Regression intervals require training-target scaling. Use `target_scale=training_target_scaler` with raw inputs or `target_scale="standardized"` with inputs already on that scale. Classification intervals for accuracy and balanced accuracy use highest-probability predictions. Chance-adjusted balanced accuracy supports point estimates only.

## Custom metrics

`classification_weights(y_true, y_proba)` and `regression_weights(y_true, y_pred)` return one estimated held-out probability per row. Reuse those weights to compute point estimates with a weighted metric such as scikit-learn’s `f1_score`.

```python
from sklearn.metrics import f1_score
from milan.metrics import classification_weights

y_true = [0, 1, 1, 0]
y_proba = [0.10, 0.85, 0.40, 0.25]
weights = classification_weights(y_true, y_proba, classes=[0, 1])
y_pred = [int(p >= 0.5) for p in y_proba]
f1 = f1_score(y_true, y_pred, sample_weight=weights)
```

## Model selection with scikit-learn

Pass a MILAN metric to scikit-learn’s [`make_scorer`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.make_scorer.html) to select a fitted pipeline by its corrected score. Here `GridSearchCV` evaluates corrected RMSE on each validation fold and refits the pipeline with the lowest mean corrected RMSE. Set `greater_is_better=False` because scikit-learn maximizes scores.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from milan.metrics import root_mean_squared_error

X, y = load_diabetes(return_X_y=True, scaled=False)
pipeline = make_pipeline(StandardScaler(), Ridge())
search = GridSearchCV(
    pipeline,
    param_grid={"ridge__alpha": [0.1, 1.0, 10.0]},
    scoring=make_scorer(root_mean_squared_error, greater_is_better=False),
    cv=3,
)
search.fit(X, y)
model = search.best_estimator_  # Use model.predict(X_new) for new rows.
corrected_rmse = -search.best_score_
```

For classification, MILAN needs the probabilities for each class. For example, pass the following function as `scoring` to evaluate a classifier pipeline by corrected balanced accuracy. It uses the pipeline’s class order and its predicted labels.

```python
from milan.metrics import balanced_accuracy_score

def corrected_balanced_accuracy(estimator, X, y):
    return balanced_accuracy_score(
        y,
        y_pred=estimator.predict(X),
        y_proba=estimator.predict_proba(X),
        classes=estimator.classes_,
    )
```
