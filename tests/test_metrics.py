import hashlib
import json
import unittest

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from milan import metrics
from milan._correction import report
from milan._ensemble import ASSETS


class MilanMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.p = np.array([[.1, .9], [.7, .3], [.6, .4], [.2, .8]])
        cls.y = np.array([1, 0, 1, 0])

    def test_assets(self):
        for item in json.loads((ASSETS / "ensemble.json").read_text())["members"]:
            self.assertEqual(hashlib.sha256((ASSETS / item["file"]).read_bytes()).hexdigest(), item["sha256"])

    def test_binary_encoding_and_all_setups(self):
        names = np.array(["second", "first"])
        tables = json.loads((ASSETS / "intervals.json").read_text())["radii"]
        for prior, difficulty, setup in [
            (None, None, "baseline"), (0.2, None, "test_size"),
            (None, self.p[:, 0], "difficulty_scores"), (0.2, self.p[:, 0], "test_size_difficulty_scores")
        ]:
            options = dict(contamination=prior, difficulty_scores=difficulty, device="cpu")
            score, (low, high) = metrics.balanced_accuracy_score(
                names[self.y], classes=names, y_proba=self.p, confidence_level=.95, **options)
            self.assertAlmostEqual(score, metrics.balanced_accuracy_score(self.y, y_proba=self.p[:, 1], **options))
            radius = tables[setup + "_class_balanced_accuracy"]["0.95"]
            np.testing.assert_allclose([low, high], np.clip([score - radius, score + radius], 0, 1))

    def test_paper_auc_intervals(self):
        # Independently reproduced from the Table 3 source bounds.
        radius = .1706860327855461
        score, (low, high) = metrics.roc_auc_score([0, 1], [.1, .9], confidence_level=.95)
        np.testing.assert_allclose([score, low, high], [1, 1 - radius, 1])

    def test_paper_interval_grid_and_clipping(self):
        bounds = {"class_accuracy": (0, 1), "class_balanced_accuracy": (0, 1),
                  "class_auc": (0, 1), "class_cross_entropy_loss": (0, None),
                  "reg_mae": (0, None), "reg_rmse": (0, None),
                  "reg_r2": (None, 1), "reg_pearson": (-1, 1)}
        for key, (lo, hi) in bounds.items():
            for options in [{}, {"contamination": .2}, {"difficulty_scores": [0]},
                            {"contamination": .2, "difficulty_scores": [0]}]:
                for level in [.95, .9, .7, .5, .3, .1, .05]:
                    if lo is not None:
                        self.assertEqual(report(lo, key, options, level)[1][0], lo)
                    if hi is not None:
                        self.assertEqual(report(hi, key, options, level)[1][1], hi)

    def test_multiclass(self):
        p = np.array([[.1,.7,.2],[.8,.1,.1],[.2,.1,.7]])
        labels = [91, 8, -3]
        y = [8, 91, -3]
        self.assertEqual(metrics.roc_auc_score(y, p, classes=labels), 1)
        self.assertEqual(metrics.accuracy_score(y, y_proba=p, classes=labels), 1)
        self.assertGreater(metrics.log_loss(y, p, classes=labels), 0)

    def test_regression_units(self):
        y = np.array([9., 10., 13., 15.])
        p = np.array([8., 12., 13., 15.])
        scaler = StandardScaler().fit(y[:, None])
        for fn in (metrics.mean_absolute_error, metrics.root_mean_squared_error, metrics.r2_score, metrics.pearson_correlation):
            raw = fn(y, p, target_scale=scaler, confidence_level=.95)
            z = fn((y-scaler.mean_)/scaler.scale_, (p-scaler.mean_)/scaler.scale_,
                   target_scale="standardized", confidence_level=.95)
            factor = scaler.scale_[0] if fn in (metrics.mean_absolute_error, metrics.root_mean_squared_error) else 1
            np.testing.assert_allclose([raw[0], *raw[1]], np.array([z[0], *z[1]]) * factor)
            self.assertAlmostEqual(fn(y,p), raw[0])

    def test_classification_weights_match_builtin(self):
        classes = np.array(["positive", "negative"])
        labels = classes[self.y]
        options = dict(contamination=.2, difficulty_scores=self.p[:, 0], device="cpu")
        w = metrics.classification_weights(labels, self.p[:, 1], classes=classes, **options)
        self.assertEqual(w.shape, labels.shape)
        accuracy = np.average(labels == classes[self.p.argmax(axis=1)], weights=w)
        self.assertAlmostEqual(accuracy, metrics.accuracy_score(
            labels, y_proba=self.p, classes=classes, **options))

    def test_regression_weights_match_builtin(self):
        y = np.array([10., 12., 16., 19.])
        pred = np.array([11., 9., 12., 19.])
        scaler = StandardScaler().fit([[0.], [5.]])
        options = dict(target_scale=scaler, contamination=.3, device="cpu")
        w = metrics.regression_weights(y, pred, **options)
        self.assertEqual(w.shape, y.shape)
        self.assertAlmostEqual(np.average(abs(y - pred), weights=w),
                               metrics.mean_absolute_error(y, pred, **options))

    def test_removed_options(self):
        for key, value in [("interval_table", "prs"), ("sample_weight", [1] * 4)]:
            with self.assertRaisesRegex(TypeError, key):
                metrics.roc_auc_score(self.y, self.p, **{key: value})
            with self.assertRaisesRegex(TypeError, key):
                metrics.root_mean_squared_error(self.y, self.y, **{key: value})
        with self.assertRaisesRegex(TypeError, "sample_weight"):
            metrics.classification_weights(self.y, self.p, sample_weight=[1] * 4)
        with self.assertRaisesRegex(TypeError, "sample_weight"):
            metrics.regression_weights(self.y, self.y, sample_weight=[1] * 4)

    def test_chance_adjustment(self):
        baseline = metrics.balanced_accuracy_score(self.y, y_proba=self.p)
        adjusted = metrics.balanced_accuracy_score(self.y, y_proba=self.p, adjusted=True)
        self.assertAlmostEqual(adjusted, 2 * baseline - 1)
        with self.assertRaisesRegex(ValueError, "calibrated metric"):
            metrics.balanced_accuracy_score(self.y, y_proba=self.p, adjusted=True, confidence_level=.95)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "probabilities"):
            metrics.balanced_accuracy_score(self.y, self.y)
        with self.assertRaisesRegex(ValueError, "Unknown label"):
            metrics.accuracy_score(self.y, y_proba=self.p, classes=[0,4])
        with self.assertRaisesRegex(ValueError, "calibration table"):
            metrics.mean_absolute_error(self.y, self.y, confidence_level=.95)
        with self.assertRaisesRegex(ValueError, "percentile"):
            metrics.log_loss(self.y, self.p, difficulty_scores=[3]*4)
