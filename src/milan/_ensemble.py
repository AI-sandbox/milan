"""Inference-only implementation of the v66_w_c_r feature layout and ensemble."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ASSETS = Path(__file__).with_name("assets")
MAX_CLASSES = 100
CLASS_FEATURES = MAX_CLASSES + 14
REG_FEATURES = 4


def classification_features(y, p):
    n, k = p.shape
    rows = torch.arange(n, device=p.device)
    true_p = p[rows, y]
    max_p, decision = p.max(dim=1)
    correct = (decision == y).float()
    log_p = (p + 1e-6).log()
    indicator = F.one_hot(y, k)
    competing = p.masked_fill(indicator.bool(), -torch.inf).amax(dim=1)
    counts = torch.bincount(y, minlength=k).float()
    sums = p.new_zeros(k).index_add_(0, y, true_p)
    mean = (sums / counts.clamp_min(1))[y]
    correct_sums = p.new_zeros(k).index_add_(0, y, correct)
    medians = p.new_zeros(k)
    for label in y.unique():
        medians[label] = true_p[y == label].median()

    features = torch.stack([
        correct, -log_p[rows, y], ((p - indicator) ** 2).sum(1),
        true_p, max_p, true_p - competing,
        -(p * log_p).sum(1) / p.new_tensor(float(k)).log(),
        torch.full_like(true_p, 1 / k), p.median(dim=1).values,
        (counts / counts.sum())[y], (correct_sums / counts.clamp_min(1))[y],
        true_p - mean, mean, medians[y],
    ], dim=1)
    order = torch.argsort(counts / counts.sum(), descending=True)
    return torch.cat([features, F.pad(p[:, order], (0, MAX_CLASSES - k))], dim=1)


def regression_features(y, p):
    error = (p - y).abs()
    # Left insertion gives the number of strictly smaller errors, including ties.
    ranks = torch.searchsorted(error.sort().values, error).float() / max(len(y) - 1, 1)
    return torch.stack([y, p, ranks, error - error.mean()], dim=1)


class Member(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(CLASS_FEATURES + REG_FEATURES + 4, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 256, batch_first=True, activation="relu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=5)
        self.output_layer = nn.Linear(128, 1)

    def forward(self, x):
        hidden = self.encoder(self.input_layer(x))
        return torch.sigmoid(self.output_layer(hidden).squeeze(-1))


@lru_cache(maxsize=2)
def load_ensemble(device):
    manifest = json.loads((ASSETS / "ensemble.json").read_text())
    members = []
    for item in manifest["members"]:
        model = Member()
        model.load_state_dict(torch.load(ASSETS / item["file"], map_location="cpu", weights_only=True))
        members.append(model.eval().to(device))
    return members


@torch.inference_mode()
def infer_weights(targets, predictions, test_fraction, difficulty, device):
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    p = torch.as_tensor(np.ascontiguousarray(predictions), device=device, dtype=torch.float32).contiguous()
    y = torch.as_tensor(np.ascontiguousarray(targets), device=device).contiguous()
    n = len(y)
    if p.ndim == 2:
        blocks = [classification_features(y.long(), p), p.new_zeros(n, REG_FEATURES)]
    else:
        blocks = [p.new_zeros(n, CLASS_FEATURES), regression_features(y.float(), p)]
    for value in (test_fraction, difficulty):
        if value is None:
            blocks.append(p.new_zeros(n, 2))
        else:
            values = torch.as_tensor(np.asarray(value).copy(), device=device, dtype=p.dtype).expand(n)
            blocks.append(torch.stack([values, torch.ones_like(values)], dim=1))
    x = torch.cat(blocks, dim=1).unsqueeze(0)
    weights = torch.stack([member(x) for member in load_ensemble(device)]).mean(0)
    return weights[0].cpu().numpy()
