"""Frozen-feature probes.

st-attentive (primary): features are content-standardised with train statistics,
    learnable queries attend over the tokens of EACH time slot separately, and an MLP
    reads the sequence of per-slot summaries. The standardisation is what matters:
    without it, encoders whose tokens are dominated by the positional code left the
    probe predicting a constant (README, "Finding 3"). On raw pixels the single-query
    probe below scores about the same (diagnostics D2), so the per-slot design is a
    convenience, not a requirement.
attentive: V-JEPA's single-query attentive probe over all tokens. Kept for reference.
linear: per-feature standardisation + linear layer on mean-pooled tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import TASKS


class AttentiveProbe(nn.Module):
    def __init__(self, dim: int, out: int, heads: int = 4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        kv = self.norm(tokens)
        q = self.query.expand(tokens.shape[0], -1, -1)
        return self.head(self.attn(q, kv, kv, need_weights=False)[0].squeeze(1))


class STAttentiveProbe(nn.Module):
    """Per-time-slot attentive pooling + MLP over the slot summaries.
    Tokens must be t-major ([B, T*S, D]); n_slots = T."""

    def __init__(
        self, dim: int, out: int, n_slots: int, n_tokens: int, width: int = 64, n_queries: int = 2, heads: int = 4
    ):
        super().__init__()
        self.n_slots = n_slots
        self.inp = nn.Linear(dim, width)
        # Inputs arrive content-standardised (per-position mean removed), so the probe is
        # given token position explicitly - identically for every encoder.
        self.pos = nn.Parameter(torch.randn(1, n_tokens, width) * 0.02)
        self.query = nn.Parameter(torch.randn(1, n_queries, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        flat = n_slots * n_queries * width
        self.head = nn.Sequential(nn.LayerNorm(flat), nn.Linear(flat, 256), nn.GELU(), nn.Linear(256, out))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, L, _ = tokens.shape
        z = (self.inp(tokens) + self.pos).reshape(B * self.n_slots, L // self.n_slots, -1)
        q = self.query.expand(z.shape[0], -1, -1)
        return self.head(self.attn(q, z, z, need_weights=False)[0].reshape(B, -1))


class LinearProbe(nn.Module):
    """Per-feature standardisation (BatchNorm, no affine) + linear layer, as in MAE.
    NB: LayerNorm here would NOT be linear — it rescales by the vector's own norm and
    erases magnitude information when one feature dominates (caught by a unit test)."""

    def __init__(self, dim: int, out: int):
        super().__init__()
        self.head = nn.Sequential(nn.BatchNorm1d(dim, affine=False), nn.Linear(dim, out))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(tokens.mean(1))


@dataclass
class ProbeResult:
    task: str
    kind: str
    metric: str
    value: float
    chance: float


def _score(kind: str, pred: torch.Tensor, y: torch.Tensor) -> float:
    if kind == "cls":
        return (pred.argmax(-1) == y).float().mean().item()
    ss_res = ((pred.squeeze(-1) - y) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return (1 - ss_res / ss_tot).item()


def chance_level(kind: str, y_train: torch.Tensor, y_test: torch.Tensor) -> float:
    """Best label-only predictor fitted on train: majority class accuracy, or R^2 of the train mean."""
    if kind == "cls":
        maj = torch.bincount(y_train).argmax()
        return (y_test == maj).float().mean().item()
    return _score("reg", y_train.float().mean().expand(len(y_test), 1), y_test.float())


def fit_probe(
    task: str,
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xte: torch.Tensor,
    yte: torch.Tensor,
    probe: str = "st-attentive",
    seed: int = 0,
    n_slots: int = 4,
    epochs: int = 30,
    batch: int = 128,
    lr: float | None = None,
) -> ProbeResult:
    """Train a probe on frozen features [N, L, D] and score it on the held-out split.
    No hyper-parameter is tuned on the test split: settings are fixed a priori."""
    kind, n_out, _ = TASKS[task]
    torch.manual_seed(seed)
    D = Xtr.shape[-1]
    if probe == "st-attentive":
        # Content standardisation with TRAIN statistics only. Without it, encoders whose
        # tokens are dominated by the positional code (random init: content std ~0.005)
        # leave the probe predicting a constant - an optimisation failure, not an absence
        # of information (see README, "Finding 3").
        mu = Xtr.float().mean(0, keepdim=True)
        sd = (Xtr.float() - mu).flatten(0, 1).std(0) + 1e-6
        Xtr = ((Xtr.float() - mu) / sd).half()
        Xte = ((Xte.float() - mu) / sd).half()
        model = STAttentiveProbe(D, n_out, n_slots, Xtr.shape[1])
    elif probe == "attentive":
        model = AttentiveProbe(D, n_out)
    elif probe == "linear":
        model = LinearProbe(D, n_out)
    else:
        raise ValueError(probe)
    model.train()
    lr = lr if lr is not None else (1e-2 if probe == "linear" else 1e-3)  # fixed a priori
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05 if probe == "st-attentive" else 0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(Xtr) + batch - 1) // batch))

    ytr_f, yte_f = ytr, yte
    if kind == "reg":  # standardise with train statistics only
        mu, sd = ytr.float().mean(), ytr.float().std()
        ytr_f, yte_f = (ytr.float() - mu) / sd, (yte.float() - mu) / sd

    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), batch):
            idx = perm[i : i + batch]
            out = model(Xtr[idx].float())
            loss = F.cross_entropy(out, ytr_f[idx]) if kind == "cls" else F.mse_loss(out.squeeze(-1), ytr_f[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(Xte[i : i + 256].float()) for i in range(0, len(Xte), 256)])
    value = _score(kind, pred, yte_f)
    return ProbeResult(task, probe, "accuracy" if kind == "cls" else "R2", value, chance_level(kind, ytr, yte))


@torch.no_grad()
def extract(encoder, x_iter) -> torch.Tensor:
    """Run a frozen encoder over batches of clips; returns fp16 tokens [N, L, D]."""
    feats = [encoder(x).half() for x in x_iter]
    return torch.cat(feats)


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
