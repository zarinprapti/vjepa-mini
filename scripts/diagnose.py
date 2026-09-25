"""Diagnostics behind the README findings. Writes results/diagnostics.json.

    python scripts/diagnose.py --vjepa runs/pilot_batch --vic runs/vic_s0

D1  label learnability  - MLP on ground-truth object positions. If this fails, the
                          task is broken, not the encoders.
D2  readout check       - V-JEPA's single-query attentive probe vs the per-time-slot
                          probe on raw pixels (no positional dominance). Both work,
                          which located the earlier probe failure in feature
                          conditioning rather than in the probe architecture.
D3  global broadcast    - decode object colour from the token farthest from the object.
                          Tests (and rejected) the idea that V-JEPA alone smears clip
                          identity over all tokens.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vjepa_mini.data import SeedRange, make_clip  # noqa: E402
from vjepa_mini.evaluate import RawPatches, clip_batches, labels  # noqa: E402
from vjepa_mini.model import JEPA, ModelConfig  # noqa: E402
from vjepa_mini.probe import extract, fit_probe  # noqa: E402
from vjepa_mini.train import load  # noqa: E402

TR = SeedRange("diag_train", 0, 2000)  # subset of the probe-train split
TE = SeedRange("diag_test", 1_000_000, 1_001_000)  # subset of the probe-test split


def mlp_acc(X, Xt, y, yt, k, steps=300):
    mu, sd = X.mean(0), X.std(0) + 1e-5
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, k))
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(m((X - mu) / sd), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (m((Xt - mu) / sd).argmax(-1) == yt).float().mean().item()


def lin_acc(X, Xt, y, yt, k):
    mu, sd = X.mean(0), X.std(0) + 1e-5
    torch.manual_seed(0)
    m = nn.Linear(X.shape[1], k)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(300):
        loss = F.cross_entropy(m((X - mu) / sd), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (m((Xt - mu) / sd).argmax(-1) == yt).float().mean().item()


def far_token_index(split, cfg):
    T, H, W = cfg.grid
    _, ph, pw = cfg.tubelet
    cy, cx = np.mgrid[0:H, 0:W]
    cy, cx = cy * ph + ph / 2, cx * pw + pw / 2
    out = []
    for s in split.seeds():
        p = make_clip(s)[1]["_pos"]
        d = np.min(np.sqrt((cx[None] - p[:, 0, None, None]) ** 2 + (cy[None] - p[:, 1, None, None]) ** 2), 0)
        out.append(int(np.argmax(d)))  # time slot 0
    return torch.tensor(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vjepa", default="runs/pilot_batch")
    ap.add_argument("--vic", default="runs/vic_s0")
    ap.add_argument("--out", default="results/diagnostics.json")
    a = ap.parse_args()
    cfg = ModelConfig()
    ytr, yte = labels(TR), labels(TE)
    res = {}

    # D1
    P = torch.tensor(np.array([make_clip(s)[1]["_pos"].reshape(-1) for s in TR.seeds()]))
    Pt = torch.tensor(np.array([make_clip(s)[1]["_pos"].reshape(-1) for s in TE.seeds()]))
    res["D1_oracle_positions"] = {t: mlp_acc(P, Pt, ytr[t], yte[t], k) for t, k in (("motion", 4), ("dir_x", 2))}
    print(res, flush=True)

    torch.manual_seed(1000)
    encs = {
        "raw-patches": RawPatches(cfg),
        "random-init": JEPA(cfg).encoder.eval(),
        "V-JEPA": load(Path(a.vjepa) / "ckpt.pt").eval_encoder(),
        "V-JEPA + VICReg": load(Path(a.vic) / "ckpt.pt").eval_encoder(),
    }
    ftr, fte = far_token_index(TR, cfg), far_token_index(TE, cfg)
    res["D2_readout_floor"], res["D3_far_token_colour"] = {}, {}
    for name, enc in encs.items():
        X = extract(enc, clip_batches(TR, False))
        Xt = extract(enc, clip_batches(TE, False))
        if name == "raw-patches":
            res["D2_readout_floor"] = {
                p: fit_probe("dir_x", X, ytr["dir_x"], Xt, yte["dir_x"], probe=p, n_slots=cfg.grid[0]).value
                for p in ("attentive", "st-attentive")
            }
            print(res["D2_readout_floor"], flush=True)
        g = X.float()[torch.arange(len(X)), ftr]
        gt = Xt.float()[torch.arange(len(Xt)), fte]
        res["D3_far_token_colour"][name] = lin_acc(g, gt, ytr["colour"], yte["colour"], 6)
        print(name, res["D3_far_token_colour"][name], flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
