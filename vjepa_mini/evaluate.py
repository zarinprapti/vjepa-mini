"""Evaluation suite: frozen-feature probes + controls.

    python -m vjepa_mini.evaluate --latent runs/latent_s0 runs/latent_s1 \
                                  --pixel  runs/pixel_s0  runs/pixel_s1 --out results

Design (fixed before looking at results):
  encoders   V-JEPA (latent prediction) | pixel prediction (same arch/masks/steps)
             | random-init encoder (architecture prior) | raw patches (+pos) (input floor)
  tasks      static (shape, colour), dynamics (motion, speed), temporal-order (dir_x)
  controls   train AND test the probe on shuffled clips.
             time-shuffled : whole tubelets permuted. Kills order BETWEEN tokens but
                             keeps motion inside each tubelet - so it is NOT a null for
                             dir_x (pre-registered as one; the data showed otherwise).
             frame-shuffled: single frames permuted. Kills all temporal order; dir_x
                             must fall to chance. This is the strict null.
  splits     probe-train seeds [0, 3000), probe-test seeds [1e6, 1e6+1000),
             pretraining seeds >= 1e7 — checked by `assert_disjoint`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import PRETRAIN, PROBE_TEST, PROBE_TRAIN, TASKS, SeedRange, WorldConfig, assert_disjoint, make_batch, shuffle_time
from .model import JEPA, ModelConfig, patchify, sincos_3d
from .probe import extract, fit_probe
from .train import load

torch.set_num_threads(max(1, torch.get_num_threads()))


class RawPatches(torch.nn.Module):
    """Input-space floor: raw tubelet pixels concatenated with a fixed position code."""

    def __init__(self, cfg: ModelConfig, pos_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("pos", sincos_3d(pos_dim, cfg.grid), persistent=False)

    def forward(self, x):
        p = patchify(x, self.cfg.tubelet)
        return torch.cat([p, self.pos.expand(p.shape[0], -1, -1)], -1)


CONDITIONS = {  # name -> shuffle chunk length in frames (None = frames in order)
    "ordered": None,
    "time-shuffled": 4,  # permute whole tubelets: kills BETWEEN-token order, keeps motion inside a tubelet
    "frame-shuffled": 1,  # permute single frames: kills all temporal order -> the strict null
}


def clip_batches(split, shuffle, batch: int = 100, wcfg=WorldConfig(), chunk: int = 4):
    """shuffle: False/None = in order; True = tubelet chunks (`chunk`); an int = that chunk length."""
    if shuffle is True:
        shuffle = chunk
    g = torch.Generator().manual_seed(12345)
    seeds = list(split.seeds())
    for i in range(0, len(seeds), batch):
        x, _ = make_batch(seeds[i : i + batch], wcfg)
        yield shuffle_time(x, shuffle, g) if shuffle else x


def labels(split, wcfg=WorldConfig()):
    _, y = make_batch(split.seeds(), wcfg)
    return y


def build_encoders(args) -> list[tuple[str, int, torch.nn.Module]]:
    encs = []
    for fam, paths in (
        ("V-JEPA", args.latent),
        ("V-JEPA (LN targets)", args.latent_ln),
        ("V-JEPA + VICReg", args.latent_vic),
        ("pixel-pred", args.pixel),
    ):
        for s, p in enumerate(paths or []):
            encs.append((fam, s, load(Path(p) / "ckpt.pt").eval_encoder().eval()))
    cfg = ModelConfig()
    for s in range(args.random_seeds):
        torch.manual_seed(1000 + s)
        encs.append(("random-init", s, JEPA(cfg).encoder.eval()))
    encs.append(("raw-patches", 0, RawPatches(cfg).eval()))
    return encs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", nargs="*", default=[])
    ap.add_argument("--pixel", nargs="*", default=[])
    ap.add_argument("--latent-ln", nargs="*", default=[], help="vanilla LayerNorm-target V-JEPA runs (ablation)")
    ap.add_argument("--latent-vic", nargs="*", default=[], help="V-JEPA + VICReg regulariser runs")
    ap.add_argument("--probes", nargs="*", default=["st-attentive", "linear"])
    ap.add_argument("--conditions", nargs="*", default=["ordered", "time-shuffled", "frame-shuffled"])
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--random-seeds", type=int, default=2)
    ap.add_argument("--probe-seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default="results", help="output file stem inside --out")
    ap.add_argument("--n-train", type=int, default=len(PROBE_TRAIN), help="subset for smoke tests")
    ap.add_argument("--n-test", type=int, default=len(PROBE_TEST))
    args = ap.parse_args(argv)

    tr = SeedRange(PROBE_TRAIN.name, PROBE_TRAIN.start, PROBE_TRAIN.start + args.n_train)
    te = SeedRange(PROBE_TEST.name, PROBE_TEST.start, PROBE_TEST.start + args.n_test)
    assert_disjoint(PRETRAIN, PROBE_TRAIN, PROBE_TEST)
    assert_disjoint(PRETRAIN, tr, te)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ytr, yte = labels(tr), labels(te)
    tasks = args.tasks

    rows = []
    for fam, pseed, enc in build_encoders(args):
        for cond in args.conditions:
            Xtr = extract(enc, clip_batches(tr, CONDITIONS[cond]))
            Xte = extract(enc, clip_batches(te, CONDITIONS[cond]))
            for task in tasks:
                for probe in args.probes:
                    for s in range(args.probe_seeds):
                        r = fit_probe(
                            task, Xtr, ytr[task], Xte, yte[task], probe=probe, seed=s,
                            epochs=args.epochs, n_slots=ModelConfig().grid[0],
                        )
                        row = {
                            "encoder": fam,
                            "pretrain_seed": pseed,
                            "condition": cond,
                            "task": task,
                            "family": TASKS[task][2],
                            "probe": probe,
                            "probe_seed": s,
                            "metric": r.metric,
                            "value": r.value,
                            "chance": r.chance,
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
            (out / f"{args.name}.json").write_text(json.dumps(rows, indent=1))
            del Xtr, Xte


if __name__ == "__main__":
    main()
