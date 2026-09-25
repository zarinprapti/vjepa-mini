"""Self-supervised pretraining (V-JEPA latent prediction, or the pixel baseline).

    python -m vjepa_mini.train --mode latent --steps 3000 --out runs/jepa_s0
    python -m vjepa_mini.train --mode pixel  --steps 3000 --out runs/pixel_s0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import PRETRAIN, PROBE_TEST, PROBE_TRAIN, WorldConfig, assert_disjoint, make_batch
from .diagnostics import content_stats
from .masks import LONG_RANGE, SHORT_RANGE, sample_batch_masks
from .model import JEPA, ModelConfig


def cosine(step: int, total: int, warmup: int, peak: float, final: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * t))


def ema_momentum(step: int, total: int, start: float = 0.996, end: float = 1.0) -> float:
    """Linear ramp as in I-JEPA / V-JEPA: target becomes slower as training proceeds."""
    return start + (end - start) * step / total


def train(args) -> dict:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    assert_disjoint(PRETRAIN, PROBE_TRAIN, PROBE_TEST)  # structural leakage guard

    wcfg = WorldConfig()
    mcfg = ModelConfig(frames=wcfg.frames, size=wcfg.size, target_norm=args.target_norm, vic_weight=args.vic)
    model = JEPA(mcfg, mode=args.mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))

    # Fixed monitoring batch drawn from the *pretraining* range (never from probe splits).
    mon_x, _ = make_batch(range(PRETRAIN.stop - 128, PRETRAIN.stop), wcfg)
    seed_base = PRETRAIN.start + args.seed * 100_000_000  # each run streams its own clips

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for step in range(args.steps):
        lr = cosine(step, args.steps, args.warmup, args.lr, args.lr * 0.01)
        for g in opt.param_groups:
            g["lr"] = lr
        seeds = range(seed_base + step * args.batch, seed_base + (step + 1) * args.batch)
        x, _ = make_batch(seeds, wcfg)
        masks = [sample_batch_masks(args.batch, mcfg.grid, spec, rng) for spec in (SHORT_RANGE, LONG_RANGE)]

        loss, lstats = model.loss(x, masks, return_stats=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        m = ema_momentum(step, args.steps)
        model.ema_update(m)

        if step % args.log_every == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                z = model.eval_encoder()(mon_x)
            model.train()
            rec = {
                "step": step,
                "loss": loss.item(),
                **lstats,
                "lr": lr,
                "ema": m,
                **content_stats(z),
                "elapsed_s": round(time.time() - t0, 1),
            }
            log.append(rec)
            print(json.dumps(rec), flush=True)

    torch.save({"state": model.state_dict(), "model_cfg": asdict(mcfg), "mode": args.mode, "args": vars(args)}, out / "ckpt.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))
    return {"log": log, "path": str(out / "ckpt.pt")}


def load(path: str | Path) -> JEPA:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["model_cfg"]
    cfg["tubelet"] = tuple(cfg["tubelet"])
    model = JEPA(ModelConfig(**cfg), mode=ck["mode"])
    model.load_state_dict(ck["state"])
    return model.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["latent", "pixel"], default="latent")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vic", type=float, default=0.0, help="VICReg regulariser weight (0 = plain V-JEPA)")
    ap.add_argument("--target-norm", choices=["layer", "batch"], default="batch")
    ap.add_argument("--out", default="runs/jepa")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
