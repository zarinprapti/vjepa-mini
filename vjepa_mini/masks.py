"""V-JEPA multi-block spatiotemporal ("tube") masking.

A target region is the union of several random spatial rectangles, extended through
*all* time steps. Extending through time matters: if a patch is hidden at time t but
visible at t+1, the predictor can copy it and never has to model dynamics.

Token index convention (shared with the model): idx = t * (H*W) + h * W + w,
which is exactly the order produced by Conv3d(...).flatten(2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class BlockSpec:
    n_blocks: int
    scale: tuple[float, float]  # fraction of the spatial grid per block
    aspect: tuple[float, float] = (0.75, 1.5)


# V-JEPA's two mask families: many small blocks (short-range) and a few big ones (long-range).
SHORT_RANGE = BlockSpec(n_blocks=8, scale=(0.15, 0.15))
LONG_RANGE = BlockSpec(n_blocks=2, scale=(0.7, 0.7))


def sample_spatial_mask(grid_hw: tuple[int, int], spec: BlockSpec, rng: np.random.Generator) -> np.ndarray:
    """Boolean [H, W]; True = target (hidden from the context encoder)."""
    H, W = grid_hw
    for _ in range(100):
        m = np.zeros((H, W), dtype=bool)
        for _ in range(spec.n_blocks):
            area = rng.uniform(*spec.scale) * H * W
            ar = math.exp(rng.uniform(math.log(spec.aspect[0]), math.log(spec.aspect[1])))
            h = int(np.clip(round(math.sqrt(area * ar)), 1, H))
            w = int(np.clip(round(math.sqrt(area / ar)), 1, W))
            top = rng.integers(0, H - h + 1)
            left = rng.integers(0, W - w + 1)
            m[top : top + h, left : left + w] = True
        if 0 < m.sum() < H * W:  # need both a context and a target
            return m
    raise RuntimeError("could not sample a valid mask; grid too small for spec")


def tube_indices(spatial: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Extend a spatial mask through time; return (context_idx, target_idx)."""
    full = np.broadcast_to(spatial.reshape(1, -1), (T, spatial.size)).reshape(-1)
    return np.flatnonzero(~full), np.flatnonzero(full)


def sample_batch_masks(
    batch: int, grid: tuple[int, int, int], spec: BlockSpec, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample masks, truncated to a common length so the batch is rectangular.

    Truncation drops random indices (never adds), so context and target stay disjoint.
    Returns LongTensors ctx [B, Nc], tgt [B, Nt], each row sorted.
    """
    T, H, W = grid
    ctxs, tgts = [], []
    for _ in range(batch):
        c, t = tube_indices(sample_spatial_mask((H, W), spec, rng), T)
        ctxs.append(c)
        tgts.append(t)
    nc = min(len(c) for c in ctxs)
    nt = min(len(t) for t in tgts)

    def trunc(a: np.ndarray, n: int) -> np.ndarray:
        return np.sort(rng.choice(a, size=n, replace=False)) if len(a) > n else a

    ctx = torch.from_numpy(np.stack([trunc(c, nc) for c in ctxs])).long()
    tgt = torch.from_numpy(np.stack([trunc(t, nt) for t in tgts])).long()
    return ctx, tgt
