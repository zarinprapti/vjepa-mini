"""Representation-collapse diagnostics.

JEPA objectives have a trivial solution: map every input to the same vector, and
prediction error is zero. The EMA target + predictor asymmetry is what (empirically)
prevents it, so we *measure* collapse rather than assume it away.
"""
from __future__ import annotations

import torch


def feature_std(z: torch.Tensor) -> float:
    """Mean over dims of the across-sample std of (L2-normalised) features z [N, D].
    Collapse -> 0. An isotropic distribution on the sphere -> 1/sqrt(D)."""
    z = torch.nn.functional.normalize(z.float(), dim=-1)
    return z.std(0).mean().item()


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of normalised singular values) of centred z [N, D] (Roy & Vetterli 2007).
    Ranges from 1 (rank-one / dimensional collapse) to D (isotropic)."""
    z = z.float() - z.float().mean(0)
    s = torch.linalg.svdvals(z)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


def content_stats(tokens: torch.Tensor, max_rows: int = 8192) -> dict:
    """Collapse diagnostics on token features [N, L, D].

    Positional embeddings are identical across clips, so we remove the per-position
    mean first: what remains is the part of the representation that depends on the
    *content* of the clip. Collapse means this residual goes to zero (std) or to a
    low-dimensional subspace (effective rank)."""
    z = torch.nn.functional.normalize(tokens.float(), dim=-1)
    resid = z - z.mean(0, keepdim=True)
    flat = resid.reshape(-1, z.shape[-1])
    if flat.shape[0] > max_rows:
        flat = flat[torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(0))[:max_rows]]
    return {"content_std": resid.std(0).mean().item(), "content_eff_rank": effective_rank(flat)}
