"""Video ViT encoder, JEPA predictor, and the V-JEPA / pixel-prediction wrapper."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- positional embedding
def _sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2))
    out = np.einsum("m,d->md", pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_3d(dim: int, grid: tuple[int, int, int]) -> torch.Tensor:
    """Fixed 3D sin-cos embedding [T*H*W, dim]; dim split 1/4 time, 3/8 h, 3/8 w."""
    T, H, W = grid
    dt = dim // 4 // 2 * 2
    dh = (dim - dt) // 2 // 2 * 2
    dw = dim - dt - dh
    t, h, w = np.meshgrid(np.arange(T), np.arange(H), np.arange(W), indexing="ij")
    emb = np.concatenate([_sincos_1d(dt, t), _sincos_1d(dh, h), _sincos_1d(dw, w)], axis=1)
    return torch.from_numpy(emb).float()


def gather_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, N, D], idx [B, n] -> [B, n, D]."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


# ---------------------------------------------------------------- building blocks
class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


@dataclass
class ModelConfig:
    frames: int = 16
    size: int = 32
    channels: int = 3
    tubelet: tuple[int, int, int] = (4, 4, 4)
    dim: int = 128
    depth: int = 5
    heads: int = 4
    pred_dim: int = 96
    pred_depth: int = 3
    pred_heads: int = 4
    # "layer": vanilla V-JEPA (LayerNorm'd EMA features).  "batch": additionally remove
    # the per-position batch mean and divide by the per-dim batch std, so a representation
    # that ignores content cannot achieve low loss (see README, "Pilot: shortcut collapse").
    target_norm: str = "batch"
    # VICReg-style regulariser (LeCun 2022, "A Path Towards Autonomous Machine Intelligence"):
    # variance hinge + covariance penalty on the online encoder's per-position content
    # residuals. 0 disables it (plain V-JEPA).
    vic_weight: float = 0.0
    vic_gamma: float = 0.5
    vic_cov: float = 0.01

    @property
    def grid(self) -> tuple[int, int, int]:
        pt, ph, pw = self.tubelet
        return self.frames // pt, self.size // ph, self.size // pw

    @property
    def n_tokens(self) -> int:
        T, H, W = self.grid
        return T * H * W

    @property
    def patch_volume(self) -> int:
        pt, ph, pw = self.tubelet
        return self.channels * pt * ph * pw


class VideoViT(nn.Module):
    """Tubelet-embedding ViT. `keep` selects which tokens enter the transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Conv3d(cfg.channels, cfg.dim, kernel_size=cfg.tubelet, stride=cfg.tubelet)
        self.register_buffer("pos", sincos_3d(cfg.dim, cfg.grid), persistent=False)
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        z = self.embed(x).flatten(2).transpose(1, 2) + self.pos  # [B, N, D], t-major order
        if keep is not None:
            z = gather_tokens(z, keep)
        for blk in self.blocks:
            z = blk(z)
        return self.norm(z)


class Predictor(nn.Module):
    """Narrow transformer: context tokens + positional mask tokens -> target predictions."""

    def __init__(self, cfg: ModelConfig, out_dim: int):
        super().__init__()
        self.inp = nn.Linear(cfg.dim, cfg.pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("pos", sincos_3d(cfg.pred_dim, cfg.grid), persistent=False)
        self.blocks = nn.ModuleList(Block(cfg.pred_dim, cfg.pred_heads) for _ in range(cfg.pred_depth))
        self.norm = nn.LayerNorm(cfg.pred_dim)
        self.out = nn.Linear(cfg.pred_dim, out_dim)

    def forward(self, ctx_tokens: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        B = ctx_tokens.shape[0]
        pos = self.pos.unsqueeze(0).expand(B, -1, -1)
        c = self.inp(ctx_tokens) + gather_tokens(pos, ctx_idx)
        m = self.mask_token.expand(B, tgt_idx.shape[1], -1) + gather_tokens(pos, tgt_idx)
        z = torch.cat([c, m], dim=1)
        for blk in self.blocks:
            z = blk(z)
        return self.out(self.norm(z[:, c.shape[1] :]))


def patchify(x: torch.Tensor, tubelet: tuple[int, int, int]) -> torch.Tensor:
    """[B, C, T, H, W] -> [B, N, C*pt*ph*pw], token order identical to VideoViT.embed."""
    B, C, T, H, W = x.shape
    pt, ph, pw = tubelet
    x = x.reshape(B, C, T // pt, pt, H // ph, ph, W // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(B, (T // pt) * (H // ph) * (W // pw), C * pt * ph * pw)


# ---------------------------------------------------------------- the SSL model
class JEPA(nn.Module):
    """mode='latent': V-JEPA (predict EMA-target-encoder features, L1 loss).
    mode='pixel'  : identical encoder/predictor/masks, but predict normalised pixels
                    (MSE) — the controlled baseline that isolates *what* is predicted.
    """

    def __init__(self, cfg: ModelConfig, mode: str = "latent"):
        super().__init__()
        if mode not in ("latent", "pixel"):
            raise ValueError(mode)
        self.cfg, self.mode = cfg, mode
        self.encoder = VideoViT(cfg)
        out_dim = cfg.dim if mode == "latent" else cfg.patch_volume
        self.predictor = Predictor(cfg, out_dim)
        self.target_encoder = copy.deepcopy(self.encoder) if mode == "latent" else None
        if self.target_encoder is not None:
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def targets(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "pixel":
            # Raw pixels. MAE's per-patch normalisation is omitted: on this data most
            # patches are flat background + sensor noise, and normalising them turns the
            # target into amplified, unpredictable noise.
            return patchify(x, self.cfg.tubelet)
        h = F.layer_norm(self.target_encoder(x), (self.cfg.dim,))
        if self.cfg.target_norm == "batch":
            h = h - h.mean(0, keepdim=True)
            h = h / (h.flatten(0, 1).std(0) + 1e-4)
        return h

    def _crit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(a, b) if self.mode == "latent" else F.mse_loss(a, b)

    def loss(self, x: torch.Tensor, masks: list[tuple[torch.Tensor, torch.Tensor]], return_stats: bool = False):
        """Mean prediction loss over mask families.

        With return_stats, also reports the *position-only* baseline: the loss of predicting
        each target with its per-position batch mean, i.e. the best any predictor can do
        while ignoring the clip's content. loss / pos_only < 1 is evidence of content
        prediction; ~1 means the model only learned where patches are."""
        h = self.targets(x)
        h_pos = h.mean(0, keepdim=True).expand_as(h)
        total, base = x.new_zeros(()), x.new_zeros(())
        for ctx, tgt in masks:
            z = self.encoder(x, keep=ctx)
            pred = self.predictor(z, ctx, tgt)
            y = gather_tokens(h, tgt)
            total = total + self._crit(pred, y)
            with torch.no_grad():
                base = base + self._crit(gather_tokens(h_pos, tgt), y)
        total, base = total / len(masks), base / len(masks)
        stats = {"pos_only_loss": base.item(), "loss_ratio": (total.detach() / base).item()}
        if self.cfg.vic_weight > 0:
            v, c = self.vic_terms(self.encoder(x))
            total = total + self.cfg.vic_weight * (v + self.cfg.vic_cov * c)
            stats.update(vic_var=v.item(), vic_cov=c.item())
        return (total, stats) if return_stats else total

    def vic_terms(self, z: torch.Tensor, max_rows: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
        """Variance / covariance terms on content residuals of all tokens z [B, N, D].
        The per-position batch mean is removed first, so positional structure cannot
        satisfy the variance constraint on its own."""
        r = (z - z.mean(0, keepdim=True)).reshape(-1, z.shape[-1])
        if r.shape[0] > max_rows:
            r = r[torch.randperm(r.shape[0], device=r.device)[:max_rows]]
        std = torch.sqrt(r.var(0) + 1e-4)
        var_loss = F.relu(self.cfg.vic_gamma - std).mean()
        cov = (r.T @ r) / (r.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        return var_loss, (off**2).sum() / z.shape[-1]

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        if self.target_encoder is None:
            return
        for pt, pe in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(momentum).add_(pe.detach(), alpha=1 - momentum)

    def eval_encoder(self) -> VideoViT:
        """The encoder whose representation we evaluate (V-JEPA evaluates the EMA target)."""
        return self.target_encoder if self.mode == "latent" else self.encoder
