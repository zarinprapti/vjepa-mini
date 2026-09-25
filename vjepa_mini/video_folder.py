"""Adapter for real video (UCF101, Something-Something-v2, your own clips).

Decoding is kept out of the training loop: first convert videos to fixed-length
uint8 clips with `scripts/extract_clips.py` (needs PyAV: `pip install av`), then
train from the resulting .npy files with this dataset. Each file is [T, H, W, 3].

Status: the .npy loading path is unit-tested; the extraction script has NOT been run
in this repo's CI (no dataset is bundled). Treat real-video results as future work.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class NpyClipFolder(Dataset):
    def __init__(self, root: str | Path, frames: int = 16, size: int = 32, labels: dict[str, int] | None = None):
        self.files = sorted(Path(root).rglob("*.npy"))
        if not self.files:
            raise FileNotFoundError(f"no .npy clips under {root}")
        self.frames, self.size, self.labels = frames, size, labels or {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        a = np.load(self.files[i])  # [T, H, W, 3] uint8
        if a.ndim != 4 or a.shape[-1] != 3:
            raise ValueError(f"{self.files[i]}: expected [T,H,W,3], got {a.shape}")
        T = a.shape[0]
        idx = np.linspace(0, T - 1, self.frames).round().astype(int)  # uniform temporal sampling
        x = torch.from_numpy(a[idx]).float().div(255).permute(3, 0, 1, 2)  # [3, T, H, W]
        x = torch.nn.functional.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = x - 0.5  # same range as BounceWorld
        return x, self.labels.get(self.files[i].stem, -1)
