import numpy as np
import pytest

from vjepa_mini.model import JEPA, ModelConfig
from vjepa_mini.video_folder import NpyClipFolder


def test_npy_clip_folder_feeds_the_model(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(3):
        np.save(tmp_path / f"clip{i}.npy", rng.integers(0, 256, (40, 48, 64, 3), dtype=np.uint8))
    ds = NpyClipFolder(tmp_path, frames=16, size=32, labels={"clip1": 7})
    x, y = ds[1]
    assert x.shape == (3, 16, 32, 32) and y == 7
    assert -0.5 <= x.min() and x.max() <= 0.5
    enc = JEPA(ModelConfig(dim=32, depth=1, heads=2, pred_dim=16, pred_depth=1, pred_heads=2)).encoder
    assert enc(x[None]).shape[:2] == (1, ModelConfig().n_tokens)


def test_rejects_bad_shapes(tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros((10, 32, 32), dtype=np.uint8))
    with pytest.raises(ValueError):
        NpyClipFolder(tmp_path)[0]
