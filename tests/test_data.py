import numpy as np
import pytest
import torch

from vjepa_mini.data import (
    MOTIONS,
    PRETRAIN,
    PROBE_TEST,
    PROBE_TRAIN,
    LeakageError,
    SeedRange,
    WorldConfig,
    assert_disjoint,
    make_batch,
    make_clip,
    shuffle_time,
)


def test_clip_is_deterministic_in_seed():
    a, la = make_clip(7)
    b, lb = make_clip(7)
    c, _ = make_clip(8)
    assert np.array_equal(a, b) and la["motion"] == lb["motion"]
    assert not np.array_equal(a, c)


def test_shape_and_range():
    x, lab = make_clip(0)
    cfg = WorldConfig()
    assert x.shape == (3, cfg.frames, cfg.size, cfg.size)
    assert x.min() >= -0.5 and x.max() <= 0.5
    assert 0 <= lab["motion"] < len(MOTIONS)


def test_speed_label_matches_trajectory():
    _, lab = make_clip(3)
    pos = lab["_pos"]
    assert lab["speed"] == pytest.approx(np.linalg.norm(np.diff(pos, axis=0), axis=1).mean())


def test_object_stays_on_canvas_for_all_motion_types():
    cfg = WorldConfig()
    seen = set()
    for s in range(300):
        _, lab = make_clip(s, cfg)
        seen.add(lab["motion"])
        assert lab["_pos"].min() >= 0 and lab["_pos"].max() <= cfg.size - 1
    assert seen == set(range(len(MOTIONS)))


def test_labels_are_roughly_balanced():
    _, y = make_batch(range(2000))
    for task, k in (("motion", 4), ("shape", 2), ("dir_x", 2)):
        frac = torch.bincount(y[task], minlength=k).float() / 2000
        assert frac.min() > 0.5 / k, (task, frac)


def test_canonical_splits_are_disjoint_and_overlap_is_caught():
    assert_disjoint(PRETRAIN, PROBE_TRAIN, PROBE_TEST)
    with pytest.raises(LeakageError):
        assert_disjoint(PROBE_TRAIN, SeedRange("oops", 2_999, 5_000))


def test_shuffle_time_permutes_chunks_only():
    x, _ = make_batch(range(4))
    g = torch.Generator().manual_seed(0)
    xs = shuffle_time(x, 4, g)
    B, C, T, H, W = x.shape
    chunks = x.view(B, C, T // 4, 4, H, W)
    s_chunks = xs.view(B, C, T // 4, 4, H, W)
    for b in range(B):  # every shuffled chunk is an intact original chunk
        for j in range(T // 4):
            assert any(torch.equal(s_chunks[b, :, j], chunks[b, :, k]) for k in range(T // 4))
    assert not torch.equal(x, xs)
