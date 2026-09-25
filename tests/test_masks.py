import numpy as np
import torch

from vjepa_mini.masks import LONG_RANGE, SHORT_RANGE, sample_batch_masks, sample_spatial_mask, tube_indices

GRID = (4, 8, 8)


def test_context_and_target_are_disjoint_and_nonempty():
    rng = np.random.default_rng(0)
    for spec in (SHORT_RANGE, LONG_RANGE):
        ctx, tgt = sample_batch_masks(16, GRID, spec, rng)
        assert ctx.shape[0] == tgt.shape[0] == 16
        assert ctx.shape[1] > 0 and tgt.shape[1] > 0
        for c, t in zip(ctx, tgt):
            assert len(set(c.tolist()) & set(t.tolist())) == 0
            assert c.max() < np.prod(GRID) and t.max() < np.prod(GRID)


def test_tube_mask_hides_same_location_at_every_time():
    """A hidden patch must be hidden at all times, otherwise the predictor can copy it."""
    rng = np.random.default_rng(1)
    m = sample_spatial_mask(GRID[1:], SHORT_RANGE, rng)
    ctx, tgt = tube_indices(m, GRID[0])
    HW = GRID[1] * GRID[2]
    spatial_of_tgt = {i % HW for i in tgt}
    spatial_of_ctx = {i % HW for i in ctx}
    assert spatial_of_tgt.isdisjoint(spatial_of_ctx)
    assert len(tgt) == GRID[0] * m.sum()


def test_long_range_masks_hide_more_than_short_range():
    rng = np.random.default_rng(2)
    s = np.mean([sample_spatial_mask(GRID[1:], SHORT_RANGE, rng).mean() for _ in range(200)])
    l = np.mean([sample_spatial_mask(GRID[1:], LONG_RANGE, rng).mean() for _ in range(200)])
    assert l > s


def test_indices_sorted():
    ctx, tgt = sample_batch_masks(8, GRID, SHORT_RANGE, np.random.default_rng(3))
    assert torch.equal(ctx, ctx.sort(1).values) and torch.equal(tgt, tgt.sort(1).values)
