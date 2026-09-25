import numpy as np
import pytest
import torch

from vjepa_mini.masks import SHORT_RANGE, sample_batch_masks
from vjepa_mini.model import JEPA, ModelConfig, VideoViT, gather_tokens, patchify

TINY = ModelConfig(frames=8, size=16, tubelet=(2, 4, 4), dim=32, depth=2, heads=2, pred_dim=24, pred_depth=1, pred_heads=2)


def test_patchify_uses_same_token_order_as_conv_embedding():
    """Light up one tubelet; both patchify and the Conv3d embedding must put it at the same index."""
    enc = VideoViT(TINY)
    torch.nn.init.zeros_(enc.embed.bias)
    x = torch.zeros(1, 3, TINY.frames, TINY.size, TINY.size)
    t, h, w = 2, 1, 3
    pt, ph, pw = TINY.tubelet
    x[:, :, t * pt : (t + 1) * pt, h * ph : (h + 1) * ph, w * pw : (w + 1) * pw] = 1.0
    T, H, W = TINY.grid
    expected = t * H * W + h * W + w
    p = patchify(x, TINY.tubelet)
    assert p[0].abs().sum(-1).nonzero().flatten().tolist() == [expected]
    emb = enc.embed(x).flatten(2).transpose(1, 2)
    assert emb[0].abs().sum(-1).nonzero().flatten().tolist() == [expected]


def test_encoder_shapes_with_and_without_keep():
    enc = VideoViT(TINY)
    x = torch.randn(2, 3, TINY.frames, TINY.size, TINY.size)
    assert enc(x).shape == (2, TINY.n_tokens, TINY.dim)
    keep = torch.tensor([[0, 3, 5], [1, 2, 9]])
    assert enc(x, keep).shape == (2, 3, TINY.dim)


def test_gather_tokens():
    x = torch.arange(2 * 5 * 3).float().view(2, 5, 3)
    out = gather_tokens(x, torch.tensor([[4, 0], [1, 1]]))
    assert torch.equal(out[0, 0], x[0, 4]) and torch.equal(out[1, 1], x[1, 1])


@pytest.mark.parametrize("mode", ["latent", "pixel"])
def test_loss_backprops_into_encoder_and_predictor_only(mode):
    m = JEPA(TINY, mode)
    x = torch.randn(4, 3, TINY.frames, TINY.size, TINY.size)
    masks = [sample_batch_masks(4, TINY.grid, SHORT_RANGE, np.random.default_rng(0))]
    m.loss(x, masks).backward()
    assert all(p.grad is not None for p in m.encoder.parameters())
    assert m.predictor.out.weight.grad is not None
    if mode == "latent":
        assert all(p.grad is None and not p.requires_grad for p in m.target_encoder.parameters())


def test_ema_update():
    m = JEPA(TINY, "latent")
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(1.0)
    before = [p.clone() for p in m.target_encoder.parameters()]
    m.ema_update(1.0)  # momentum 1 -> frozen
    assert all(torch.equal(a, b) for a, b in zip(before, m.target_encoder.parameters()))
    m.ema_update(0.0)  # momentum 0 -> copy
    assert all(torch.equal(a, b) for a, b in zip(m.encoder.parameters(), m.target_encoder.parameters()))


def test_predictor_depends_on_visible_context():
    """Guard against a predictor that ignores the context and outputs a constant."""
    m = JEPA(TINY, "pixel")
    x1 = torch.randn(1, 3, TINY.frames, TINY.size, TINY.size)
    x2 = torch.randn(1, 3, TINY.frames, TINY.size, TINY.size)
    ctx, tgt = sample_batch_masks(1, TINY.grid, SHORT_RANGE, np.random.default_rng(0))
    p1 = m.predictor(m.encoder(x1, ctx), ctx, tgt)
    p2 = m.predictor(m.encoder(x2, ctx), ctx, tgt)
    assert not torch.allclose(p1, p2)


def test_tiny_model_overfits_one_batch():
    """Sanity check the optimisation path on real (structured) clips; pure noise is unpredictable."""
    from vjepa_mini.data import WorldConfig, make_batch

    cfg = ModelConfig(frames=8, size=32, tubelet=(2, 8, 8), dim=32, depth=2, heads=2, pred_dim=24, pred_depth=1, pred_heads=2)
    torch.manual_seed(0)
    m = JEPA(cfg, "pixel")
    x, _ = make_batch(range(4), WorldConfig(frames=8, noise=0.0))
    masks = [sample_batch_masks(4, cfg.grid, SHORT_RANGE, np.random.default_rng(0))]
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = m.loss(x, masks).item()
    for _ in range(150):
        opt.zero_grad()
        loss = m.loss(x, masks)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_vicreg_terms_penalise_collapse_but_not_positional_structure():
    cfg = ModelConfig(**{**TINY.__dict__, "vic_weight": 1.0})
    m = JEPA(cfg, "latent")
    pos = torch.randn(1, 10, cfg.dim)
    collapsed = pos.expand(64, -1, -1)  # identical content in every clip, only position varies
    healthy = pos + torch.randn(64, 10, cfg.dim)
    v_col, _ = m.vic_terms(collapsed)
    v_ok, _ = m.vic_terms(healthy)
    assert v_col > 0.45 and v_ok < 1e-3
    x = torch.randn(4, 3, TINY.frames, TINY.size, TINY.size)
    masks = [sample_batch_masks(4, TINY.grid, SHORT_RANGE, np.random.default_rng(0))]
    loss, stats = m.loss(x, masks, return_stats=True)
    assert {"vic_var", "vic_cov", "loss_ratio"} <= set(stats)
    loss.backward()
