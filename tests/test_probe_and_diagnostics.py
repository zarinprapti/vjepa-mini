"""The evaluation harness must (a) recover a planted effect and (b) return a clean null."""
import torch

from vjepa_mini.diagnostics import content_stats, effective_rank
from vjepa_mini.probe import chance_level, fit_probe

N_TR, N_TE, L, D = 600, 300, 16, 32
# Real encoder tokens always carry a positional code; without one no probe could tell
# token 5 from token 6, so the planted-signal test includes a fixed code too.
POS = torch.randn(L, D, generator=torch.Generator().manual_seed(99)) * 2


def _planted(n, gen, signal: bool):
    y = torch.randint(0, 2, (n,), generator=gen)
    X = torch.randn(n, L, D, generator=gen) + POS
    if signal:  # label lives in ONE token, one direction: attentive probe should find it
        X[:, 5, 0] += 3.0 * (2 * y.float() - 1)
    return X, y


def test_attentive_probe_recovers_planted_signal():
    g = torch.Generator().manual_seed(0)
    Xtr, ytr = _planted(N_TR, g, True)
    Xte, yte = _planted(N_TE, g, True)
    r = fit_probe("dir_x", Xtr, ytr, Xte, yte, probe="attentive", epochs=40)
    assert r.value > 0.9


def test_st_attentive_probe_recovers_temporal_order_and_nulls_without_it():
    """Signal = WHICH time slot holds the marker. Recoverable in order; chance once slots are shuffled.
    Uses the real probe-train size (3000): at 1200 samples the content-standardised probe reaches only ~0.89."""
    g = torch.Generator().manual_seed(4)

    def make(n, shuffle):
        y = torch.randint(0, 2, (n,), generator=g)
        X = torch.randn(n, L, D, generator=g)
        X[:, 1, 0] += 4.0  # marker in slot 0 (tokens 0-3) ...
        X[y == 1, 13, 0] += 4.0  # ... and, for class 1, also in slot 3 (tokens 12-15)
        X[y == 0, 9, 0] += 4.0  # class 0: in slot 2 instead -> same token count, different time
        if shuffle:
            Xs = X.view(n, 4, L // 4, D)
            X = torch.stack([Xs[i, torch.randperm(4, generator=g)] for i in range(n)]).view(n, L, D)
        return X + POS, y  # position code added AFTER shuffling, as for a shuffled input clip

    Xtr, ytr = make(3000, False)
    Xte, yte = make(N_TE, False)
    assert fit_probe("dir_x", Xtr, ytr, Xte, yte, probe="st-attentive", n_slots=4, epochs=40).value > 0.9
    Xtr, ytr = make(3000, True)
    Xte, yte = make(N_TE, True)
    assert abs(fit_probe("dir_x", Xtr, ytr, Xte, yte, probe="st-attentive", n_slots=4, epochs=40).value - 0.5) < 0.1


def test_probe_returns_null_on_pure_noise():
    g = torch.Generator().manual_seed(1)
    Xtr, ytr = _planted(N_TR, g, False)
    Xte, yte = _planted(N_TE, g, False)
    r = fit_probe("dir_x", Xtr, ytr, Xte, yte, probe="attentive", epochs=40)
    assert abs(r.value - 0.5) < 0.1


def test_regression_probe_and_r2():
    g = torch.Generator().manual_seed(2)
    y = torch.rand(N_TR + N_TE, generator=g) * 2
    X = torch.randn(N_TR + N_TE, L, D, generator=g)
    X[:, :, 3] += 3 * y[:, None]
    r = fit_probe("speed", X[:N_TR], y[:N_TR], X[N_TR:], y[N_TR:], probe="linear", epochs=60)
    assert r.metric == "R2" and r.value > 0.8
    assert abs(chance_level("reg", y[:N_TR], y[N_TR:])) < 0.05


def test_effective_rank_bounds():
    g = torch.Generator().manual_seed(3)
    iso = torch.randn(4000, 16, generator=g)
    assert effective_rank(iso) > 14
    rank1 = torch.randn(4000, 1, generator=g) * torch.randn(1, 16, generator=g)
    assert effective_rank(rank1) < 1.5


def test_content_stats_detects_collapse():
    """Identical content across clips (only positional structure) must read as collapsed."""
    pos = torch.randn(1, L, D)
    collapsed = pos.expand(50, -1, -1).clone()
    healthy = pos + torch.randn(50, L, D)
    assert content_stats(collapsed)["content_std"] < 1e-6
    assert content_stats(healthy)["content_std"] > 0.05
