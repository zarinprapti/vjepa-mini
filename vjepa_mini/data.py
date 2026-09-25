"""BounceWorld: a procedurally generated video world with known ground-truth factors.

Every clip is generated deterministically from a single integer seed. That property
is what lets the evaluation harness *prove* that pretraining, probe-train and
probe-test clips are disjoint (see `SeedRange` and `assert_disjoint`).

Each clip contains one primary object (coloured disc or square) following one of
four motion laws, plus an optional small grey distractor and pixel noise.

Ground-truth labels for the primary object:
    motion    4-way  {linear, gravity, circular, oscillate}   (dynamics)
    speed     float  mean displacement, px / frame             (dynamics)
    dir_x     binary sign of x-velocity at the middle frame    (strictly temporal)
    shape     binary {disc, square}                             (static appearance)
    colour    6-way  palette index                              (static appearance)

`dir_x` is the key control label: it is invariant to *which* positions the object
visits and depends only on their *order*, so a model that ignores temporal order
must score chance on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

MOTIONS = ("linear", "gravity", "circular", "oscillate")
SHAPES = ("disc", "square")
PALETTE = np.array(
    [
        [0.95, 0.25, 0.25],
        [0.25, 0.85, 0.30],
        [0.25, 0.45, 0.95],
        [0.95, 0.85, 0.20],
        [0.85, 0.30, 0.90],
        [0.20, 0.90, 0.90],
    ],
    dtype=np.float32,
)
TASKS = {  # name -> ("cls", n_classes) or ("reg", 1); plus its family
    "motion": ("cls", len(MOTIONS), "dynamics"),
    "speed": ("reg", 1, "dynamics"),
    "dir_x": ("cls", 2, "temporal-order"),
    "shape": ("cls", len(SHAPES), "static"),
    "colour": ("cls", len(PALETTE), "static"),
}


@dataclass(frozen=True)
class WorldConfig:
    frames: int = 16
    size: int = 32
    radius: tuple[float, float] = (2.5, 4.0)
    speed: tuple[float, float] = (0.6, 2.0)
    gravity: float = 0.22
    restitution: float = 0.85
    distractor: bool = True
    noise: float = 0.03


def _reflect(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Fold coordinates back into [lo, hi] (elastic wall bounce)."""
    span = hi - lo
    q = np.mod(p - lo, 2 * span)
    return lo + np.where(q > span, 2 * span - q, q)


def _trajectory(motion: str, rng: np.random.Generator, cfg: WorldConfig, r: float) -> np.ndarray:
    """Return positions [T, 2] (x, y) for the primary object."""
    T, S = cfg.frames, cfg.size
    lo, hi = r, S - 1 - r
    t = np.arange(T, dtype=np.float64)
    spd = rng.uniform(*cfg.speed)
    if motion == "linear":
        p0 = rng.uniform(lo, hi, size=2)
        th = rng.uniform(0, 2 * np.pi)
        v = spd * np.array([np.cos(th), np.sin(th)])
        pos = _reflect(p0 + t[:, None] * v, lo, hi)
    elif motion == "gravity":
        # Ballistic with an inelastic floor, simulated step by step.
        p = np.array([rng.uniform(lo, hi), rng.uniform(lo, (lo + hi) / 2)])
        v = np.array([rng.choice([-1, 1]) * rng.uniform(0.4, 1.0) * spd, rng.uniform(-1.0, 0.5)])
        pos = np.empty((T, 2))
        for i in range(T):
            pos[i] = p
            v[1] += cfg.gravity
            p = p + v
            if p[1] > hi:  # floor (y grows downward)
                p[1] = hi - (p[1] - hi)
                v[1] = -abs(v[1]) * cfg.restitution
            if p[0] < lo or p[0] > hi:
                p[0] = _reflect(np.array([p[0]]), lo, hi)[0]
                v[0] = -v[0]
    elif motion == "circular":
        R = rng.uniform(4.0, 9.0)
        c = rng.uniform(lo + R, hi - R, size=2)
        w = rng.choice([-1, 1]) * spd / R
        ph = rng.uniform(0, 2 * np.pi)
        pos = c + R * np.stack([np.cos(w * t + ph), np.sin(w * t + ph)], 1)
    elif motion == "oscillate":
        A = rng.uniform(5.0, 10.0)
        c = rng.uniform(lo + A, hi - A, size=2)
        th = rng.uniform(0, np.pi)
        axis = np.array([np.cos(th), np.sin(th)])
        w = spd / A * rng.uniform(1.0, 1.6)  # peak speed ~= A*w
        ph = rng.uniform(0, 2 * np.pi)
        pos = c + (A * np.sin(w * t + ph))[:, None] * axis
    else:
        raise ValueError(motion)
    return pos.astype(np.float32)


def _render(canvas: np.ndarray, pos: np.ndarray, r: float, colour: np.ndarray, shape: str) -> None:
    """Alpha-composite a soft-edged object onto canvas [T, H, W, 3] in place."""
    T, H, W, _ = canvas.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = xx[None] - pos[:, 0, None, None]
    dy = yy[None] - pos[:, 1, None, None]
    d = np.sqrt(dx**2 + dy**2) if shape == "disc" else np.maximum(np.abs(dx), np.abs(dy))
    alpha = 1.0 / (1.0 + np.exp(np.clip((d - r) / 0.35, -30, 30)))  # sub-pixel smooth edge
    canvas *= 1 - alpha[..., None]
    canvas += alpha[..., None] * colour


def make_clip(seed: int, cfg: WorldConfig = WorldConfig()) -> tuple[np.ndarray, dict]:
    """Generate one clip [3, T, H, W] float32 in [-0.5, 0.5] and its labels."""
    rng = np.random.default_rng(seed)
    T, S = cfg.frames, cfg.size
    motion = int(rng.integers(len(MOTIONS)))
    shape = int(rng.integers(len(SHAPES)))
    colour = int(rng.integers(len(PALETTE)))
    r = float(rng.uniform(*cfg.radius))
    pos = _trajectory(MOTIONS[motion], rng, cfg, r)

    canvas = np.full((T, S, S, 3), 0.08, dtype=np.float32)
    if cfg.distractor:
        dr = 1.6
        dpos = _trajectory("linear", rng, cfg, dr)
        _render(canvas, dpos, dr, np.array([0.55, 0.55, 0.55], np.float32), "square")
    _render(canvas, pos, r, PALETTE[colour], SHAPES[shape])
    canvas += rng.normal(0, cfg.noise, canvas.shape).astype(np.float32)

    vel = np.diff(pos, axis=0)
    mid = T // 2
    vx_mid = float(pos[mid + 1, 0] - pos[mid - 1, 0])
    labels = {
        "motion": motion,
        "speed": float(np.linalg.norm(vel, axis=1).mean()),
        "dir_x": int(vx_mid > 0),
        "shape": shape,
        "colour": colour,
        "_pos": pos,
    }
    clip = np.clip(canvas, 0, 1).transpose(3, 0, 1, 2) - 0.5
    return np.ascontiguousarray(clip), labels


@dataclass(frozen=True)
class SeedRange:
    """A named half-open interval of clip seeds. Splits are defined by these."""

    name: str
    start: int
    stop: int

    def __len__(self) -> int:
        return self.stop - self.start

    def seeds(self) -> range:
        return range(self.start, self.stop)


# Canonical splits. Pretraining streams from a range far away from both probe splits.
PROBE_TRAIN = SeedRange("probe_train", 0, 3_000)
PROBE_TEST = SeedRange("probe_test", 1_000_000, 1_001_000)
PRETRAIN = SeedRange("pretrain", 10_000_000, 2_000_000_000)


class LeakageError(RuntimeError):
    pass


def assert_disjoint(*ranges: SeedRange) -> None:
    """Refuse to proceed if any two splits share a clip seed."""
    for i, a in enumerate(ranges):
        for b in ranges[i + 1 :]:
            if a.start < b.stop and b.start < a.stop:
                raise LeakageError(f"splits {a.name} and {b.name} overlap")


def make_batch(seeds, cfg: WorldConfig = WorldConfig()) -> tuple[torch.Tensor, dict]:
    clips, labs = zip(*(make_clip(int(s), cfg) for s in seeds))
    x = torch.from_numpy(np.stack(clips))
    out = {k: torch.tensor([l[k] for l in labs]) for k in TASKS}
    return x, out


def shuffle_time(x: torch.Tensor, chunk: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Permute a clip batch [B, C, T, H, W] in chunks of `chunk` frames.

    Chunks match the tubelet depth so each token still sees real consecutive frames;
    only the order *between* tokens is destroyed. Each clip gets its own permutation.
    """
    B, C, T, H, W = x.shape
    n = T // chunk
    xs = x.view(B, C, n, chunk, H, W)
    out = torch.empty_like(xs)
    for b in range(B):
        perm = torch.randperm(n, generator=generator)
        out[b] = xs[b, :, perm]
    return out.view(B, C, T, H, W)
