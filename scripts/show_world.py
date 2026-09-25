"""Render example BounceWorld clips (one per motion law) to results/fig_world.png."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vjepa_mini.data import MOTIONS, make_clip

picked = {}
s = 0
while len(picked) < len(MOTIONS):
    x, lab = make_clip(2_000_000 + s)  # outside every train/test split
    picked.setdefault(lab["motion"], (x, lab))
    s += 1
frames = range(0, 16, 2)
fig, axes = plt.subplots(len(MOTIONS), len(frames), figsize=(len(frames) * 1.1, len(MOTIONS) * 1.2))
for r, m in enumerate(range(len(MOTIONS))):
    x, lab = picked[m]
    for c, t in enumerate(frames):
        ax = axes[r, c]
        ax.imshow((x[:, t].transpose(1, 2, 0) + 0.5).clip(0, 1), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(MOTIONS[m], fontsize=8)
        if r == 0:
            ax.set_title(f"t={t}", fontsize=7)
fig.suptitle("BounceWorld: one clip per motion law (grey square = distractor)", fontsize=9)
fig.tight_layout()
fig.savefig("results/fig_world.png", dpi=150)
