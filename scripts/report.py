"""Turn results/results.json + run logs into results/summary.md and figures.

    python scripts/report.py [--results results] [--runs runs]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENCODERS = ["V-JEPA", "V-JEPA (LN targets)", "V-JEPA + VICReg", "pixel-pred", "random-init", "raw-patches"]
# Validated categorical palette, fixed order (colour follows the entity).
COLOURS = dict(zip(ENCODERS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
TASK_ORDER = ["shape", "colour", "motion", "speed", "dir_x"]
TASK_TITLE = {
    "shape": "shape (static)",
    "colour": "colour (static)",
    "motion": "motion law (dynamics)",
    "speed": "speed, R² (dynamics)",
    "dir_x": "direction at mid-clip (temporal order)",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CONDS = ["ordered", "time-shuffled", "frame-shuffled"]
COND_STYLE = {  # (alpha, hatch, legend label)
    "ordered": (1.0, None, "frames in order"),
    "time-shuffled": (0.55, "////", "tubelets shuffled (between-token order destroyed)"),
    "frame-shuffled": (0.25, "....", "frames shuffled (all temporal order destroyed)"),
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def summarise(rows):
    g = defaultdict(list)
    chance = {}
    for r in rows:
        k = (r["encoder"], r["condition"], r["task"], r["probe"])
        g[k].append(r["value"])
        chance[(r["condition"], r["task"])] = r["chance"]
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in g.items()}, chance


def table(summ, chance, probe, encoders):
    lines = [
        f"### {probe} probe — mean ± sd over (pretraining seeds × probe seeds)\n",
        "| encoder | condition | " + " | ".join(TASK_TITLE[t] for t in TASK_ORDER) + " |",
        "|---|---|" + "---|" * len(TASK_ORDER),
    ]
    for cond in [c for c in CONDS if any(k[1] == c for k in summ)]:
        for e in encoders:
            cells = []
            for t in TASK_ORDER:
                m, s, n = summ.get((e, cond, t, probe), (np.nan, np.nan, 0))
                cells.append((f"{m:.3f} ± {s:.3f}" if n > 1 else f"{m:.3f}") if n else "—")
            lines.append(f"| {e} | {cond} | " + " | ".join(cells) + " |")
        lines.append(
            f"| *chance* | {cond} | " + " | ".join(f"{chance.get((cond, t), np.nan):.3f}" for t in TASK_ORDER) + " |"
        )
    n_max = max(n for (_, _, _, p), (_, _, n) in summ.items() if p == probe)
    lines.append(f"\n*n per cell ≤ {n_max}. Accuracy except speed (R²).*\n")
    return "\n".join(lines)


def fig_probes(summ, chance, encoders, path):
    fig, axes = plt.subplots(1, len(TASK_ORDER), figsize=(15, 3.6), sharey=False)
    conds = [c for c in CONDS if any(k[1] == c for k in summ)]
    w = 0.8 / len(conds)
    x = np.arange(len(encoders))
    for ax, t in zip(axes, TASK_ORDER):
        for j, cond in enumerate(conds):
            ms = [summ.get((e, cond, t, "st-attentive"), (np.nan, 0, 0))[0] for e in encoders]
            ss = [summ.get((e, cond, t, "st-attentive"), (0, 0, 0))[1] for e in encoders]
            ax.bar(
                x + (j - (len(conds) - 1) / 2) * w,
                ms,
                w - 0.03,
                yerr=ss,
                color=[COLOURS[e] for e in encoders],
                alpha=COND_STYLE[cond][0],
                hatch=COND_STYLE[cond][1],
                edgecolor="white",
                linewidth=0,
                error_kw=dict(ecolor=INK2, lw=1, capsize=2),
            )
        c = chance.get(("ordered", t), 0)
        ax.axhline(c, color=INK2, ls="--", lw=1)
        ax.text(len(encoders) - 0.5, c, "chance", ha="right", va="bottom", fontsize=7, color=INK2)
        ax.set_title(TASK_TITLE[t], fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(encoders, rotation=40, ha="right", fontsize=7)
        lows = [summ.get((e, cd, t, "st-attentive"), (0, 0, 0))[0] for e in encoders for cd in conds]
        ax.set_ylim(min(0, c - 0.05, np.nanmin(lows) - 0.05), 1.0)
        style(ax)
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(facecolor=INK2, alpha=COND_STYLE[c][0], hatch=COND_STYLE[c][1], edgecolor="white") for c in conds],
        labels=[COND_STYLE[c][2] for c in conds],
        loc="upper right",
        ncol=len(conds),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Frozen-feature probes (per-time-slot attentive) on held-out BounceWorld clips", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_training(runs_dir: Path, path):
    runs = {
        "V-JEPA seed 0": ("pilot_batch", "V-JEPA"),
        "V-JEPA seed 1": ("latent_s1", "V-JEPA"),
        "V-JEPA (LN targets)": ("pilot_layer", "V-JEPA (LN targets)"),
        "V-JEPA + VICReg seed 0": ("vic_s0", "V-JEPA + VICReg"),
        "V-JEPA + VICReg seed 1": ("vic_s1", "V-JEPA + VICReg"),
        "pixel-pred seed 0": ("pixel_s0", "pixel-pred"),
        "pixel-pred seed 1": ("pixel_s1", "pixel-pred"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for label, (d, fam) in runs.items():
        f = runs_dir / d / "log.json"
        if not f.exists():
            continue
        log = json.loads(f.read_text())
        st = [r["step"] for r in log]
        ls = "-" if "seed 1" not in label else ":"
        axes[0].plot(st, [r["loss_ratio"] for r in log], ls, color=COLOURS[fam], lw=2, label=label)
        axes[1].plot(st, [r["content_eff_rank"] for r in log], ls, color=COLOURS[fam], lw=2, label=label)
    axes[0].axhline(1.0, color=INK2, ls="--", lw=1)
    axes[0].text(0, 1.0, " position-only baseline", va="bottom", fontsize=7, color=INK2)
    axes[0].set_yscale("log")
    axes[0].set_title("training loss ÷ position-only loss  (< 1 ⇒ content is predicted)", fontsize=9, color=INK)
    axes[1].set_title("effective rank of token content (of 128 dims; low ⇒ dimensional collapse)", fontsize=9, color=INK)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("step", fontsize=8, color=INK2)
        style(ax)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    out = Path(a.results)
    # every result file except diagnostics and superseded runs (kept for the record)
    rows = []
    for f in sorted(out.glob("*.json")):
        if f.name.startswith(("diagnostics", "superseded")):
            continue
        rows += json.loads(f.read_text())
    summ, chance = summarise(rows)
    encoders = [e for e in ENCODERS if any(k[0] == e for k in summ)]
    md = ["# Results\n", table(summ, chance, "st-attentive", encoders), table(summ, chance, "linear", encoders)]
    # Headline derived quantity: how much of dir_x performance depends on temporal order
    md.append("### Temporal-order dependence (st-attentive, dir_x): ordered − time-shuffled accuracy\n")
    for e in encoders:
        o = summ.get((e, "ordered", "dir_x", "st-attentive"))
        s = summ.get((e, "time-shuffled", "dir_x", "st-attentive"))
        if o and s:
            md.append(f"- **{e}**: {o[0]:.3f} − {s[0]:.3f} = **{o[0] - s[0]:+.3f}**")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    fig_probes(summ, chance, encoders, out / "fig_probes.png")
    fig_training(Path(a.runs), out / "fig_training.png")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
