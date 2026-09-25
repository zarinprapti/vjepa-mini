# vjepa-mini

A small **V-JEPA-style self-supervised video model**, and a controlled evaluation suite
built around a procedurally generated physics world where every ground-truth factor is
known. Everything runs on a laptop CPU.

The project is as much about *evaluating* a world model as training one. Along the way
the evaluation caught three of my own mistakes before they became results, and those
corrections are documented below alongside the findings.

![training dynamics](results/fig_training.png)

## TL;DR

| | direction (temporal) | speed R² | motion law | effective rank |
|---|---|---|---|---|
| **V-JEPA + VICReg** (2 seeds, 1500 steps) | **0.962 ± 0.002** | 0.835 ± 0.029 | 0.686 ± 0.003 | ~88 |
| V-JEPA (2 seeds, 3000 steps) | 0.709 ± 0.216 | 0.383 ± 0.015 | 0.561 ± 0.048 | ~6 |
| V-JEPA, LayerNorm targets (1 seed) | 0.505 | 0.368 | 0.291 | ~6 |
| pixel prediction (1 seed) | 0.896 | 0.459 | 0.611 | ~27 |
| random-init encoder (2 seeds) | 0.944 ± 0.005 | 0.922 ± 0.001 | 0.806 ± 0.010 | — |
| raw pixels | 0.953 | 0.918 | 0.843 | — |
| chance | 0.507 | 0.0 | 0.264 | |

*Frozen features, per-time-slot attentive probe, 3,000 labelled training clips, 1,000
held-out test clips. Mean ± sd over pretraining seeds (none shown where n = 1).*

1. **Plain V-JEPA undergoes dimensional collapse, and the training loss can't see it.**
   Effective rank of the representation falls from 75 to about 6 between steps 300 and
   800. Loss keeps improving. Dynamics become seed-dependent (direction accuracy 0.49 on
   one seed, 0.92 on the other).
2. **A VICReg variance/covariance regulariser prevents the collapse.** Rank stays near
   88, and dynamics are strong and stable across seeds, in half the training steps.
   This is the regularised-JEPA recipe argued for in LeCun's *A Path Towards Autonomous
   Machine Intelligence* (2022), tested here against the EMA-only recipe.
3. **At this scale no self-supervised model beats a random encoder** on motion or speed.
   A randomly initialised ViT preserves almost everything in its input. Pretraining
   reorganises and discards information, and on a toy world with 5 generative factors
   that costs more than it gains. I report this rather than tuning until it goes away.

## The world: BounceWorld

![examples](results/fig_world.png)

16-frame, 32×32 RGB clips. One primary object (disc or square, 6 colours) follows one
of four motion laws: **linear** with elastic walls, **gravity** with an inelastic
floor, **circular** orbit, or **oscillation**. There's also a grey distractor square
and sensor noise. Every clip is generated deterministically from one integer seed.

Labels come in three families, so each probe answers a specific question:

| task | family | what it needs |
|---|---|---|
| shape, colour | static | appearance, any single frame |
| motion law, speed | dynamics | the trajectory |
| `dir_x`: sign of x-velocity at the middle frame | temporal order | the *order* of frames, not just the set of positions |

**Leakage is prevented structurally.** Splits are seed ranges (`SeedRange`).
Pretraining streams from seeds ≥ 10⁷, probe-train uses [0, 3000) and probe-test uses
[10⁶, 10⁶ + 1000). `assert_disjoint` runs at the start of training and evaluation and
raises `LeakageError` on any overlap.

## The model

- **Encoder**: video ViT with 4×4×4 tubelets (256 tokens), dim 128, depth 5, fixed 3-D
  sin-cos position embeddings.
- **Target encoder**: EMA of the encoder, with momentum ramped 0.996 → 1.0.
- **Predictor**: narrow transformer (dim 96, depth 3). It receives context tokens plus
  learnable mask tokens carrying target positions, and predicts target features. L1
  loss.
- **Masking**: V-JEPA multi-block *tube* masks. Two families per step: short-range
  (8 blocks × 15% of the frame) and long-range (2 blocks × 70%). Each is extended
  through **all** time steps, so a hidden patch can't be copied from a neighbouring
  frame.
- **Variants**, all with identical encoder, predictor, masks and data:
  - `--target-norm layer`: vanilla V-JEPA targets (LayerNorm'd EMA features).
  - `--target-norm batch` (default): additionally removes the per-position batch mean
    and scales by per-dimension batch std.
  - `--vic 1.0`: adds VICReg variance hinge + covariance penalty on the online
    encoder's per-position content residuals.
  - `--mode pixel`: predict raw pixels instead of latents. Same everything else, so it
    isolates *what* is predicted.

## Evaluation protocol

- **Frozen features.** For V-JEPA variants we evaluate the EMA target encoder, as
  V-JEPA does. For pixel prediction we evaluate the online encoder.
- **Baselines**: random-init encoder (architecture prior only) and raw patches with a
  position code (input ceiling).
- **Probes**: a per-time-slot attentive probe (primary) and a linear probe on
  mean-pooled tokens. All hyper-parameters are fixed in code; nothing is tuned on the
  test split.
- **Controls**: each probe is trained *and* tested on
  - `time-shuffled`: whole tubelets permuted, which destroys order *between* tokens;
  - `frame-shuffled`: individual frames permuted, which destroys *all* temporal order.
    This is the strict null for `dir_x`.

**The harness is itself tested (29 tests).** Probes must recover a planted signal and
return chance on noise. The per-slot probe must recover a signal that lives only in
temporal order, and lose it when slots are shuffled. Patchify must match the Conv3d
token order. Masks must be disjoint and tube-shaped. The target encoder must receive
no gradient. The end-to-end pipeline runs in CI.

## Findings, including the mistakes

### Finding 1 — an early positional shortcut, measured directly
Training logs a **position-only baseline**: the loss of predicting each target with
its per-position batch mean, i.e. the best a predictor can do while ignoring the
clip's content. With vanilla LayerNorm targets this baseline starts at **0.036 L1**.
At initialisation, target features are almost pure position code, so "where is this
patch" nearly solves the task. For roughly the first 500 steps the model is only learning
positions (ratio > 1), and content variance falls. It recovers afterwards (ratio 0.49
at step 3000). So this was a transient phase, not a permanent collapse. My first
reading, "vanilla V-JEPA collapses", was wrong, and continuing the run is what showed
it.

### Finding 2 — dimensional collapse, invisible in the loss (the main result)
The right panel of the figure above: plain V-JEPA's representation goes from 75
effective dimensions to about 6, on both seeds and with both target normalisations.
Nothing in the loss curve signals it. The consequence shows up downstream: dynamics
decode unreliably, with `dir_x` at 0.49 on one seed and 0.92 on the other. With the
VICReg regulariser, rank stays near 88 and both seeds decode direction at 0.96 and
speed at R² ≈ 0.8. That's the practical argument for measuring representation rank
during training rather than trusting the objective.

### Finding 3 — my first probe produced artefacts, and so did my first explanation of them
The first full evaluation reported random-init **and** plain V-JEPA at *exactly* the
majority-class rate on every dynamics task (0.264, 0.507, R² −0.001). Identical-to-
chance numbers are the signature of a probe that outputs a constant, not of absent
information. The linear probe disagreed: random-init decoded direction at 0.75 there.

- A label-learnability check (D1) ruled out the task: an MLP on true positions gets
  motion 0.79 and direction 0.99.
- My first diagnosis was that the probe couldn't *find* a ~3-pixel object among 256
  tokens. Diagnostic D2 refuted it: on raw pixels, even V-JEPA's single-query probe
  reaches 0.92.
- The actual cause was **conditioning**. Random-init and plain V-JEPA tokens are
  dominated by the positional code (content std ≈ 0.005). Standardising features with
  *train-split* statistics fixed it: random-init went from 0.26 to 0.81 on motion law.

The superseded results are kept in `results/superseded_st_probe_v1.json`, so the change
is auditable. Every number in this README comes from the corrected protocol.

### Finding 4 — a control I pre-registered as a null wasn't one
I designed `time-shuffled` to push `dir_x` to chance. It didn't: VICReg stayed at 0.86
and raw pixels at 0.90. Shuffling whole 4-frame tubelets leaves the motion *inside*
each tubelet intact, and an object's direction is usually constant across the clip.
The strict null is `frame-shuffled`, which does send `dir_x` to 0.48–0.51 for
random-init, raw pixels and plain V-JEPA. **Open issue:** VICReg (0.573 ± 0.005) and
pixel prediction (0.558) keep a small residual above chance under frame shuffling. I
haven't explained it; possibly a weak correlation between the unordered set of
positions and direction (e.g. near walls). Motion law and speed also stay partly
decodable under frame shuffling, since the set of positions visited carries shape and
spread information. So only `dir_x` is a pure temporal-order task.

![probe results](results/fig_probes.png)

Full tables: [`results/summary.md`](results/summary.md) · diagnostics:
[`results/diagnostics.json`](results/diagnostics.json)

## Limitations

- **Small n.** 2 pretraining seeds for V-JEPA, VICReg and random-init; 1 for the
  LayerNorm-target and pixel runs. The V-JEPA seed spread (±0.22 on `dir_x`) is itself
  a finding, but it means those point estimates are fragile.
- **Unequal steps.** VICReg runs used 1,500 steps against 3,000 for the others. That
  biases the comparison *against* the method that wins.
- **Scale.** About 100k clips seen per run, ~1 h per run on 2 CPU threads. The
  random-init result is a statement about this scale and this world, not about V-JEPA
  in general. SSL's usual advantages (label efficiency, semantic abstraction on
  natural video) were not tested.
- **Pixel baseline.** It predicts raw pixels without MAE's per-patch normalisation.
  On this data that normalisation turns background patches into amplified noise, but
  it's still a departure from MAE.
- **Synthetic data only.** `vjepa_mini/video_folder.py` (tested) and
  `scripts/extract_clips.py` (not run here) are the path to UCF101 or SSv2.

## What I'd do next

1. **Label efficiency**: probe with 30 / 100 / 300 labelled clips, where SSL should
   beat random features if it helps at all.
2. **Planning-relevant evaluation**: use the predictor as a latent dynamics model and
   measure prediction error against horizon, which links to model-based planning.
3. **Rank-collapse onset**: sweep EMA momentum and mask ratio, and test whether the
   step at which rank collapses predicts downstream failure.
4. Explain or eliminate the frame-shuffle residual.
5. Repeat on UCF101 with a GPU.

## Reproduce

```bash
pip install -e ".[dev]"          # torch, numpy, matplotlib, pytest
python -m pytest -q              # 29 tests, ~1 min on CPU
scripts/run_final.sh             # pretraining runs (hours on CPU; minutes on a GPU)
scripts/run_eval.sh              # probes + controls + report + diagnostics
python scripts/show_world.py     # example-clip figure
```

The seed-0 V-JEPA runs are named `runs/pilot_batch` (batch-standardised targets) and
`runs/pilot_layer` (LayerNorm targets), because they began as pilots and were kept as
full runs. Their logs are in `logs/`.

```
vjepa_mini/
  data.py         BounceWorld generator, labels, seed-range splits, leakage guard, shuffles
  masks.py        multi-block tube masking
  model.py        video ViT, predictor, JEPA (latent | pixel), EMA, VICReg terms
  train.py        pretraining loop with position-only baseline and collapse diagnostics
  probe.py        per-slot attentive / attentive / linear probes
  evaluate.py     encoders × conditions × tasks
  diagnostics.py  effective rank, content statistics
  video_folder.py real-video adapter
scripts/          run_final.sh, run_eval.sh, report.py, diagnose.py, show_world.py, extract_clips.py
tests/            29 tests
```

## References

- Bardes et al., 2024. *Revisiting Feature Prediction for Learning Visual
  Representations from Video* (V-JEPA).
- Assran et al., 2023. *Self-Supervised Learning from Images with a Joint-Embedding
  Predictive Architecture* (I-JEPA).
- Bardes, Ponce & LeCun, 2022. *VICReg: Variance-Invariance-Covariance Regularization
  for Self-Supervised Learning*.
- LeCun, 2022. *A Path Towards Autonomous Machine Intelligence*.
- Roy & Vetterli, 2007. *The effective rank: a measure of effective dimensionality*.
- He et al., 2022. *Masked Autoencoders Are Scalable Vision Learners* (linear-probe
  protocol).
