# Results

### st-attentive probe — mean ± sd over (pretraining seeds × probe seeds)

| encoder | condition | shape (static) | colour (static) | motion law (dynamics) | speed, R² (dynamics) | direction at mid-clip (temporal order) |
|---|---|---|---|---|---|---|
| V-JEPA | ordered | 0.637 ± 0.012 | 1.000 ± 0.000 | 0.561 ± 0.048 | 0.383 ± 0.015 | 0.709 ± 0.216 |
| V-JEPA (LN targets) | ordered | 0.634 | 1.000 | 0.291 | 0.368 | 0.505 |
| V-JEPA + VICReg | ordered | 0.653 ± 0.000 | 1.000 ± 0.000 | 0.686 ± 0.003 | 0.835 ± 0.029 | 0.962 ± 0.002 |
| pixel-pred | ordered | 0.700 | 1.000 | 0.611 | 0.459 | 0.896 |
| random-init | ordered | 0.757 ± 0.047 | 1.000 ± 0.000 | 0.806 ± 0.010 | 0.922 ± 0.001 | 0.944 ± 0.005 |
| raw-patches | ordered | 0.767 | 1.000 | 0.843 | 0.918 | 0.953 |
| *chance* | ordered | 0.507 | 0.179 | 0.264 | -0.001 | 0.507 |
| V-JEPA | time-shuffled | — | — | 0.389 ± 0.075 | 0.252 ± 0.064 | 0.506 ± 0.013 |
| V-JEPA (LN targets) | time-shuffled | — | — | 0.290 | 0.158 | 0.502 |
| V-JEPA + VICReg | time-shuffled | — | — | 0.600 ± 0.016 | 0.816 ± 0.033 | 0.855 ± 0.011 |
| pixel-pred | time-shuffled | — | — | 0.503 | 0.467 | 0.650 |
| random-init | time-shuffled | — | — | 0.730 ± 0.001 | 0.905 ± 0.003 | 0.884 ± 0.005 |
| raw-patches | time-shuffled | — | — | 0.745 | 0.901 | 0.901 |
| *chance* | time-shuffled | 0.507 | 0.179 | 0.264 | -0.001 | 0.507 |
| V-JEPA | frame-shuffled | — | — | 0.412 ± 0.029 | 0.320 ± 0.044 | 0.503 ± 0.002 |
| V-JEPA (LN targets) | frame-shuffled | — | — | 0.382 | 0.234 | 0.500 |
| V-JEPA + VICReg | frame-shuffled | — | — | 0.576 ± 0.001 | 0.592 ± 0.020 | 0.573 ± 0.005 |
| pixel-pred | frame-shuffled | — | — | 0.495 | 0.372 | 0.558 |
| random-init | frame-shuffled | — | — | 0.442 ± 0.000 | 0.411 ± 0.015 | 0.483 ± 0.010 |
| raw-patches | frame-shuffled | — | — | 0.408 | 0.503 | 0.502 |
| *chance* | frame-shuffled | nan | nan | 0.264 | -0.001 | 0.507 |

*n per cell ≤ 2. Accuracy except speed (R²).*

### linear probe — mean ± sd over (pretraining seeds × probe seeds)

| encoder | condition | shape (static) | colour (static) | motion law (dynamics) | speed, R² (dynamics) | direction at mid-clip (temporal order) |
|---|---|---|---|---|---|---|
| V-JEPA | ordered | 0.608 ± 0.012 | 1.000 ± 0.000 | 0.335 ± 0.000 | 0.062 ± 0.018 | 0.521 ± 0.001 |
| V-JEPA (LN targets) | ordered | 0.615 | 1.000 | 0.315 | 0.064 | 0.532 |
| V-JEPA + VICReg | ordered | 0.649 ± 0.007 | 1.000 ± 0.000 | 0.584 ± 0.004 | 0.649 ± 0.057 | 0.866 ± 0.028 |
| pixel-pred | ordered | 0.672 | 1.000 | 0.481 | 0.182 | 0.632 |
| random-init | ordered | 0.663 ± 0.013 | 1.000 ± 0.000 | 0.496 ± 0.000 | 0.384 ± 0.002 | 0.753 ± 0.016 |
| raw-patches | ordered | 0.640 | 1.000 | 0.282 | -0.032 | 0.494 |
| *chance* | ordered | 0.507 | 0.179 | 0.264 | -0.001 | 0.507 |
| V-JEPA | time-shuffled | 0.611 ± 0.010 | 1.000 ± 0.000 | 0.334 ± 0.001 | 0.067 ± 0.015 | 0.524 ± 0.011 |
| V-JEPA (LN targets) | time-shuffled | 0.614 | 1.000 | 0.325 | 0.079 | 0.529 |
| V-JEPA + VICReg | time-shuffled | 0.652 ± 0.003 | 1.000 ± 0.000 | 0.547 ± 0.000 | 0.637 ± 0.051 | 0.755 ± 0.019 |
| pixel-pred | time-shuffled | 0.679 | 1.000 | 0.442 | 0.190 | 0.597 |
| random-init | time-shuffled | 0.664 ± 0.015 | 1.000 ± 0.000 | 0.484 ± 0.005 | 0.390 ± 0.005 | 0.730 ± 0.012 |
| raw-patches | time-shuffled | 0.640 | 1.000 | 0.282 | -0.032 | 0.494 |
| *chance* | time-shuffled | 0.507 | 0.179 | 0.264 | -0.001 | 0.507 |
| V-JEPA | frame-shuffled | — | — | — | — | — |
| V-JEPA (LN targets) | frame-shuffled | — | — | — | — | — |
| V-JEPA + VICReg | frame-shuffled | — | — | — | — | — |
| pixel-pred | frame-shuffled | — | — | — | — | — |
| random-init | frame-shuffled | — | — | — | — | — |
| raw-patches | frame-shuffled | — | — | — | — | — |
| *chance* | frame-shuffled | nan | nan | 0.264 | -0.001 | 0.507 |

*n per cell ≤ 2. Accuracy except speed (R²).*

### Temporal-order dependence (st-attentive, dir_x): ordered − time-shuffled accuracy

- **V-JEPA**: 0.709 − 0.506 = **+0.202**
- **V-JEPA (LN targets)**: 0.505 − 0.502 = **+0.003**
- **V-JEPA + VICReg**: 0.962 − 0.855 = **+0.107**
- **pixel-pred**: 0.896 − 0.650 = **+0.246**
- **random-init**: 0.944 − 0.884 = **+0.060**
- **raw-patches**: 0.953 − 0.901 = **+0.052**
