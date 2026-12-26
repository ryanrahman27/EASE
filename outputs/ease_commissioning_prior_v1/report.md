# E221 · Transferring a prior over joint-to-gripper motion

Can other arms tell us how a new arm moves along weakly observed directions? The full prior fits the mean and joint covariance of 18 local motion coefficients on 24 library arms. The diagonal ablation retains marginal variances. The prototype method selects one library arm using calibration residuals. None receives the target arm family. The full and diagonal methods use an analytical regularized update after each calibration prefix. All three use the same library. Hyperparameters were locked before E220 confirmation began.

| Comparison | Candidate RMSE (mm) | Comparator RMSE (mm) | Comparator minus candidate (mm), 95% interval | Arms improved |
|---|---:|---:|---:|---:|
| Full prior (8 commands) vs E120 | 1.005 | 2.630 | +1.625 [+1.524, +1.731] | 48/48 |
| Full prior (8 commands) vs native | 1.005 | 2.481 | +1.476 [+1.370, +1.589] | 48/48 |
| Full prior (8 commands) vs prototype | 1.005 | 0.394 | -0.612 [-0.696, -0.528] | 1/48 |
| Full prior (8 commands) vs diagonal | 1.005 | 1.780 | +0.775 [+0.704, +0.854] | 48/48 |
| Full prior (8 commands) vs native32 | 1.005 | 0.281 | -0.725 [-0.824, -0.624] | 2/48 |
| Full prior (8 commands) vs best32 | 1.005 | 0.168 | -0.837 [-0.923, -0.751] | 0/48 |

The mechanism criterion requires both a meaningful advantage over the prototype and over the diagonal ablation. Descriptive comparisons against 32 commands have a different interaction budget. All 48 bodies, query motions, statistics and scope match E220.

[Design and selected parameters](lock.json) · [Per-arm results](results.json) · [E220 commissioning report](../ease_commissioning_frontier_v1/report.md)
