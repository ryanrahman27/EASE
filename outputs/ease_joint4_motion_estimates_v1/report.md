# E209 · Which motion estimate redirects joint 4 on case 100?

E120's estimate of **world-X gripper travel per joint rotation** had the largest absolute effect of the six motion channels on the difference in joint-4 commands, at every command from 9 through 59. This covers all 51 matched commands from the first target separation until the successful arm entered its recovery route. World X is one horizontal direction in the simulator. The missed arm's loss of downward progress can therefore originate in how the clearance solver trades horizontal motion against other motion.

## First divergence and command 17

| Descent command | Issued J4 on miss | Issued J4 on success | Total difference due to motion estimate | World-X contribution | World-Z contribution |
|---|---:|---:|---:|---:|---:|
| 9 | −32.52 | −37.37 | +21.08 | +13.5 | +2.7 |
| 17 | −8.79 | −25.87 | +26.44 | +19.94 | +2.23 |
| 18 | −8.60 | −24.83 | +25.64 | +18.9 | +2.7 |

All columns use mrad of joint-4 target increment. Contributions use miss minus success. The total motion-estimate effect can exceed the observed command gap because differences in requested action and constraints can offset it. At command 17 the observed gap was +17.08 mrad. The other contributions recorded in E208 were −9.27 from the requested action and −0.09 from the feasible set.

**Which entries matter?** The world-X row contains six sensitivities, one for each joint. These values are meters of predicted X displacement per radian of measured joint travel. The following single-entry exchanges hold every other number and the recipient's solver inputs fixed at command 17.

| Sensitivity of X to | Miss estimate | Success estimate | Change in J4 on miss when given success value (mrad) | Change in J4 on success when given miss value (mrad) |
|---|---:|---:|---:|---:|
| J1 | −0.0118 | −0.0432 | −6.42 | +14.92 |
| J4 | +0.1134 | +0.0895 | −7.25 | +14.58 |
| J5 | −0.0637 | −0.0224 | −10.06 | +10.48 |
| J6 | +0.0873 | +0.0269 | +4.07 | −10.94 |

For example, exchanging only the J5-to-X sensitivity moved the missed arm's J4 command from −8.79 to −18.85 mrad. J6 acted in the opposite direction. Individual entry exchanges interact and cannot be summed. In the separate additive decomposition by whole joint columns, J1, J4 and J5 contributed +8.69, +10.60 and +10.60 mrad at command 17.

![Joint-4 commands and signed motion-channel contributions throughout shared descent](descent_metric.png)

## Which history created the estimate?

Both placements shared calibration. We reran the frozen three-model reference ensemble with complete measured history blocks exchanged. Each estimate was then passed into the same offline projection comparison. Averaging over replacement orders distributes interactions across the blocks.

| Command | History at descent entry | Descent commands 1–8 | Descent commands 9 through previous | Sum (mrad) |
|---|---:|---:|---:|---:|
| 9 | +4.89 | +16.19 | 0.00 | +21.08 |
| 17 | +4.86 | +10.62 | +10.95 | +26.44 |
| 18 | +4.21 | +9.84 | +11.59 | +25.64 |

The early descent observations supplied most of the metric effect when the issued targets first separated. By command 17 both descent blocks contributed comparable amounts. Entry history includes the different approaches from identical calibration. This decomposition concerns the complete motion estimate; the world-X decomposition above addresses how the resulting estimate acts inside the solver.

## Accuracy and task interpretation

At command 17 the missed arm actually moved **+1.167 mm** in world X. E120 predicted **+0.951 mm** from measured joint travel. On the successful placement, actual travel was **−1.057 mm** and E120 predicted **−0.716 mm**. The successful arm had the larger absolute X prediction error on this transition. In the missed state, replacing the world-X row with the exact local kinematic derivative improved the prediction to **+1.174 mm** but shifted J4 to **−4.38 mrad**, farther from the successful arm's issued −25.87 mrad. Replacing one learned value with the donor's value and correcting local kinematic error are distinct interventions with different effects on the solver.

All complete episodes in E209 used the original E120 estimator and frozen recovery. The miss still missed and the neighboring placement still succeeded. The exchanges were evaluated offline. Their command effects identify a mechanism on this fitting pair; they do not measure a grasp rescue.

## Coverage and verification

We recorded all 100 descent commands on the miss and all 272 on the success, and compared every common command from 9 through 100. From command 60 the successful arm followed its original recovery route. World X had the largest absolute effect on 37 of the 41 remaining matched commands. Commands 101–272 have no missed-arm counterpart and are included in the raw estimates.

- Each complete replay reproduced every archived simulator state, the recorded task trace, calibration and initial estimate. The two videos show those states.
- Each six-by-six estimate predicts world XYZ and the change in the gripper's unit tool axis, scaled by 0.15. Rebuilding the metric as the transpose of that estimate times itself, plus the original damping, reproduced the logged metric. The source of this metric is the reference ensemble; the separate bounded correction participates in the requested action.
- For each matched command we exchanged every subset of rows, then separately every subset of columns, rebuilding the metric before solving. We averaged over replacement orders and over the four combinations of requested action and feasible set using E208's weights. The row effects and column effects each recovered the same metric total. All 47,504 solver evaluations in the row, column, native and single-entry analysis completed with zero fallbacks. Each of the nine overlapping metric totals reproduced E208.
- We verified the history-update recurrence against the recorded joint and tool motion for 36 transitions. The native history combinations reproduced the actual ensemble estimates at the three anchors. Kinematic and prediction-error comparisons use each recipient's measured joint travel.

[Close-up replay](videos/descent_estimates.mp4) · [Complete success and failure video](videos/complete_pair.mp4) · [Video gallery](videos/index.html)

[Per-command contributions](metric_contributions.csv) · [Single-entry swaps](single_entry_swaps.csv) · [History-block swaps](history_block_swaps.csv) · [Geometric reference](geometric_x_reference.csv) · [All estimates and measured motion](estimates_and_motion.csv) · [Verification summary](checks.json)
