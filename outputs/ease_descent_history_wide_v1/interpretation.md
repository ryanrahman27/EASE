# Early descent history and switch timing

The tested rule did not reliably identify useful switches before the cube moved. It saw the first three or six completed joint and tool transitions of descent. At each decision we compared a complete analytical continuation with staying online under the same bounded recovery. All 192 switch branches across the two fitting batches began before measurable horizontal cube movement.

| Fitting placements | Policy | Successful tasks | Successful tasks with peak pre-close drift ≤1 mm | Collision episodes |
|---|---|---:|---:|---:|
| Original 48 | Stay online | 48 | 48 | 0 |
| Original 48 | Cross-body history rule | 48 | 48 | 0 |
| Wider 48 | Stay online | 44 | 43 | 0 |
| Wider 48 | Transfer original rule coefficients | 44 | 43 | 0 |
| Wider 48 | Refit same rule on opposite wide-placement body | 43 | 41 | 0 |

The original fitting batch supplied zero baseline pushes and zero beneficial switch labels. Its four selected switches tied the original scores. The wider batch used new placements on the same two bodies. Applying the original coefficients gave four switches and matched the baseline totals again. Refitting on one wide-placement body and predicting on the other selected 21 switches before motion. Two rescued task failures (1 and 39), three lost task successes (19, 21 and 29), one kept task success but introduced 15.77 mm drift (10), and 15 tied the paired score. The rule missed useful switches on placements 24 and 26. Choosing branches with knowledge of all their final outcomes would yield 48 successes and 46 successful placements with ≤1 mm drift.

Only wider placement 21 had a baseline push exceeding 1 mm. Online E120 moved the cube 5.35 mm and completed the placement. Switching after three or six descent commands kept the cube at its original XY position to numerical precision, but the robot failed to grasp it in both branches. The separately fitted risk model assigned tied scores to all placements on this body because its training body supplied no positive push examples. The 0.50 risk AUROC reflects that tie. This data cannot establish useful pre-motion push prediction across bodies. The four baseline task failures on the wider batch had essentially no pre-close drift and pose a different prediction problem.

The baseline for subsequent comparisons remains online E120 with bounded recovery. These are two fitting bodies and retrospective paired-branch evaluations of a deterministic rule. The complete trajectories, per-checkpoint features, excluded-body predictions, fitted coefficients, and selected and unselected replay videos are retained.
