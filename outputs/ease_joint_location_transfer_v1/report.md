# E227 · Uninterrupted tracking across joint locations

Across joints 1, 2, 4, 5 and 6, E120 stayed in band on 391/600 arm–pose–joint trials and online ridge on 336/600. The difference was +9.17 percentage points (paired 95% family-bootstrap interval +4.00 to +14.67). The prospective average-advantage criterion passed. The point estimate reached the separate five-point engineering benchmark.

## Design and endpoint

Twenty new simulated six-joint layouts each contributed three fresh parameter draws and two starting poses per draw. The earlier E226 cohort used ZY as its first two axes. Only four unseen sequences remained in that pool. E227 used those four and sampled 16 unseen ZX-prefix sequences. All 60 arms and 120 poses were retained. The intervention rotated one selected local hinge axis +60° without moving the gripper at the switch. Joint 1 is closest to the base and joint 6 to the gripper. Every arm–pose case experienced every site separately, plus an unchanged replay. The joint-3 tilt serves as a reference for the E226 result.

E120 and ridge used the same frozen estimators, online update rules, tracking servo and eight calibration commands as E226. The calibration paths matched sample by sample at 2 ms resolution. Mean travel was 11.36 mm (range 1.74–28.91). Within a controller, all six interventions and its unchanged comparison started from an identical pre-change state and history. Target paths and noise draws matched across estimators. The controllers received no event signal.

An episode passed only if its five-command moving RMS tool-to-target error stayed at most 3 mm above the same estimator’s unchanged trajectory at every command for 2.4 seconds. A single breach failed the endpoint. Gravity compensation was active and arm contacts were disabled. These measures concern simulated free-space translation tracking.

## Results by joint

| Changed joint | E120 passes | Ridge passes | Gain (points) | Paired 95% interval | Adjusted 99% interval¹ |
|---|---:|---:|---:|---:|---:|
| 1 | 50/120 | 34/120 | +13.3 | [+4.2, +23.3] | [+0.8, +25.8] |
| 2 | 56/120 | 40/120 | +13.3 | [+5.0, +22.5] | [+1.7, +25.0] |
| 3 (reference) | 72/120 | 52/120 | +16.7 | [+7.5, +27.5] | — |
| 4 | 86/120 | 85/120 | +0.8 | [-9.2, +10.8] | [-12.5, +14.2] |
| 5 | 98/120 | 84/120 | +11.7 | [+0.8, +21.7] | [-2.5, +24.2] |
| 6 | 101/120 | 93/120 | +6.7 | [-1.7, +15.0] | [-4.2, +17.5] |

¹ The five 99% percentile intervals use a Bonferroni adjustment across the previously untested locations. The primary comparison is the equally weighted mean across those five locations. The 20,000 bootstrap draws each resampled whole families, preserving cross-location pairing. Each family had six arm–pose cases. The 600 trials in the primary denominator therefore represent repeated interventions on 120 cases, with 20 independent family sampling units.

![Paired pass rates and differences by hinge location](by_joint.png)

Both estimators passed 285 new-site trials and both failed 158. E120 alone passed 106 and ridge alone passed 51. The respective pooled advantages in the 16 ZX and four ZY families were +9.8 and +6.7 points (descriptive).

E120 recorded more passes in 15 of 20 families, tied in 2 and recorded fewer in 3. Joints 1 and 2 each gained 16 passes in 120 cases and retained positive lower bounds after adjustment for the five joint comparisons. At joint 4, E120 gained one pass. The intervals for joints 4, 5 and 6 admit both a gain and a loss after adjustment.

## Absolute tracking accuracy

Across the five primary locations, mean post-change RMSE was 7.50 mm for E120 and 9.13 mm for ridge. With a shared unchanged reference the relative-band counts were 401/600 and 321/600. Only 0 E120 trials and 3 ridge trials stayed within an absolute 3 mm of the moving target throughout.

| Changed joint | E120 mean RMSE (mm) | Ridge mean RMSE (mm) | Absolute 3 mm successes (E120 / ridge) | Shared-reference successes (E120 / ridge) |
|---|---:|---:|---:|---:|
| Unchanged | 6.28 | 6.72 | 0 / 0 | 117 / 111 |
| 1 | 8.78 | 12.02 | 0 / 0 | 46 / 36 |
| 2 | 8.56 | 11.38 | 0 / 1 | 58 / 40 |
| 3 | 7.31 | 8.89 | 0 / 0 | 71 / 54 |
| 4 | 7.18 | 7.62 | 0 / 1 | 88 / 81 |
| 5 | 6.59 | 7.70 | 0 / 1 | 102 / 77 |
| 6 | 6.40 | 6.91 | 0 / 0 | 107 / 87 |

For the shared-reference check, both methods used the mean of their two unchanged error curves plus 3 mm. For the absolute check, each moving RMS error had to remain below or equal to 3 mm without subtracting a baseline. Each cell covers 120 cases.

Independent XML recompilation checks covered all six joints in each of 20 families. The largest tool difference after a commanded test motion was 3.5e-09 m. A fresh case also replayed through the previous E226 runner for the unchanged and joint-3 branches. 14 verified video clips cover observed pass/fail outcomes; the highlighted arrow marks the hinge that actually changed.

[Locked protocol](protocol.json) · [Results](results.json) · [Per-case error traces](per_episode.json) · [Calibration audit](calibration_substeps.json) · [Hinge checks](hinge_checks.json) · [Success and failure videos](videos/index.html) · [Reproduction](reproduction.md)
