# E198 · Prospective calibration-based switching

The frozen calibration rule completed 72/104 tasks versus 72/104 for E120. It rescued 0 E120 failures and lost 0 E120 successes. Arm-level paired improvements and regressions occurred on 0 and 0 arms respectively.

Prospective placements on 13 existing six-joint fitting bodies outside the E187/E195 follow-up. Every evaluation body excluded from its own saved E197 fit.

## Paired full-task completion

| Block | Placements | Eligible | E120 | Always switch at 3 | Always switch at 6 | Frozen rule | Rescues | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 52 | 50 | 38 | 33 | 36 | 38 | 0 | 0 |
| Second | 52 | 51 | 34 | 33 | 34 | 34 | 0 | 0 |
| Total | 104 | 101 | 72 | 66 | 70 | 72 | 0 | 0 |

The rule proposed 7 switches and executed 7. The predeclared eligibility screen retained 101/104 starts. Ineligible branches keep E120 for scoring. The common six-command availability screen changed 0 early decisions relative to checking only the information available at command three. Among E120 failures, 0 placements could be rescued by at least one eligible switch in hindsight. Both fixed-switch comparators use the same eligibility screen.

## Per-arm outcomes

| Arm | Axis family | Eligible / starts | E120 | At 3 | At 6 | Rule | Rescues | Losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1850100 | six_amb_train_0 | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |
| 1850101 | six_amb_train_0 | 7/8 | 7 | 7 | 7 | 7 | 0 | 0 |
| 1850104 | six_amb_train_1 | 8/8 | 6 | 6 | 6 | 6 | 0 | 0 |
| 1850105 | six_amb_train_1 | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |
| 1850106 | six_amb_train_1 | 8/8 | 8 | 7 | 8 | 8 | 0 | 0 |
| 1850107 | six_amb_train_1 | 8/8 | 7 | 6 | 7 | 7 | 0 | 0 |
| 1850108 | axis_dev87_6_ZYXYXY | 8/8 | 6 | 6 | 6 | 6 | 0 | 0 |
| 1850109 | axis_dev87_6_ZYXYXY | 7/8 | 6 | 5 | 5 | 6 | 0 | 0 |
| 1850111 | axis_dev87_6_ZYXYXY | 7/8 | 7 | 6 | 7 | 7 | 0 | 0 |
| 1850112 | axis_dev87_6_ZYXYZY | 8/8 | 4 | 4 | 4 | 4 | 0 | 0 |
| 1850113 | axis_dev87_6_ZYXYZY | 8/8 | 3 | 3 | 3 | 3 | 0 | 0 |
| 1850114 | axis_dev87_6_ZYXYZY | 8/8 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1850115 | axis_dev87_6_ZYXYZY | 8/8 | 2 | 0 | 1 | 2 | 0 | 0 |

## Interpretation

The paired differences in the two fixed blocks were +0 and +0 completions. With equal numbers of starts per arm the overall difference was +0.00 percentage points. The descriptive 95% percentile interval resampling whole arms was [+0.00, +0.00] points. This interval describes variation across the sampled arms and does not account for all uncertainty within each arm. A zero-width interval can occur if all sampled arms have the same observed difference.

The frozen rule predicts the paired benefit of each analytical switch from 31 measured calibration displacements. Its coefficients, scaling and 0.05 margin were fixed before simulation. Task progress, object pose and final outcomes do not enter its scores. E120, its weights, recovery and interaction budget are identical across matched branches. Every eligible switched branch was checked for identical calibration, simulated states and task traces through the intervention. No outcome-based replacement or early stopping was used.

E198 uses original arm-excluded fits on additional fitting bodies. E199 evaluates new parameter variants in the same four axis families using each design parent's saved arm-excluded model. Neither panel tests new axis families or physical robots.

Native Windows Python ran MuJoCo 3.8.0 with the CUDA E120 ensemble. The 22 replay videos use the recorded simulator states, validate displayed tool and object positions against the traces, and include each observed selected-policy success/failure category per arm.

[Per-arm CSV](per_arm.csv) · [Summary](summary.json) · [Paired outcomes](paired.json) · [Locked placements](cases.json) · [Protocol](protocol.json) · [Lock checksums](lock.json) · [Success and failure videos](videos/index.html)
