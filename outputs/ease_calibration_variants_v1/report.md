# E199 · Prospective calibration-based switching

The frozen calibration rule completed 49/64 tasks versus 49/64 for E120. It rescued 0 E120 failures and lost 0 E120 successes. Arm-level paired improvements and regressions occurred on 0 and 0 arms respectively.

Eight previously unevaluated six-joint variants from four fitting axis families. Each inherits the unchanged calibration-only fold excluding its design parent. No new coefficients, score averaging or rule selection.

## Paired full-task completion

| Block | Placements | Eligible | E120 | Always switch at 3 | Always switch at 6 | Frozen rule | Rescues | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 32 | 32 | 25 | 24 | 25 | 25 | 0 | 0 |
| Second | 32 | 32 | 24 | 23 | 24 | 24 | 0 | 0 |
| Total | 64 | 64 | 49 | 47 | 49 | 49 | 0 | 0 |

The rule proposed 2 switches and executed 2. The predeclared eligibility screen retained 64/64 starts. Ineligible branches keep E120 for scoring. The common six-command availability screen changed 0 early decisions relative to checking only the information available at command three. Among E120 failures, 3 placements could be rescued by at least one eligible switch in hindsight. Both fixed-switch comparators use the same eligibility screen.

## Per-arm outcomes

| Arm | Axis family | Eligible / starts | E120 | At 3 | At 6 | Rule | Rescues | Losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1990100 | axis_dev87_6_ZYXYXY | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |
| 1990101 | axis_dev87_6_ZYXYXY | 8/8 | 5 | 3 | 4 | 5 | 0 | 0 |
| 1990102 | axis_dev87_6_ZYXYZY | 8/8 | 3 | 4 | 5 | 3 | 0 | 0 |
| 1990103 | axis_dev87_6_ZYXYZY | 8/8 | 3 | 2 | 2 | 3 | 0 | 0 |
| 1990104 | six_amb_train_0 | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |
| 1990105 | six_amb_train_0 | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |
| 1990106 | six_amb_train_1 | 8/8 | 6 | 6 | 6 | 6 | 0 | 0 |
| 1990107 | six_amb_train_1 | 8/8 | 8 | 8 | 8 | 8 | 0 | 0 |

## Interpretation

The paired differences in the two fixed blocks were +0 and +0 completions. With equal numbers of starts per arm the overall difference was +0.00 percentage points. The descriptive 95% percentile interval resampling whole arms was [+0.00, +0.00] points. This interval describes variation across the sampled arms and does not account for all uncertainty within each arm. A zero-width interval can occur if all sampled arms have the same observed difference.

The frozen rule predicts the paired benefit of each analytical switch from 31 measured calibration displacements. Its coefficients, scaling and 0.05 margin were fixed before simulation. Task progress, object pose and final outcomes do not enter its scores. E120, its weights, recovery and interaction budget are identical across matched branches. Every eligible switched branch was checked for identical calibration, simulated states and task traces through the intervention. No outcome-based replacement or early stopping was used.

E198 uses original arm-excluded fits on additional fitting bodies. E199 evaluates new parameter variants in the same four axis families using each design parent's saved arm-excluded model. Neither panel tests new axis families or physical robots.

Native Windows Python ran MuJoCo 3.8.0 with the CUDA E120 ensemble. The 13 replay videos use the recorded simulator states, validate displayed tool and object positions against the traces, and include each observed selected-policy success/failure category per arm.

[Per-arm CSV](per_arm.csv) · [Summary](summary.json) · [Paired outcomes](paired.json) · [Locked placements](cases.json) · [Protocol](protocol.json) · [Lock checksums](lock.json) · [Success and failure videos](videos/index.html)
