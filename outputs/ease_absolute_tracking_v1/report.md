# E229 · Does the learned estimator improve absolute tracking accuracy?

The selected analytical fit had lower error. The E120 reference ensemble averaged **8.30 mm** and the selected analytical estimator **7.02 mm**. Analytical minus learned error was **-1.28 [-1.54, -1.01] mm**. The learned estimator had lower mean error in 1/20 families. Its relative reduction was -18.2% against the selected comparator. The prespecified 10% point-estimate benchmark was missed.

![Absolute error and analytical settings](absolute_tracking.png)

## Design

The primary outcome was mean per-trajectory Euclidean position RMSE over the 60 commands after a disturbance. It uses actual tool and target positions, with no subtraction or pass threshold. We sampled 20 unused ZX-prefix six-axis layouts from the registry remaining after E228. Each contributed two fresh bodies and two starting poses. Each of those 80 cases experienced a separate +60° local-axis change at each of six joints. We retained all 480 paired trials. Each 95% interval resamples 20 entire families with replacement in 20,000 draws. Repeated poses and disturbances stay together.

All methods received eight matching calibration commands averaging 12.27 mm of travel integrated at 2 ms. Each estimator then drove its own 60-command approach. At the change, the simulator preserved all link poses. An unchanged continuation and six separate interventions shared each estimator’s saved state. The common target followed a repeated loop generated using the original arm. Methods received the current target and noisy tool measurements with 0.5 mm per-coordinate standard deviation. No change cue was given. Gravity compensation was enabled and arm contacts were disabled.

E120 here denotes the three frozen reference networks used in E224–E228. They predict the translation map from discounted joint and tool displacement statistics. The separate manipulation correction and grasp controller are outside this test. All conditions used the same damped least-squares servo. The simulator Jacobian was recorded only for diagnostics during tracking.

## Baseline selection

Before confirmation we compared 16 analytical settings on the first body and first pose of each of E228’s 20 families, across all six sites. We crossed centered positions versus discounted increments, 12 versus 32 transitions and penalties from 10⁻⁶ through 10⁻³. The lowest development RMSE was 5.18 mm for the 12-transition incremental fit with penalty 10⁻⁴. Original position ridge scored 7.66 mm. Selection used no confirmation outcomes. The original fit shrinks toward its eight-command map. The incremental fits shrink toward zero, discount by 0.98 and retain calibration transitions until displaced. Same-statistics ridge solves the normal equations with E120’s 32-transition history and 10⁻⁶ regularization.

## Confirmation

| Method | Changed RMSE (mm) | Unchanged RMSE (mm) | Relative band passes | Error minus E120 (mm), 95% interval |
|---|---:|---:|---:|---:|
| Learned reference ensemble | 8.30 | 6.72 | 312/480 | — |
| Selected incremental ridge | 7.02 | 5.64 | 321/480 | -1.28 [-1.54, -1.01] |
| Original position ridge | 10.24 | 7.16 | 260/480 | +1.94 [+1.26, +2.66] |
| Same-statistics ridge | 8.83 | 7.26 | 339/480 | +0.53 [+0.19, +0.81] |

Only the selected fit versus learned ensemble comparison was primary. After subtracting each controller’s unchanged RMSE, the selected fit’s increase minus E120’s increase was -0.20 [-0.43, +0.04] mm. For the secondary band metric, a pass required every five-command rolling RMS error to remain within 3 mm above that controller's unchanged curve.

| Changed joint | Learned RMSE (mm) | Selected fit RMSE (mm) | Fit minus learned (mm), descriptive 95% interval |
|---|---:|---:|---:|
| 1 | 11.24 | 9.27 | -1.97 [-3.08, -0.87] |
| 2 | 9.87 | 8.36 | -1.51 [-2.07, -0.95] |
| 3 | 7.50 | 6.44 | -1.07 [-1.68, -0.49] |
| 4 | 7.19 | 6.11 | -1.08 [-1.49, -0.62] |
| 5 | 7.23 | 6.04 | -1.19 [-1.62, -0.78] |
| 6 | 6.78 | 5.92 | -0.86 [-1.07, -0.67] |

## Secondary analysis of the analytical estimator

Two additional settings crossed the window length and regularization in the two incremental controls. Their protocol was recorded after the development sweep, while the confirmation rollouts were underway. All target, calibration and noise arrays matched the primary archives.

| Change | RMSE reduction (mm), descriptive 95% interval |
|---|---:|
| 32 to 12 transitions at 10⁻⁶ | -1.20 [-1.47, -0.96] |
| 32 to 12 transitions at 10⁻⁴ | +0.92 [+0.64, +1.26] |
| 10⁻⁶ to 10⁻⁴ at 32 transitions | +0.89 [+0.54, +1.22] |
| 10⁻⁶ to 10⁻⁴ at 12 transitions | +3.01 [+2.64, +3.40] |

The estimated benefit of shortening history increased by +2.12 [+1.75, +2.52] mm when regularization increased. The shorter window hurt at the weaker penalty and helped at the stronger penalty. This interaction was exploratory.

Before the intervention, mean approach RMSE was 6.88 mm for E120 and 6.10 mm for the selected fit. The selected fit also tracked better on unchanged continuations. The relative increase attributable to the intervention remains uncertain.

## Historical comparison

These retrospective absolute-error comparisons used the original position ridge. E226 used joint 3, E227 used its five new locations and E228 used all six locations with a privileged common approach. Each interval resamples whole families within one experiment. E228 subsequently supplied development arms for E229.

| Study | Learned RMSE (mm) | Original ridge RMSE (mm) | Original minus learned (mm), 95% interval |
|---|---:|---:|---:|
| E226 | 6.87 | 8.27 | +1.40 [+0.88, +1.99] |
| E227 | 7.50 | 9.13 | +1.62 [+1.03, +2.27] |
| E228 | 7.06 | 8.79 | +1.73 [+1.38, +2.10] |

[Paper scope and draft abstract](paper_scope.md) · [Protocol](protocol.json) · [Development sweep](selection.json) · [Paired results](results.json) · [Trajectories and errors](per_episode.json) · [Factor analysis](factor_results.json) · [Replays](videos/index.html) · [Reproduction](reproduction.md)
