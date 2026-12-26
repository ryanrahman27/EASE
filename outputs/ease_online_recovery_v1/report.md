# E225 · Recovery after an unannounced change in arm kinematics

Online E120 took 0.362 s on average to settle after a 60° change in the third hinge axis. Online ridge took 0.448 s. The paired ridge-minus-E120 difference was +0.086 s (95% family-bootstrap interval -0.056 to +0.222). The predeclared faster-E120 criterion was not met.

## Test design

Twelve fresh procedural six-joint axis families were excluded from all axis catalogs audited in E224 and from both of E224’s family splits. Three bodies per family and two starting poses per body gave 72 cases. All cases used gravity-compensated, collision-disabled free-space dynamics. Each controller tracked the same 2.4-second Cartesian target loop twice. At the midpoint the simulator rotated joint 3’s hinge axis in its local frame by 60°, by 30° in a secondary test, or by 0° for the paired unchanged trajectory. The hinge rest orientation was recomputed at the current joint angle. The simulator verified continuity of all world link positions and rotations and verified the prescribed axis angle. The intervention changes future motion without instantly changing tool position. This is a simulated joint reconfiguration, with no estimator access to the new axis or change time.

All controllers started from identical eight-command calibration histories, actuator state and poses. Mean calibration tool travel was 11.46 mm (range 2.85–23.93). The controller updated every 40 ms with the same target and paired 0.5 mm Cartesian observation noise. Each method’s changed, unchanged and frozen-map suffixes forked from its own identical pre-change simulator state and estimator history. Across estimators, pre-change tracking could produce different switch poses. No weights, cutoff or regularization strength were tuned here.

## Recovery time and accuracy

At each command, trailing five-command tracking RMSE on the changed trajectory was compared with the same controller’s synchronized unchanged trajectory. A case settled when error stayed within 3 mm above that reference for the rest of the episode, with at least five confirming samples. Time marks the start of this sustained return. Cases that never exceeded the band contribute zero. Unresolved cases contribute the 2.4-second observation limit, so long-run recovery time remains unknown. The conditional median below only includes cases that left the band and subsequently recovered.

| Third-axis change | Estimator | Capped mean (s) | Never outside | Recovered after leaving | Unresolved | Median among recovered (s) | Post RMSE (mm) | Final RMSE ≤10 mm |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 60° | E120 | 0.362 | 54 | 16 | 2 | 1.36 | 7.45 | 57/72 |
| 60° | ridge | 0.448 | 45 | 25 | 2 | 1.12 | 8.38 | 54/72 |
| 60° | exact | 0.000 | 72 | 0 | 0 | — | 6.57 | 55/72 |
| 30° | E120 | 0.156 | 65 | 5 | 2 | 1.56 | 7.07 | 58/72 |
| 30° | ridge | 0.138 | 65 | 5 | 2 | 1.16 | 7.21 | 50/72 |
| 30° | exact | 0.000 | 72 | 0 | 0 | — | 6.55 | 56/72 |

The exact-Jacobian row is a privileged reference that immediately receives the changed kinematics. The fixed target was generated before reconfiguration, so some changes can also affect task difficulty. The time metric is relative to each estimator’s own unchanged performance; the absolute post-change RMSE and final 10 mm check give the corresponding tracking accuracy.

## Contribution of online updates

| Estimator | Live post-change RMSE (mm) | Frozen-map post-change RMSE (mm) | Live unchanged RMSE (mm) | Frozen unchanged RMSE (mm) |
|---|---:|---:|---:|---:|
| E120 | 7.45 | 10.05 | 6.90 | 6.74 |
| ridge | 8.38 | 10.33 | 7.01 | 6.75 |

The freeze ablation holds the last motion map fixed after command 60 and continues to use live Cartesian feedback. Large frozen errors on the unchanged loop also reflect the cost of running a local linear map open to model drift through a changing posture.

## Per-family primary comparison

| Starting joint axes | E120 mean (s) | Ridge mean (s) | E120 post RMSE (mm) | Ridge post RMSE (mm) |
|---|---:|---:|---:|---:|
| ZYZXZX | 0.160 | 0.453 | 9.87 | 6.13 |
| ZYXXXZ | 0.700 | 1.247 | 8.58 | 12.23 |
| ZYXYYZ | 0.400 | 0.393 | 6.81 | 7.39 |
| ZYYXZY | 0.307 | 0.280 | 5.52 | 5.94 |
| ZYXZZX | 0.700 | 1.040 | 6.96 | 12.55 |
| ZYZZYY | 0.060 | 0.180 | 6.40 | 7.28 |
| ZYYZXX | 0.480 | 0.560 | 7.64 | 8.41 |
| ZYYYYZ | 0.947 | 0.540 | 9.74 | 12.29 |
| ZYZYYY | 0.067 | 0.173 | 5.58 | 5.91 |
| ZYXXZX | 0.000 | 0.087 | 6.25 | 6.84 |
| ZYYZYZ | 0.140 | 0.280 | 6.13 | 6.16 |
| ZYZZXX | 0.387 | 0.140 | 9.91 | 9.45 |

The primary interval resamples complete families 20,000 times. An E120 speed advantage required a positive lower bound and an improvement of at least 0.12 s. All 72 cases enter the primary estimate. State archives contain every target, executed joint configuration, tool position, command, estimator prediction error and local map error. The unchanged and changed branches share their stored prefix. Videos display paired executed states, synchronized unchanged-reference errors and both recovery outcomes.

[Locked protocol](protocol.json) · [All results and paired intervals](results.json) · [Per-case outcomes and recovery curves](per_episode.json) · [Trial archives](trials/) · [Recovery and failure videos](videos/index.html)

## How many had settled by each time?

Shares include cases that never left the band. The clock starts at reconfiguration and requires sustained return through the observation horizon.

| After the 60° change | E120 | Ridge |
|---|---:|---:|
| 0.4 s | 77.8% | 65.3% |
| 0.8 s | 79.2% | 75.0% |
| 1.2 s | 84.7% | 83.3% |
| 1.6 s | 87.5% | 88.9% |
| 2.0 s | 93.1% | 97.2% |
| 2.4 s | 97.2% | 97.2% |

E120 stayed inside the primary band throughout 54/72 episodes, compared with 45/72 for ridge. The descriptive paired difference was +12.5 percentage points [+2.8, +22.2]. Among the 13 cases where both left the band, capped mean settling times were 1.46 s and 1.35 s respectively. This outcome-selected subgroup describes the sample; the full-cohort comparison remains primary.

## Identical-state handoff and threshold sensitivity

In the secondary matched-state test, the exact-Jacobian controller drove the common first loop. Both adaptive estimators received its same noisy joint and tool history, then took control from the same saved state. Neither received the exact map. Both continued updating through the second loop. These secondary checks reuse the same families.

| Prefix driver | Excess-error band | E120 mean (s) | Ridge mean (s) | Ridge minus E120 (s), 95% interval |
|---|---:|---:|---:|---:|
| Own controller | 1 mm | 1.116 | 0.919 | -0.197 [-0.502, +0.077] |
| Own controller | 3 mm | 0.362 | 0.448 | +0.086 [-0.056, +0.222] |
| Own controller | 5 mm | 0.173 | 0.302 | +0.129 [+0.021, +0.236] |
| Common reference | 1 mm | 1.056 | 0.905 | -0.151 [-0.349, +0.085] |
| Common reference | 3 mm | 0.288 | 0.394 | +0.106 [-0.076, +0.289] |
| Common reference | 5 mm | 0.100 | 0.263 | +0.163 [-0.011, +0.334] |

[Matched-state results](handoff_results.json) · [Executed states](handoffs/)

An independently recompiled changed model reproduced a 40 ms joint command on one arm from each of the 12 families, with maximum joint-position difference 1.4e-09 radians. The first test case also reproduced both original E224 controller implementations through all 60 prefix commands. [Numerical checks](implementation_checks.json)

[Reproduction instructions](reproduction.md)
