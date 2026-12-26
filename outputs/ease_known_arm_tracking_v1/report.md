# E230 · Tracking on four named robot designs

The analytical estimator selected in E229 averaged **7.54 mm** of absolute tool-position error after a joint-axis change, compared with **9.48 mm** for the frozen E120 reference ensemble. With each design weighted equally, ridge reduced RMSE by **1.94 mm** (20.4%, paired 95% interval for the reduction 1.45–2.45 mm). Ridge's mean error was lower on each model. The OpenArm interval includes zero.

![Absolute error and paired reductions by arm](by_arm.png)

## Prespecified comparison

| Simulated design | Arm joints | Paired trials | E120 RMSE | Ridge RMSE | E120 minus ridge, 95% interval (mm) | Matched calibration travel |
|---|---:|---:|---:|---:|---:|---:|
| PiperX | 6 | 96 | 10.53 mm | 8.03 mm | 2.50 [1.84, 3.39] | 15.34 mm |
| OpenArm v1 | 7 | 112 | 3.78 mm | 3.21 mm | 0.58 [−0.22, 1.37] | 17.64 mm |
| Franka Panda | 7 | 112 | 15.96 mm | 12.82 mm | 3.14 [1.87, 4.67] | 13.83 mm |
| Kinova Gen3 | 7 | 112 | 7.64 mm | 6.11 mm | 1.53 [0.64, 2.31] | 14.59 mm |

Each model contributed 16 starting poses sampled before evaluation. Each pose supplied one target loop and sensor-noise sequence, one unchanged continuation and a separate +60° local-axis intervention at every arm joint. All 432 paired disturbances were included. The primary outcome was the root mean square of the Euclidean tool-to-target distance over 60 post-change commands. We averaged joints within pose, poses within design and the four designs equally. Displayed differences use unrounded means. The machine-readable results use the opposite sign convention, ridge minus E120.

The intervals resample 16 complete pose and trajectory pairs within each fixed design, preserving all site comparisons and method pairs, with 20,000 draws and seed 230. They describe uncertainty across the sampled operating conditions on these four designs. The site-specific results are descriptive. The four models differ in workspace, target geometry and servo response, so cross-model error rankings have limited meaning.

## How much did the disturbance add?

| Condition | E120 | Tuned ridge | Difference |
|---|---:|---:|---:|
| Before the change | 8.04 mm | 7.36 mm | 0.68 mm |
| Unchanged continuation | 7.87 mm | 6.31 mm | 1.56 mm |
| Changed continuation | 9.48 mm | 7.54 mm | 1.94 mm |
| Increase over unchanged | 1.61 mm | 1.23 mm | 0.38 mm |

The average disturbance-specific difference was **0.38 mm [0.08, 0.68]** in favor of ridge, a secondary comparison. Most of the absolute gap was already present in the unchanged continuations. On Panda, ridge had lower absolute error but its increase over unchanged was slightly larger (0.96 versus 0.84 mm). Both estimators drove their own approaches. Their poses at the instant of the change could differ. This design measures closed-loop performance and cannot isolate the causal effect of individual estimator updates.

## Uninterrupted tracking and videos

An episode passed the secondary band criterion if every five-command rolling RMS error stayed at most 3 mm above that estimator's synchronized unchanged error. The first window includes the last four pre-change samples. A single excursion fails this criterion. Absolute accuracy is reported separately above.

| Design | Both passed | E120 alone | Ridge alone | Both failed | E120 total | Ridge total |
|---|---:|---:|---:|---:|---:|---:|
| PiperX | 57 | 5 | 7 | 27 | 62/96 | 64/96 |
| OpenArm | 57 | 12 | 19 | 24 | 69/112 | 76/112 |
| Panda | 51 | 12 | 24 | 25 | 63/112 | 75/112 |
| Kinova | 76 | 5 | 9 | 22 | 81/112 | 85/112 |
| Raw counts | 241 | 34 | 59 | 98 | 275/432 | 300/432 |

The [video gallery](videos/index.html) presents the first occurrence of each paired outcome on each model, in pose and joint order. All 16 clips replay the actual commands with full visual models. Maximum tool deviation across selected replays was below 10⁻¹² m. The gallery illustrates outcomes and is deliberately balanced across categories. [Video manifest](videos/manifest.json)

## Estimators and matching

E120 used the same three reference networks as E229, with 32 discounted joint and tool displacement transitions and an active-joint mask. The tuned incremental fit retained its 12-transition window, 0.98 discount and 10⁻⁴ penalty. Both updated from measurements while all weights and estimator settings remained frozen. We generalized array dimensions to the active joint count and used each model’s joint and actuator limits. Both used the same damped least-squares servo with gain 0.85, damping 0.045 and a 0.04 rad per-joint command cap. The separate manipulation correction ensemble was outside this test.

The same eight calibration commands were independently executed for each method. Tool paths, noisy measurements and integration states matched exactly across estimators, including every 1 ms OpenArm step and every 2 ms step on the other models. Mean travel was 15.35 mm, with zero within-pair difference. Physical travel varied across designs. Both methods then tracked the same target at 25 Hz with paired 0.5 mm per-coordinate observation noise. After 2.4 seconds, the axis rotated without moving the links at the switch. The target loop repeated for another 2.4 seconds. The controller received no change signal. Each branch issued the same first command as its unchanged control.

## Simulation scope and verification

The results concern gravity-compensated free-space tracking in MuJoCo with arm collisions disabled. The 60° tilt is a synthetic stress test. The target loop was generated on each original arm, so the altered arm's reachability can change. The four models were external to E229's selection cohort. Some had previously appeared in project demos or other experiments. These trials provide evidence about these specific simulations. They do not measure physical hardware or grasp reliability.

PiperX used the existing URDF conversion with project position servos (gain 600, velocity gain 35, damping 2 and armature 0.02). OpenArm, Panda and Kinova retained their source arm actuators. The Kinova model tracks the bracelet interface, while the other models track gripper tool points. Model sources and offsets are recorded in the [reproduction notes](reproduction.md).

The batched learned maps agreed with the scalar implementation to within 10⁻⁶ on calibration and approach histories. Independent repeated analytical updates agreed with the batched fit to within 10⁻¹¹. A second check recompiled 54 changed XML branches, one pose per arm, all joints and both methods. Compiling from scratch recalculates reference-pose solver weights, producing up to 0.125 mm of replay deviation. Matching those weights to the in-place intervention reproduced all 54 tool traces exactly. [Recompilation checks](recompiled_checks.json)

[Protocol](protocol.json) · [Frozen inputs](lock.json) · [Per-arm and per-joint results](results.json) · [All paired error traces](per_episode.json) · [Calibration audit](calibration_audit.json) · [E229 comparison](../ease_absolute_tracking_v1/report.md)
