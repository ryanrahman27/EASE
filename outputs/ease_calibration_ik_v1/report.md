# E231 · Adaptive and conventional differential IK on four arms

**With moderate calibration errors, adaptive IK averaged 7.32 mm of tool tracking error and model-based IK averaged 7.72 mm with the same tool sensor.** The paired reduction was 0.40 mm (95% interval 0.14–0.63). The adaptive controller also used 51% more summed joint travel during tracking. The first comparison was prespecified. Travel was a follow-up diagnostic.

![Tracking error and sampled joint travel](comparison.png)

## Design

The [protocol](protocol.json), [pose and error draws](cases.json), simulation code and model assets were [locked](lock.json) before evaluation. Each design contributed 32 new poses. Each pose supplied a target path, noise stream and set of static model error directions. All 128 poses were retained. The same eight probe commands yielded identical calibration histories and integration states across conditions, averaging 14.24 mm of tool travel. We used two laps of a 60-command path, generated with the true simulated arm. Unlike E230, the physical simulation never changes at the lap boundary.

All three controllers run the same damped least-squares translation servo at 25 Hz with gain 0.85, damping 0.045, a 0.04 rad step cap and joint and actuator limits. The adaptive estimator uses the frozen E229/E230 incremental ridge rule with 12 measured transitions, discount 0.98 and penalty 0.0001. Its external tool measurements have independent 0.5 mm noise per coordinate. Model IK uses its Jacobian at measured joint positions with the same noisy external tool feedback. A separate model-only control computes tool position by forward kinematics (FK) without the external sensor.

Only the conventional controller's geometric model receives errors. Each joint has an independently signed zero offset, the base has a signed yaw error and the tool point moves in a random local direction. The physical robot, position servos, targets, commanded angle coordinates, sensor frame and measured joints stay unchanged. Directions stay fixed across error magnitudes within a pose. Adaptive IK never reads this model, so one adaptive run is reused across all seven conditions for each pose. The 1,920 distinct rollouts represent 128 independent pose bundles across four fixed designs.

## Full-path accuracy

Mean per-path Euclidean position RMSE in mm over 120 commands. The last column gives adaptive minus measured-feedback model IK, with paired 95% intervals. Negative differences favor adaptive IK. Error columns give degrees per joint, degrees of base yaw and mm of tool displacement.

| Model | Errors | Adaptive | Model IK + measured XYZ | Model IK + FK only | Paired difference (mm) |
|---|---|---:|---:|---:|---:|
| Accurate | 0 / 0 / 0 | 7.32 | 7.67 | 7.62 | −0.35 [−0.58, −0.09] |
| Small | 0.5 / 1 / 5 | 7.32 | 7.67 | 14.52 | −0.35 [−0.58, −0.10] |
| **Moderate, primary** | **2 / 4 / 20** | **7.32** | **7.72** | **47.07** | **−0.40 [−0.63, −0.14]** |
| Large | 5 / 10 / 50 | 7.32 | 8.00 | 112.91 | −0.68 [−0.96, −0.40] |
| Joint zeros | 2 / 0 / 0 | 7.32 | 7.68 | 31.17 | −0.36 [−0.59, −0.11] |
| Base yaw | 0 / 4 / 0 | 7.32 | 7.69 | 30.53 | −0.37 [−0.61, −0.12] |
| Tool point | 0 / 0 / 20 | 7.32 | 7.68 | 21.79 | −0.36 [−0.58, −0.11] |

Differences use unrounded data. We resampled 32 complete paired poses within each fixed design 20,000 times (seed 231) and weighted the four designs equally. Intervals describe pose, path, noise and error-direction variation for those designs. Secondary intervals are descriptive.

### What explains the gap?

The model IK error with measured feedback rose by only 0.045 mm [−0.025, 0.114] from accurate to moderate calibration error. Most of the adaptive advantage already existed with accurate geometry. When the controller used FK to estimate position as well, moderate calibration errors added 39.45 mm [36.39, 42.59]. With the inaccurate model, giving conventional IK the independent sensor lowered its mean error from 47.07 to 7.72 mm. The large gap against FK-only control therefore mixes sensing and estimation effects. The primary comparison isolates the choice of motion map under matched sensing and a fixed servo.

## Results by design

Each row covers 32 paired paths. Model IK uses measured tool feedback. Pass counts are adaptive / model IK. A pass requires whole-path RMSE **at or below 10 mm**. This engineering threshold differs from E230's relative 3 mm tracking band.

| Design | Adaptive (mm) | Accurate IK (mm) | Moderate IK (mm) | Moderate paired difference [95%] | Accurate passes | Moderate passes |
|---|---:|---:|---:|---:|---:|---:|
| PiperX, 6 joints | 7.53 | 8.03 | 8.08 | −0.55 [−1.03, +0.03] | 28 / 28 | 28 / 25 |
| OpenArm v1, 7 joints | 2.86 | 1.85 | 1.92 | +0.94 [+0.61, +1.32] | 32 / 32 | 32 / 32 |
| Franka Panda, 7 joints | 13.91 | 15.11 | 15.15 | −1.23 [−1.85, −0.53] | 6 / 3 | 6 / 3 |
| Kinova Gen3, 7 joints | 4.97 | 5.69 | 5.71 | −0.74 [−1.01, −0.45] | 32 / 32 | 32 / 32 |
| **All 128** | **7.32** | **7.67** | **7.72** | **−0.40 [−0.63, −0.14]** | **98 / 95** | **98 / 92** |

With moderate errors, adaptive IK had lower RMSE on 79 paths. Both controllers passed 90, adaptive alone passed eight, model IK alone passed two, and both failed 28. The pass-rate difference was +4.69 percentage points [0.00, 9.38]. OpenArm favored conventional IK in mean error even though all paths passed. Panda accounts for 26 of 28 shared failures.

## Repetition and motion cost

On lap one under moderate errors the means were 7.77 mm adaptive and 7.63 mm model IK, a difference of +0.15 mm [−0.20, +0.53]. On lap two they were 6.73 and 7.80 mm, a difference of −1.07 mm [−1.26, −0.87]. Different approach states and path repetition prevent attributing this to the history update alone. Per-lap RMSEs are averaged independently. Whole-path RMSE uses both laps before averaging across poses.

In an exploratory check, we summed the absolute changes in all measured arm angles at command boundaries, excluding probes. At moderate error this averaged 3.42 rad for adaptive and 2.26 rad for model IK, a ratio of 1.51 [1.46, 1.57]. This measure omits substep reversals and does not measure energy. Equal calibration travel did not imply equal tracking travel.

The comparison uses a single fixed servo and repeated free-space XYZ paths, with gravity compensation and collisions disabled. It cannot establish optimal tuning, pose control, manipulation success or hardware performance. A useful next experiment would select servo gains and damping on separate development paths for each method and evaluate tracking at matched joint travel on new, nonrepeating paths.

## Verification and artifacts

All controller model Jacobians agreed with finite differences at calibration handoff to within 3 × 10⁻¹⁰ m/rad. An independent augmented least-squares implementation recalculated all 46,080 adaptive and exact-model commands with maximum discrepancy below 2 × 10⁻¹⁵ rad. The 22 full-mesh replays reproduced the stored tool positions exactly at command boundaries. Each video decoded to 160 frames. The gallery samples the first case of every observed paired outcome under accurate and moderate models per arm, plus the first large-error case per arm. Video frequencies do not represent pass rates.

- [Success and failure gallery](videos/index.html) and [video hashes](videos/manifest.json)
- [Summary](results.json), [per-path errors](per_episode.json), [lap and travel analysis](supplement.json)
- [Command verification](command_check.json), [archive hashes](audit.json), [trajectory arrays](trials/)
- [Source snapshots](source/), [runtime](runtime.json) and [robot model provenance](../ease_known_arm_tracking_v1/reproduction.md)

## Reproduction

Run from the repository root in the existing E230 environment. The runner verifies locked inputs and resumes from complete pose archives. To regenerate the rollouts independently, use a separate checkout with the same asset paths and a fresh output directory. The lock includes the original absolute checkout path for some source files.

~~~powershell
python -m examples.ease_fm.calibration_ik lock
python -m examples.ease_fm.calibration_ik
python -m examples.ease_fm.calibration_ik_results
python -m examples.ease_fm.calibration_ik_audit
python -m examples.ease_fm.calibration_ik_video
python -m examples.ease_fm.calibration_ik_report
~~~
