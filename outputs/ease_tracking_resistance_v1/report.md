# E226 · Does E120 keep tracking through a change in joint response?

After the prespecified +60° hinge tilt, online E120 stayed in band for 116/160 episodes and online ridge for 91/160. The paired difference was +15.62 percentage points (95% whole-family bootstrap interval +6.88 to +23.75). The prospective test for a higher E120 rate passed. The estimated difference reached the separate five-point engineering benchmark.

## What counted as a success?

At each 40 ms command we measured true gripper-to-target distance and computed its trailing five-command RMS. We subtracted the same estimator’s error on the time-matched, unchanged arm. Success required all 60 values during the 2.4-second post-change loop to stay at or below +3 mm. The first window crosses the change boundary. A brief excursion counts as failure even if the arm later recovers. This measures resistance to added error. Absolute accuracy is reported separately.

## Cohort and pairing

Twenty simulated six-joint axis families were held out from all E224 training and evaluation layouts, its audited axis catalogs, and E225. We drew four physical bodies per family and tested two distinct starting poses per body. Each estimator got eight identical executed calibration commands. The estimator weights, ridge penalty, online history windows and tracking controller were frozen from E225. During tracking, both estimators continued updating from measured motion. Neither received the switch time or new kinematics.

Mean end-effector travel across calibration command endpoints was 11.80 mm (range 3.12–27.84). Every method replayed the same calibration to an identical hashed joint/XYZ history and terminal simulator state. Each change magnitude forked from the same pre-switch state within an estimator. Targets and sensor noise draws were shared across methods. At the switch, joint 3’s hinge axis changed without a jump in link pose. The simulator used gravity-compensated, collision-disabled free-space tracking.

## Uninterrupted tracking by signed hinge tilt

| Joint 3 tilt | E120 passes | Ridge passes | E120 minus ridge (percentage points) | Paired 95% interval |
|---|---:|---:|---:|---:|
| +30° | 152/160 | 136/160 | +10.00 | [+3.12, +18.12] |
| +60° (primary) | 116/160 | 91/160 | +15.62 | [+6.88, +23.75] |
| +90° | 78/160 | 60/160 | +11.25 | [+4.38, +18.75] |
| -60° | 110/160 | 90/160 | +12.50 | [+4.38, +21.25] |

![Uninterrupted tracking rates and paired differences at four angles](resistance_by_angle.png)

At +60°, both estimators passed 82 times and both failed 35 times. E120 alone passed 34 times and ridge alone passed 9 times. Across families the E120 pass count was higher in 15, equal in 1, and lower in 4. The primary interval resamples all eight paired episodes within each sampled family as a block, for 20,000 draws. The other angles are descriptive checks on the same bodies and histories. A negative tilt rotates toward the opposite local direction.

## Absolute tracking accuracy

| Tilt | E120 mean post-change RMSE (mm) | Ridge mean post-change RMSE (mm) | Absolute error within 3 mm throughout, E120 / ridge (of 160 each) |
|---|---:|---:|---:|
| +0° | 6.27 | 6.59 | 0 / 0 |
| +30° | 6.40 | 6.84 | 0 / 0 |
| +60° | 6.87 | 8.27 | 0 / 0 |
| +90° | 8.11 | 11.52 | 0 / 0 |
| -60° | 7.19 | 8.37 | 0 / 0 |

As a secondary reference check, we gave both methods the same threshold by averaging their two unchanged error curves at each command and adding 3 mm. Under that common threshold, 114/160 E120 and 83/160 ridge episodes passed at +60°. This comparison also reflects differences in baseline tracking accuracy.

Independent calibration replays recorded all 160 two-millisecond physics steps per case for each method. The two tool paths were identical at every sample in every pair. Integrated travel averaged 11.86 mm (range 3.18–27.87). Recompiled XML models reproduced all four signed changes in one pose per family to within one micron at the tool after a joint command. [Calibration audit](calibration_substeps.json) · [Axis checks](axis_checks.json)

## Comparison with the earlier cohort

E225 first reported the uninterrupted endpoint as a descriptive result: 54/72 E120 passes and 45/72 ridge passes at +60°. The E226 rate difference of +15.62 points comes entirely from the 20 new families. E225 contributed no cases to the E226 interval. [E225 report](../ease_online_recovery_v1/report.md)

## Family-level primary results

| Initial joint axes | E120 passes (of 8) | Ridge passes (of 8) |
|---|---:|---:|
| ZYYYZY | 5 | 4 |
| ZYYXXZ | 5 | 4 |
| ZYZXZY | 7 | 6 |
| ZYYYYX | 7 | 6 |
| ZYXZYY | 4 | 2 |
| ZYYZXY | 7 | 5 |
| ZYYZXZ | 4 | 1 |
| ZYZZXZ | 7 | 8 |
| ZYYXZZ | 8 | 6 |
| ZYZZYX | 7 | 4 |
| ZYXXYZ | 7 | 4 |
| ZYXXZZ | 6 | 2 |
| ZYYXXX | 5 | 6 |
| ZYXYZZ | 5 | 6 |
| ZYZYZZ | 5 | 5 |
| ZYYYXY | 8 | 7 |
| ZYYYYY | 6 | 3 |
| ZYXZXY | 3 | 1 |
| ZYXYZX | 5 | 7 |
| ZYYZZY | 5 | 4 |

The inference concerns this sampled set of six-joint families, the specified change to joint 3, and the E225 noise and servo settings. A relative pass can occur while absolute tracking error exceeds 3 mm. Individual families share the first two joint axes and geometry-generation procedure. No hardware or contact manipulation was evaluated.

The archive contains 160 paired cases and 4 verified side-by-side videos, selected by paired outcome. Link poses were checked for continuity at every switch, target and tool positions were checked while rendering, and every video frame was decoded for verification.

[Protocol and family exclusions](protocol.json) · [Per-angle and per-family results](results.json) · [Per-episode metrics and traces](per_episode.json) · [Executed trajectories](trials/) · [Success and failure videos](videos/index.html) · [Reproduction](reproduction.md)
