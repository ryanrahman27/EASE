# E233 · Motion efficiency on unfamiliar simulated arms

**A shared two-step ridge estimator reduced mean joint travel by 22.7% [21.1, 24.4] on two held-out robot designs.** It passed 62 of 128 paths, the same observed count as the shared one-step estimator. Five gains offset five losses. Conventional IK with moderate model error still tracked more accurately and used less joint motion. Doubling execution time raised the two-step pass count from 30 to 62 on a separate set of 64 paths.

[Paper](../../papers/ease-motion/main.pdf) · [Source](../../papers/ease-motion/source.zip) · [Supplement](../../papers/ease-motion/supplement.zip) · [Main videos](videos/index.html) · [Pace videos](pace/videos/index.html)

## Design

We used the 64 E232 development paths on PiperX, OpenArm, Panda and Kinova to test 60 settings per method, totaling 11,520 development rollouts. After reviewing development data, we locked the [test protocol](protocol.json), [selection](selection.json), [cases](cases.json) and [input hashes](test_lock.json). The 256 main evaluation paths include 32 per familiar design and 64 each for the UR5e and KUKA LBR iiwa 14. Neither external design entered parameter selection. Their models and eight probe commands were checked before testing. All paths were retained.

All controllers share eight probes, measured joint positions, matched tool noise, joint limits, per-joint response compensation from the probes and a 0.04 rad command limit. Measured motion determines the adaptive translation map. One-step ridge retains 12 transitions with a 0.98 discount. Two-step ridge fits overlapping two-command displacements with a 0.96 discount from calibration onward. Both use a fixed 0.0001 estimation penalty. A single setting per method applies to all six robots. All selected gains are one and no selected controller smooths commands. Damping before response scaling is 0.15 for two-step ridge and 0.095 for one-step ridge and model IK. Model IK uses an independent tool sensor along with synthetic controller-model errors of 2° per joint, 4° base yaw and 20 mm tool offset. We also ran accurate geometry.

A pass requires a whole-path position RMSE of at most 10 mm. Travel sums absolute encoder displacements across joints at 25 Hz over the tracking phase. It excludes probes and does not measure energy. The original test duration is 4.8 seconds. Each trajectory has 120 distinct Cartesian targets, identical within a comparison. This is gravity-compensated free-space translation with collisions disabled in simulation.

![Tradeoffs on fresh paths](tradeoff.png)

## Test outcomes

| Cohort and method | Mean error (mm) | Mean travel (rad) | Passes |
|---|---:|---:|---:|
| Familiar · previous E232 adaptive | 3.54 | 3.61 | 123/128 |
| Familiar · shared one-step | 4.30 | 3.85 | 124/128 |
| Familiar · shared two-step | 4.06 | 3.06 | 127/128 |
| Familiar · model IK | 1.32 | 2.49 | 128/128 |
| Held-out · shared one-step | 17.26 | 4.40 | 62/128 |
| Held-out · shared two-step | 14.20 | 3.40 | 62/128 |
| Held-out · model IK | 10.66 | 2.43 | 79/128 |
| Held-out · accurate model IK | 10.55 | 2.37 | 78/128 |

On familiar arms, the revised controller used 15.4% less travel than the previous per-arm controller [13.5, 17.4]. It lost one Panda success and gained five passes. Its average error rose 0.52 mm [0.12, 0.90]. On held-out arms the one-step to two-step change reduced error by 3.06 mm [1.88, 4.37] on average. With damping matched to the two-step method, one-step ridge passed 58 paths and the two-step method still saved 23.2% travel [21.3, 25.1].

| Held-out design | One-step passes | Two-step passes | Model IK passes | Two-step travel reduction vs one-step |
|---|---:|---:|---:|---:|
| UR5e | 5/64 | 9/64 | 16/64 | 17.5% |
| KUKA iiwa 14 | 57/64 | 53/64 | 63/64 | 27.6% |

The prespecified sample criteria were met. Travel savings had a positive lower bound and aggregate passes did not decrease. The more conservative five-point noninferiority check was inconclusive. All five lost successes were on iiwa. The paired pass difference was 0.0 percentage points [−4.69, +4.69] by bootstrap. A conservative bound based on exact arm-specific loss probabilities gave a lower limit of −12.69 points. Intervals resample complete paths within each design 20,000 times using seed 233 and condition on the selected settings. Inference concerns these fixed models.

## Secondary pace experiment

![Paired timing results](pace.png)

After observing low UR5e success we locked a [separate timing experiment](pace/protocol.json). We used 32 additional paths per held-out arm and inserted midpoints for the slower condition. The controller ran at 25 Hz in both conditions. Each path kept the original target sequence and shared sensor noise at the common waypoints. The longer duration supplies additional observations and feedback corrections. No tuning changed.

| Method | Passes in 4.8 s | Passes in 9.6 s | 9.6 s mean RMSE | 9.6 s travel |
|---|---:|---:|---:|---:|
| One-step ridge | 30/64 | 55/64 | 4.56 mm | 5.95 rad |
| Two-step ridge | 30/64 | 62/64 | 3.21 mm | 3.69 rad |
| Model IK | 37/64 | 63/64 | 1.21 mm | 2.50 rad |

Two-step ridge improved from 4 to 30 passes on UR5e and from 26 to 32 on iiwa. Scoring the common 120 waypoints gives the same pass counts. These outcomes support a speed-dependent transfer claim limited to position tracking. The high pass rate at 9.6 seconds cannot be generalized to the original timing, physical manipulation or arbitrary robots.

## Records

- [Summary](results.json), [main per-path metrics](paths.csv), [per-command errors](per_episode.json), [pace summary](pace/results.json), [pace paths](pace/paths.csv)
- [Main replays](videos/index.html) and [paired timing replays](pace/videos/index.html) cover observed success and failure categories. All 23 decoded to 160 frames and matched saved tool traces exactly at command boundaries. [Checks](video_audit.json)
- An independent [command audit](command_audit.json) reproduced 122,880 primary and accurate-model commands to within 5 × 10⁻¹⁴ rad. [Archive](trials/) · [Source snapshots](source/) · [Runtime](runtime.json)
- [UR5e](models/universal_robots_ur5e/ur5e.xml) and [iiwa 14](models/kuka_iiwa_14/iiwa14.xml) use native position actuators and the attachment site from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/cda5236f98383f6fbaa4820c6b18dba892cd087f). Model licenses are stored beside the files. The four familiar models use the [E230 configuration](../ease_known_arm_tracking_v1/reproduction.md).

## Reproduction

Use the existing E232 checkout and environment. The simulation scripts verify locked inputs and resume complete case files. Source locks include paths specific to this checkout. The supplementary data package supports figure regeneration without simulator dependencies.

~~~powershell
python -m examples.ease_fm.efficient_ik_assets
python -m examples.ease_fm.efficient_ik check
python -m examples.ease_fm.efficient_ik
python -m examples.ease_fm.efficient_ik_test
python -m examples.ease_fm.efficient_ik_results
python -m examples.ease_fm.efficient_ik_pace
python -m examples.ease_fm.efficient_ik_video
python -m examples.ease_fm.efficient_ik_pace_video
python -m examples.ease_fm.efficient_ik_audit
python papers/ease-motion/figures.py
python -m examples.ease_fm.efficient_ik_archive
~~~
