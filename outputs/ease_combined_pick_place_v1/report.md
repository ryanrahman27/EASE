# E219 · One controller for calibration, grasp and release

One fixed controller uses the mirrored calibration probe, sustained descent height correction, descent link clearance, close/lift pad clearance, release link clearance and the guarded retreat. When height and clearance are both active, the height-weighted command goes through the clearance projection. It uses E120’s online motion estimate, the existing recovery and privileged MuJoCo geometry. Every placement uses the same phase rules.

## Regression on earlier successes

The combined controller retained **9/9** known successes. These placements were used during development.

| Placement | Previously successful E218 branch | Combined | Final XY error | Forbidden contact phases |
|---|---|---|---:|---|
| fresh 7 | Release branch | Pass | 1.28 mm | None |
| fresh 2 | Pad branch | Pass | 6.62 mm | None |
| fresh 5 | Pad branch | Pass | 4.16 mm | None |
| fresh 3 | Pad branch | Pass | 2.86 mm | None |
| fresh 6 | Pad branch | Pass | 7.56 mm | None |
| fresh 10 | Pad branch | Pass | 6.49 mm | None |
| old 0 | Pad branch | Pass | 3.26 mm | None |
| old 2 | Pad branch | Pass | 2.18 mm | None |
| old 4 | Pad branch | Pass | 24.03 mm | None |

## Prospective placement test

The 16 placements and calibration seeds were locked before the regression test. Each target was 60 mm from the cube’s starting position on the same six-joint fitting arm (1850115). All three controllers ran the same paired cases. A strict success requires grasp, lift, release, final position and speed within tolerance, and zero forbidden contact including calibration.

| Controller | Grasped | Lifted | Strict success | Episodes with forbidden contact |
|---|---:|---:|---:|---:|
| Combined | 5/16 | 5/16 | 5/16 | 1/16 |
| Pad branch | 5/16 | 5/16 | 4/16 | 2/16 |
| Release branch | 5/16 | 5/16 | 5/16 | 2/16 |

Paired comparison against the pad branch. The combined controller gained placement IDs 1. It retained every success of the comparison branch.

Paired comparison against the release branch. Both succeeded on exactly the same placements.

Of the 11 unsuccessful combined episodes, 11 never commanded finger closure, 0 recorded a grasp, and 0 recorded a lift. Forbidden contact occurred in 1. These counts can overlap.

At the recorded close check closest to meeting all four tolerances, 10 of these failures still exceeded both the 8 mm horizontal limit and the 0.08 tool-axis error limit. The check is ranked by the largest tolerance-normalized error; its measurements are saved for each placement.

| New placement | Combined | Pad branch | Release branch | Combined gripper closed | Combined outcome details |
|---:|---|---|---|---|---|
| 0 | Pass | Pass | Pass | Yes | 1.16 mm final XY error |
| 1 | Pass | Fail | Pass | Yes | 9.76 mm final XY error |
| 2 | Fail | Fail | Fail | No | no grasp |
| 3 | Pass | Pass | Pass | Yes | 19.28 mm final XY error |
| 4 | Fail | Fail | Fail | No | no grasp |
| 5 | Fail | Fail | Fail | No | no grasp |
| 6 | Fail | Fail | Fail | No | no grasp |
| 7 | Pass | Pass | Pass | Yes | 3.29 mm final XY error |
| 8 | Pass | Pass | Pass | Yes | 7.59 mm final XY error |
| 9 | Fail | Fail | Fail | No | no grasp |
| 10 | Fail | Fail | Fail | No | no grasp |
| 11 | Fail | Fail | Fail | No | no grasp |
| 12 | Fail | Fail | Fail | No | no grasp |
| 13 | Fail | Fail | Fail | No | no grasp |
| 14 | Fail | Fail | Fail | No | no grasp |
| 15 | Fail | Fail | Fail | No | no grasp; forbidden contact during probe, close, transport, lower, release, retreat, settle |

## What this establishes

The regression panel measures compatibility of the earlier fixes. The prospective panel measures placement generalization within one simulated arm and previously used workspace bounds. New-arm transfer and the value of learned history updates are separate questions. In the earlier E181 prospective test on 12 unseen six-joint bodies, online E120 completed 34/48 trials, the analytical estimator 35/48, and calibration-only E120 32/48; paired uncertainty intervals included zero. E181 used an earlier controller and a different cohort.

[Prospective case manifest](cases.json) · [Experiment lock](lock.json) · [Episode measurements](episode_metrics.json) · [Paired videos](videos/index.html) · [Earlier new-body comparison](../ease_fresh_recovery_v1/report.md)
