# E207 · Joint commands and gripper motion at the first descent divergence

## Case 100

On the same six-joint arm, with identical calibration and initial E120 estimate, moving the cube 6.28 mm separated a missed grasp from a successful placement. The grippers entered descent at nearly the same height (330.48 and 330.52 mm). Over the first 17 commands the failed gripper fell behind. It was 11.81 mm higher before command 18 and 13.43 mm higher afterward. Neither gripper touched the cube with a pad during those first 18 commands. The E204 detector flagged command 18 as the start of three consecutive commands with at least 12 mm excess height error.

| Measured at descent command 18 | No grasp | Successful placement |
|---|---:|---:|
| Joint 4 issued increment (mrad) | −8.60 | −24.83 |
| Joint 4 measured travel (mrad) | −5.92 | −14.06 |
| Joint 6 issued increment (mrad) | +40.00 | +18.89 |
| Joint 6 measured travel (mrad) | +19.35 | +9.14 |
| Gripper displacement X, Y, Z (mm) | +1.21, +1.84, −0.36 | −1.15, +0.32, −1.98 |

Replaying the successful command from the failed state lowered the gripper **1.59 mm** in 40 ms. Its original command lowered it **0.36 mm**. This came with a tradeoff. The successful command increased the failed gripper's horizontal error to its own placement by **1.05 mm**. The original command reduced that error by **0.55 mm**. Reversing the exchange on the successful state reduced descent from **1.98 to 0.72 mm**.

Of the 1.62 mm difference in downward travel that step, 1.25 mm followed the command and 0.37 mm followed the starting state and scene. Joint 4 accounted for 0.98 mm of the command component, averaged over both recipient states and all joint replacement orders. Joint 6 had the largest difference in target increment but contributed only 0.18 mm of the vertical effect.

![Case 100 gripper height and joint contributions](case_100_motion.png)

## Across fitting arms

All 23 E204 first-descent events reproduced from the archived trajectories on eight fitting arms. Each pair had a missed grasp and a grasp. Fourteen of the grasping trajectories also completed placement. The analysis conditions on opposite grasp outcomes, so the counts cannot estimate a task success rate.

| Measure at the first equal-command event | Result |
|---|---:|
| Events compared at the same descent command | 21 |
| Issued six-joint increment difference, median Euclidean norm | 25.50 mrad |
| Measured six-joint travel difference, median Euclidean norm | 12.60 mrad |
| Measured gripper displacement difference, median Euclidean norm | 2.52 mm |
| Command / starting-state components of displacement, median norms | 2.18 / 0.35 mm |
| Events with larger command than starting-state displacement component | 20/21 |

The exception was case 69, flagged on the first descent command. Its command component was 0.02 mm and its state component 0.18 mm. Cases 82 and 83 only crossed the criterion at unequal phase endpoints. Their failed trajectories used 100 descent commands, while the grasping trajectories used 25 and 21. Both endpoint comparisons are saved separately from the 21-event summary.

The direction of the difference matters. In all eight matched events flagged for excess height, the failed command contributed more to lost downward progress than the starting state did. Joint 4 contributed the largest absolute command effect on height in six of those eight cases, spanning three arms. Joint 2 contributed the largest effect in the other two. Of the 13 matched events flagged for horizontal error, nine had a larger command than state contribution to the change in that error. Case 30 triggered both criteria. The single matched axis-error event had a larger state contribution to the axis-error change, even though its translational displacement was more sensitive to the command.

## Replay and interpretation

The original E120 estimator, bounded recovery, clearance protections and calibration were frozen. Commands come from the recorded actuator targets after controller protections. Each target is an offset from the recipient's pre-command joint angles. Measured travel comes from successive simulator states. A sample is 20 MuJoCo substeps of 2 ms. World XYZ refers to the grasp-center site. No new interaction was added to either archived episode.

At each of 568 paired steps, both issued commands were simulated independently on each starting joint position, velocity and cube scene. The original actuator limits remained active on command exchange. Six of the 21 matched event swaps encountered target clipping on at least one recipient. All 1,136 native one-step replays matched the recorded motion to within 0.000001 mm in translation and 0.000001 mrad in joint travel. The component calculation averages both orders of exchanging state and command. The two vectors sum to the native difference. Their norms do not in general add. At each event we also replayed all 64 subsets of the six command entries on each starting state, assigning each joint its mean marginal effect over all replacement orders.

These replays identify which command entries changed the next motion. They do not establish that replacing a command would recover the full grasp or explain why the controller issued it. The next discriminating test for case 100 is to follow the joint-4 target through the controller and clearance projection during commands 1–17, then test a bounded change against both vertical progress and horizontal alignment.

## Artifacts

- [Paired success and failure replay gallery](videos/index.html) and [case 100 video](videos/E198_pair_100.mp4)
- [All first divergences](first_divergences.csv), [ordered descent measurements](descent_steps.csv), [per-arm table](per_arm.csv) and [joint contributions](joint_contributions.csv)
- [Protocol](protocol.json), [summary](summary.json), [input hashes](input_hashes.json) and [artifact hashes](result_hashes.json)

In the measurement tables, `f` is the no-grasp side and `g` the grasp side. Joint columns 1–6 are in actuator order. Error columns describe horizontal distance to each placement, vertical distance to the 240 mm descent target, and dimensionless gripper-axis error. Positive error changes mean worse alignment. Displacement components use world millimeters. Each replay in the gallery uses archived states from both complete trajectories and pauses at the recorded divergence.
