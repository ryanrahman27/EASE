# E215 · Pre-close alignment and post-release clearance on a six-joint arm

**Earlier alignment recovered two of eleven missed grasps through full placement. A separate retreat guard turned placement 3 into a full success while preserving its release.** These are paired simulation results on previously diagnosed placements of fitting arm 1850115. Each comparison uses the identical placement, calibration seed, online E120 estimator and frozen bounded recovery.

## Alignment before finger closure

| Controller on the 11 native misses | Closed | Grasped | Lifted | Full placement | Episodes with forbidden contact | Prior successful controls retained |
|---|---:|---:|---:|---:|---:|---:|
| Native E120 | 0 | 0 | 0 | 0 | 1 | 3/3 |
| Correct during existing pre-close retries | 1 | 1 | 1 | 1 | 1 | 3/3 |
| Also correct from descent command 21 | 3 | 3 | 3 | 2 | 1 | 3/3 |

The correction estimates how a joint command will change gripper position and tool direction over the next 40 ms. It uses finite differences on copies of the MuJoCo state. It balances horizontal, vertical and angular error against their existing readiness tolerances, subject to the command and table-clearance constraints. The gripper still has to pass the original readiness check before closing. The early condition was an exploratory follow-up. Both conditions use the original interaction budgets and make additional simulator queries. The E120 weights, measured bias, recovery logic, probe schedule and scoring criteria stayed fixed.

- **Placement 10** needed five open-gripper corrections. From the same entry pose, native E120's closest readiness attempt still had tool-axis error 0.086 against a limit of 0.080. On the sixth readiness check the late correction reached 0.077, with 5.10 mm horizontal error and 7.91 mm height error. The cube finished 1.82 mm from target.
- **Placement 6** needed the earlier start. Native E120 entered close 42.79 mm off horizontally and 46.97 mm off in height. Earlier alignment reduced these to 9.45 mm and 3.24 mm at entry. The second check passed, and the cube finished 3.47 mm from target.
- **Placement 7** also passed readiness with earlier alignment and released the cube 2.92 mm from target. The scorer recorded left-pad contact with links 1 and 2 during descent, also present in its native replay. It remains a full-task failure.
- **The other eight** never passed readiness with earlier alignment. At their closest live check, height was furthest outside tolerance on six placements (0, 2, 4, 5, 9 and 11). Tool-axis error dominated on 1 and 8. The closest check minimizes the largest of horizontal error / 8 mm, absolute height error / 12 mm, axis error / 0.08 and cube drift / 8 mm. The axis criterion is strict.

The three historical E212 control placements were 0, 2 and 4, a separate set from the fresh IDs. Both alignment settings also preserved the grasp and lift on fresh placement 3, including its subsequent retreat collision.

## Retreat clearance on placement 3

| Measurement | Native E120 | E120 with retreat guard |
|---|---:|---:|
| Grasp, lift and release | Yes | Yes |
| Final cube XY error | 0.576 mm | 0.576 mm |
| Final cube height | 214.928 mm | 214.928 mm |
| Forbidden contact | Left pad against links 1 and 2 | None |
| Full task success | No | Yes |

The guard considers signed distances from the palm and both pads to four proximal arm links during retreat and settle. It activates inside 40 mm, aims for 7 mm of separation and accounts for incoming joint velocity. The first 227 commands through release produced identical physics states and task traces. Native E120 first collided 72 ms into retreat. With the guard, the arm reached its retreat waypoint in 30 commands, completed all 40 settle commands and finished 2.79 mm from the tool target. The cube had no final pad contact and met the original speed criterion.

## Scope and reproducibility

The 31 intervention episodes comprise two timing settings on 12 fresh and three historical placements, plus the retreat-only run. All use one arm. Alignment and retreat were evaluated independently. A combined-controller score and a held-out-body transfer rate remain unmeasured.

The [per-case measurements](paired_outcomes.json) include native and intervention outcomes, readiness errors, phase completion, contact pairs and final cube state. Each intervention folder stores commands, states, model XML, a trial trace, handoff decisions and the verified prefix length. The [protocol](protocol.json) records thresholds and eligibility. The [video gallery](videos/index.html) pairs each intervention with its native replay.
