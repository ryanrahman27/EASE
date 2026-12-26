# E204 · Fixed-seed placement boundaries for grasp acquisition

28/29 original pairs yielded opposite grasps at fixed calibration within 10 mm. Median final separation was 6.7 mm across 116 new midpoint rollouts.

The original same-arm matches could be far apart. For each eligible pair this experiment held the arm, home, estimator and calibration seed fixed and repeatedly tested the midpoint between a failed and a successful grasp. The controller, budgets and recovery stayed frozen. Transport goals were interpolated along with cube positions. Each refinement retains an observed failure and grasp; the pair need not delimit the only boundary on that line.

All 28 final pairs had identical measured calibration histories and initial estimators. The largest separation was 9.9 mm. Pairs without opposite outcomes at either fixed seed are recorded as unbracketed. The successful side is defined by a simultaneous two-pad grasp and may subsequently lose the object.

The original matches corresponding to these brackets first separated in {'approach': 25, 'descend': 3}. With the same seed and nearby placements, first geometry differences under the E202 detector were: descend 23, none 4, approach 1. A label of none means no threshold crossing in the four audited phases. It does not imply identical trajectories. Median horizontal gripper-to-cube gaps immediately before closing were 23.1 mm on the failed side and 6.7 mm on the grasped side. These gaps are measured to the actual cube, distinct from the controller's active grasp waypoint.

These are outcome-guided local sensitivity tests. They show where small placement changes suffice to flip the grasp under identical calibration; they cannot estimate success rates or establish a single geometric cause.

[Per-pair measurements](per_pair.csv) · [All midpoint paths and first events](paired_results.json) · [Per-arm results](per_arm.csv) · [Paired videos](videos/index.html)

## Example from arm 1850115

For E198 pair 100, the first sustained threshold crossing was in height at descent command 18 (0.72 s after descent began; dotted line). Before closing, horizontal gripper-to-cube gaps were 33.6 mm on the failure and 7.3 mm on the completed placement.

![Descent trajectories of fixed-calibration pair 100](pair_100_descent.png)
