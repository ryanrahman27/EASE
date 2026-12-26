# E202 · Where the failed grasps separate

All 29 no-grasp E120 failures had same-arm grasp controls on 8 arms. The first geometry separation preceded pad contact in both native trials for 29 pairs. The closing command stayed at zero throughout the close phase in every failure. Swapping calibration rescued 2 failed placements.

## Matching and timing

The 22 E198 and seven E199 placements never grasped under any of four tested estimator schedules. Each was paired with the nearest starting cube XY at which E120 grasped on the identical arm and panel. There were 13 distinct successful control episodes. 24/29 matched control assignments completed the entire placement. Start locations differed by median 113.8 mm (range 44.6–330.8); some distant or reused controls are weak local comparisons. All 29 failures are represented.

First detected geometry differences by phase: approach 25, descend 4. Of these, 29 met the three-consecutive-command criterion; other detections use the respective phase endpoints. Compare-task clocks start after calibration; each command lasts 40 ms. The per-case table gives the specific signal and both clocks. Absolute start-to-goal differences are controlled with a fractional progress requirement during approach. Approach completion was recorded on 19/29 failure runs and 27/29 matched controls.

Threshold sensitivity (half and double the primary margins respectively): {'approach': 25, 'descend': 4} and {'approach': 17, 'descend': 10, 'none': 2}. Applying the same detector to 31 nearest success–success comparisons on eligible arms also produced these first phases: approach 14, none 11, descend 6. An early geometry difference can be benign. Neither its first threshold crossing nor a different pad timestamp proves that the task became unrecoverable at that moment.

## Closing geometry and contact

At entry to close, median horizontal errors from the active grasp goal were 26.2 mm on failures and 3.8 mm on their controls. Median absolute height errors were 20.0 and 1.7 mm. The frozen readiness tolerances are 8 mm horizontal, 12 mm vertical, tool axis error below 0.08, and 8 mm cube drift. Violations can overlap. Counts across failures: {'xy_mm': 27, 'object_drift_mm': 2, 'axis': 17, 'height_mm': 19}.

Across the whole task, maximum simultaneous pad counts among failures: {1: 10, 0: 19}. First phase-aligned pad separation between the native trajectories: {'descend': 4, 'close': 23, 'probe': 2}. The archives count a grasp only when both pads touch the cube in the same 2 ms physics step. The gallery shows saved states at command resolution; exact contact event times are in the detailed results.

![Horizontal and vertical error at close entry](close_entry_errors.png)

Each line connects one failure to its selected same-arm control. Green bands mark the corresponding geometric tolerances. Controls can repeat.

## Same-placement calibration intervention

Across 100 distinct replays, 42 native trials reproduced archived states and traces exactly. 100/100 reproduced the calibration donor's full measured history. Each pair crosses placement and calibration seed in both directions. On failure XY with the successful seed, 2/29 grasped and 1/29 completed pick-and-place. On control XY with the failure seed, 18/29 still grasped. Both native grasp outcomes followed XY across seeds for 17/29 pairs. This tests two seeds per placement, including their effects on both physical state and estimator. It does not establish a seed-independent reachability boundary.

The privileged static feasibility check found a collision-free grasp-ready pose for all 29 failure placements. A joint interpolation from the original descent-entry posture also passed a sampled collision test on 20. These are geometric witnesses; the dynamic comparison tests whether the robot can follow a candidate posture during the episode. [Pose feasibility and saved configurations](pose_feasibility/report.md)

The detailed file includes every crossed outcome, earliest relative geometry separation when identical-XY outcomes flip, failed readiness criteria, first and first bilateral pad events, sensitivity to geometry thresholds and alternative same-arm controls.

[Per-case CSV](per_case.csv) · [Per-arm CSV](per_arm.csv) · [Detailed cases and contact times](paired_results.json) · [Success–success comparison](success_pair_check.json) · [All 29 matched replay videos](videos/index.html)
