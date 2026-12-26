# EASE grasp investigation · E202 through E206

These studies use frozen E120 and original bounded recovery as the reference. The 168 original development-panel placements are reused for the controller comparisons. Calibration crossovers and midpoint simulations are targeted diagnostics and should not be pooled into a task-success rate.

## Where the trajectories first separate

Across all 29 original no-grasp failures, geometry separated before either native trial made pad contact. The matched success was a median 113.8 mm away. At closing, E120 issued a positive aperture command for every matched successful grasp and none of the failures. Median horizontal grasp-goal error reached 26.2 mm for failures and 3.8 mm for their controls. A calibration swap recovered 2 of the 29 grasps.

The fixed-seed follow-up located 28 nearby opposite-outcome pairs, median 6.7 mm apart. The primary detector first separated them during descent in 23, during approach in 1, and found no threshold crossing in 4. This comparison gives stronger evidence about timing because starting geometry is nearby and the measured calibration is identical. The detector localizes measured differences and does not identify a unique irreversible step.

[Original pair measurements](per_case.csv) · [Calibrations and 2 ms contact events](paired_results.json) · [Reachability witnesses](pose_feasibility/report.md) · [Fixed-seed descent example](../ease_grasp_boundary_v1/pair_100_descent.png)

## What changed full-task success?

| Frozen recovery in every condition | E198 (104 starts) | E199 (64 starts) | Rescues / losses vs E120 | Original 29 regained grasp / task |
|---|---:|---:|---:|---:|
| E120 reference | 72 | 49 | — | 0 / 0 |
| 30 mm lower approach | 68 | 45 | 3 / 11 | 2 / 0 |
| Privileged posture at command 49 | 72 | 49 | 0 / 0 | 0 / 0 |
| Privileged posture at command 1 | 72 | 48 | 7 / 8 | 0 / 0 |

Original collision episode counts were 17 and 5. The earlier posture-guidance condition issued commands on 131/168 placements compared with 1 for the late condition. This intervention uses exact simulator geometry and the pre-intervention state to supply a joint waypoint outside the learned estimator. All frozen protection, recovery, command cap and time budget checks still apply. No E120 weights were trained or replaced.

Passing the predeclared test requires increased completion on both panels with no collision increase on either. None of the options met that criterion. The original E120 remains the task baseline.

## Reports and replays

| Study | Technical record | Saved replays |
|---|---|---:|
| E202 | [Report](./report.md) · [Per-arm results](./per_arm.csv) | [29 videos](./videos/index.html) |
| E203 | [Report](../ease_lower_approach_v1/report.md) · [Per-arm results](../ease_lower_approach_v1/per_arm.csv) | [21 videos](../ease_lower_approach_v1/videos/index.html) |
| E204 | [Report](../ease_grasp_boundary_v1/report.md) · [Per-arm results](../ease_grasp_boundary_v1/per_arm.csv) | [28 videos](../ease_grasp_boundary_v1/videos/index.html) |
| E205 | [Report](../ease_stall_pose_guidance_v1/report.md) · [Per-arm results](../ease_stall_pose_guidance_v1/per_arm.csv) | [5 videos](../ease_stall_pose_guidance_v1/videos/index.html) |
| E206 | [Report](../ease_entry_pose_guidance_v1/report.md) · [Per-arm results](../ease_entry_pose_guidance_v1/per_arm.csv) | [19 videos](../ease_entry_pose_guidance_v1/videos/index.html) |
