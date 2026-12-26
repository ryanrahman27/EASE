# E214 · Why the 12 fresh placements failed

**Eleven cubes never received a finger-close command. The twelfth cube reached the target and was released there, but a subsequent arm–finger collision failed the episode.** This split occurred under native E120, unconditional own-history scaling and the frozen history gate. All comparisons use the original task scoring.

## First observable separation under native E120

For each fresh case, its control is the nearest successful E212 placement on the same simulated six-joint arm with the same home and controller condition. Commands are numbered starting at one within the indicated phase. Contact times are relative to that phase. The first motion event is a sustained difference in task-relative pose error; its onset need not be the cause of the final outcome.

| Fresh case | Successful E212 control | Pick distance (mm) | First sustained motion difference | First pad difference | Entry checks missed |
|---:|---:|---:|---|---|---|
| 0 | 4 | 71.2 | descend 2, height | close +222 ms | xy_mm, height_mm, axis |
| 1 | 0 | 56.6 | descend 9, height | close +28 ms | xy_mm, axis |
| 2 | 2 | 123.6 | approach 4, xy | close +22 ms | xy_mm, axis |
| 3 | 2 | 78.6 | approach 7, xy | close +22 ms | All passed |
| 4 | 2 | 90.1 | approach 6, xy | close +22 ms | xy_mm, height_mm, axis |
| 5 | 2 | 156.8 | approach 7, xy | close +22 ms | height_mm, axis |
| 6 | 4 | 183.5 | approach 30, xy | close +222 ms | xy_mm, height_mm, axis |
| 7 | 2 | 55.0 | approach 6, xy | close +22 ms | xy_mm, height_mm, axis |
| 8 | 4 | 76.3 | descend 3, height | descend +2454 ms | xy_mm, axis |
| 9 | 2 | 63.2 | descend 2, height | close +22 ms | xy_mm, height_mm, axis |
| 10 | 0 | 81.0 | descend 13, axis | close +28 ms | axis |
| 11 | 0 | 139.2 | approach 8, xy | close +28 ms | xy_mm, height_mm, axis |

Seven of the 12 first motion events were horizontal approach errors. Of the five first seen during descent, four were height errors and one was a gripper-axis error. Ten occurred before descent command 9, the earliest scaling decision. Native case 8 was the one pair whose pad contacts first differed during descent: its right pad touched the cube 2,454 ms into descent, while the control had no pad contact at that phase time. The other 11 pairs first differed in pad contact during close. Native case 7 also had a forbidden pad–arm contact 4 ms into descent.

## Why 11 grasps never formed

In all 11 native misses, the handoff failed the close-readiness checks and the actual finger target stayed open through the entire close phase. All 11 entered close outside the tool-axis limit. Nine also missed horizontal alignment and seven missed height. Across the allowed retries, orientation was outside tolerance on every attempt in eight cases, horizontal alignment in eight, and height in six. Counts overlap. Case 10 is the cleanest orientation example: orientation alone blocked the first check and never came within tolerance. Case 1 eventually satisfied orientation, while its horizontal error persisted. A fleeting pad touch with an open gripper is possible; the simulator requires both pads on the cube at the same 2 ms substep to score a grasp.

| Frozen condition | First in approach | First in descent | No geometry threshold crossing | Never commanded close |
|---|---:|---:|---:|---:|
| native | 7 | 5 | 0 | 11/12 |
| excitation | 8 | 4 | 0 | 11/12 |
| gate | 8 | 3 | 1 | 11/12 |

## Fresh placement 3 · cube placed physically, episode failed on retreat

Native E120 established bilateral contact, lifted and transported the cube, and lowered it over the destination. The last pad contact occurred 4 ms into release. The cube touched the table 64 ms into release. At the end of settling it was **0.576 mm** from the target center at a height of **214.928 mm**, with no finger contact and effectively zero velocity.

The only failed scoring predicate was the episode-wide forbidden-contact check. The first forbidden contact occurred on **retreat command 2, 72 ms into retreat**. The left finger pad touched two arm geometries, attached to MuJoCo bodies **link1** and **link2**. At that instant the cube was already at its final target error. The gate followed the native branch exactly. Under unconditional scaling the same contact type first occurred 48 ms into retreat; the cube ended 1.385 mm from the center. Both remained within the 25 mm placement radius. These are scored failures under the original collision rule.

![Height and horizontal placement error through release and retreat](case03_cube.png)

| Native phase end | Cube height (mm) | XY error (mm) | Bilateral contact substeps | Forbidden contact substeps |
|---|---:|---:|---:|---:|
| close | 215.31 | 61.35 | 787 | 0 |
| lift | 315.49 | 60.15 | 520 | 0 |
| transport | 314.58 | 1.90 | 300 | 0 |
| lower | 235.16 | 0.95 | 400 | 0 |
| release | 214.93 | 0.58 | 2 | 0 |
| retreat | 214.93 | 0.58 | 0 | 8 |
| settle | 214.93 | 0.58 | 0 | 0 |

## Measurement and comparison limits

The E202 detector flags 8 mm excess horizontal or cube drift error, 12 mm excess height error, or 0.08 excess tool-axis error over three consecutive matched commands. In approach, horizontal excess also requires a 0.20 excess fraction of initial horizontal gap remaining; height is omitted. Unequal phase endpoints are checked separately. The close controller itself uses different absolute thresholds: horizontal gap ≤8 mm, height error ≤12 mm, tool-axis error <0.08 and cube displacement ≤8 mm, measured relative to the applicable grasp goal. We reproduced the controller's readiness decisions at entry and on every attempted retry.

Nearest successful native controls were 55–184 mm away in the workspace and used different calibration seeds. The earliest flagged phase agreed across all three eligible native successful controls for 8/12 cases. Location and seed differences limit causal interpretation of the onset comparisons. The commanded aperture, contact events, and terminal score predicates are direct replay measurements. Alternative controls and half/double detector thresholds are recorded for every pair.

There are 36 method-by-placement comparisons. We passively replayed 30 distinct failure and control trajectories, verified the saved states and task traces exactly, and checked every 40 ms contact summary and bilateral grasp flag against 2 ms substeps. For each of the 12 gate episodes we verified the full original trajectory against its selected branch. E120 weights, online update, recovery and interaction budget remained frozen as in E213.

[All 32 videos](videos/index.html) · [Placement 3 release and retreat close-up](videos/case03_retreat.mp4) · [Per-case first divergences](first_divergences.csv) · [Readiness checks and alternative controls](comparisons.json) · [Complete score and lifted-cube timelines](lifted_cube.json) · [Protocol](protocol.json)
