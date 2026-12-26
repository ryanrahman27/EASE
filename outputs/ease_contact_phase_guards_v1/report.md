# E217 · Pad clearance during grasp and arm clearance during release

This paired experiment uses the same six-joint fitting arm (1850115), placements and calibration seeds as E216. Every run keeps E120, its calibrated bias, the recovery controller, readiness decisions and phase budgets fixed in the implementation. Online history continues to update from executed commands. All added checks use privileged simulation geometry.

## Target placements

| Placement | Intervention | Forbidden command intervals, before → after | Cube XY error, before → after | Grasp / lift / released after | Full success, before → after |
|---|---|---|---:|---|---|
| 2 | Pad/table preview | close 40, lift 5 → none | 11.44 → 6.62 mm | yes / yes / yes | no → yes |
| 5 | Pad/table preview | lift 22 → none | 1.27 → 4.16 mm | yes / yes / yes | no → yes |
| 7 | Release self-clearance | release 3, calibration 4 → calibration 4 | 4.38 → 4.38 mm | yes / yes / yes | no → no |

**Placements 2 and 5 became full successes.** The pad guard eliminated all forbidden contacts while preserving the grasp, lift and on-target release. **Placement 7 completed all post-calibration phases without forbidden contact.** The whole-episode failure is explained by four unchanged calibration commands where links 1 and 2 hit the table. E216's earlier analysis overlooked these contacts because its contact breakdown began at approach.

Contact counts are 40 ms command intervals containing at least one forbidden contact. Calibration contacts carry forward into the strict episode score. Success also requires a bilateral grasp and lift, final XY error under 25 mm, cube height within 5 mm of 215 mm, final speed below the original threshold and release from both pads.

The pad intervention starts from sustained descent-height correction. It previews the full close or lift servo interval with the commanded aperture, and tries increasingly conservative pad margins only if nominal clearance is at risk. The release intervention starts from descent self-clearance and adds the same pad/palm-to-link barrier while the gripper opens. These are independently evaluated branches.

## Six previous successes

| Control placement | Pad parent → intervention | Release parent → intervention |
|---|---|---|
| Fresh 3 | pass → pass | pass → pass |
| Fresh 6 | pass → pass | pass → pass |
| Fresh 10 | pass → pass | pass → pass |
| Old 0 | pass → pass | pass → pass |
| Old 2 | pass → pass | pass → pass |
| Old 4 | pass → pass | pass → pass |

Fresh and historical IDs refer to distinct E213 and E212 placements respectively. Each replay matched its E216 parent in calibration, initial estimator, commands, states and task trace up to its first changed command. The final score was independently reconstructed from the saved state, episode grasp/lift flags and contact history. Results measure these known placements on one simulated arm.

[Protocol](protocol.json) · [Paired measurements](paired_outcomes.json) · [Success and failure replays](videos/index.html)
