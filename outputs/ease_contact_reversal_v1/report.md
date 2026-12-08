# E188 | Why the analytical switch rescues placement 47 and pushes the cube on 142

**The original cases differed in calibration as well as cube position.** On the same six-joint arm, switching won at both locations with calibration 47 and lost at both with calibration 142. At a fixed cube location, exchanging just the estimator memory reversed the winner even when the arm's post-calibration physical state stayed identical. In the original successful branches the frozen recovery found a route before robot–cube contact. On the failed analytical branch the left pad pushed the cube before planning began.

## Four original trajectories

The E187 baseline was online E120. The alternative switched permanently to the online analytical estimator after three completed descent commands. All four original trajectories matched the archived trial, calibration, controller log and every saved joint position and velocity exactly. Contact instrumentation read the native MuJoCo solve for every 2 ms substep, 20 per command. Action numbers are zero-based after calibration; substeps run from 1 to 20. Contact means a robot geom loading the cube above 0.00000001 N normal force, excluding table support. Cube movement means horizontal drift above 0.000001 mm. Pre-close peak drift below uses the E187 40 ms endpoint convention.

| Original placement and controller | First loaded pad contact | First contact time after switch point | Planner | Peak pre-close drift | Outcome |
|---|---|---:|---|---:|---|
| 47, E120 | left pad, descend, action 88, substep 5 | 2.850 s | No request | 4.36 mm | Failure |
| 47, switch | right pad, close, action 262, substep 12 | 9.824 s | Action 73, route found | 0.00 mm | Success |
| 142, E120 | right pad, close, action 273, substep 13 | 10.226 s | Action 82, route found | 0.00 mm | Success |
| 142, switch | left pad, descend, action 66, substep 6 | 1.932 s | Action 74, cube already touching pad | 45.67 mm | Failure |

**Placement 47.** The two runs shared every state through the start of action 17. The protected commands first differed by 0.05594 rad in Euclidean norm, opening a 0.99 mm tool-position gap after one command and exceeding 5 mm by action 27. On the switched descent, a late stall triggered the object-clear route at action 73. At close entry the tool was 1.85 mm off target laterally. The right pad first loaded the cube during closing and both pads were loaded 6 ms later. E120 approached the cube with the open left pad instead. It first contacted the cube and moved it at action 88, substep 5. E120 reached close 20.44 mm off target, the readiness check never accepted a grasp, and lift was aborted.

**Placement 142.** Action 18 first separated the commands by 0.01573 rad, producing a 1.32 mm tool gap after one command and more than 5 mm by action 21. The switched trajectory's open left pad caught the upper edge at action 66, substep 6. The contact point was approximately (−10.37, −15.00, +15.00) mm from the center of the 30 mm cube. The cube moved in that same substep and crossed 1 mm by action 67, substep 20. At action 74, 308 ms after first contact, the frozen late-stall planner returned `initial_robot_object_contact`. The readiness check never accepted closing. E120 reached the planner at action 82 with the cube clear, followed the route, and reached close with 0.23 mm of lateral error. Bilateral contact followed its first closing contact by 2 ms.

![Lateral approach and pre-close cube motion on the two original placements](motion_and_contact.png)

The curves stop at close entry for each branch. A dot on the upper panel marks a successful route request. A cross marks a rejected request. The vertical dotted line below marks first loaded pad contact on the failing descent.

## Where the two placements already differed

The home configuration and physical arm parameters matched. Cube starts differed by 0.491 mm. Case-indexed calibration selected different 32-command sequences. The first probe commands differed by 0.02045 rad and their first resulting tool positions differed by 0.667 mm. By the end of calibration the tools were 2.866 mm apart. The first post-calibration approach commands already differed. Placement 47 entered descent at action 14; placement 142 at action 15. Aligning by the decision, the two switched runs first differed in contact at action 65 on 47 versus 66 on 142, substep 6: only 142 had left-pad contact. Full same-clock and decision-aligned comparisons are in [the motion contrasts](contrasts.json).

## Crossed placement and calibration

Changing the physical cube location also changed its intended pick/placement coordinates, preserving the same 60 mm transport offset. For each common calibration ID, both XY conditions produced exactly the same calibration record, initial estimator and post-calibration joint position. The last two rows below are a separate, post hoc diagnostic at XY 142. In those rows the receiving arm performs its ordinary 32 probes; immediately afterward its measured Gram/cross matrices, joint bias and 32-transition history are replaced by the donor's verified calibration memory. A separate scratch simulation reconstructed the donor history. These mixed states are diagnostic interventions. All main-task controller weights, route/recovery logic, protections and interaction budgets stayed fixed.

| Placement | Calibration-end physical state | Estimator memory | Online E120 outcome / drift | Analytical switch outcome / drift |
|---:|---:|---:|---|---|
| 47 | 47 | 47 | Failure / 4.36 mm | Success / 0.00 mm |
| 142 | 142 | 142 | Success / 0.00 mm | Failure / 45.67 mm |
| 47 | 142 | 142 | Success / 0.00 mm | Failure / 36.33 mm |
| 142 | 47 | 47 | Failure / 0.95 mm | Success / 0.00 mm |
| 142 | 47 | 142 | Success / 0.00 mm | Failure / 6.78 mm |
| 142 | 142 | 47 | Failure / 34.06 mm | Success / 0.00 mm |

The winner followed estimator memory in all four physical-state/memory combinations at XY 142. Physical state and location also affected push magnitude. The intervention changed the initial history, estimated motion and bias together. Which component drives the effect remains open. Both alternatives still use online E120 through approach and the first three descent commands, so these replays attribute the effect to the closed-loop trajectory rather than to one isolated joint command. These are two selected fitting cases from one simulated arm.

An initial implementation of the memory transplant targeted an inactive evaluator. Its initial-estimator check failed. Those runs are marked `excluded_noop_*` and excluded from all results and videos. The corrected runs passed exact donor-estimator, calibration-record and recipient physical-state checks.

[Synchronized success and failure videos](videos/index.html) · [Substep event summaries](all_events.json) · [Calibration comparisons](calibration_comparison.json) · [Paired and crossed outcomes](summary.json)
