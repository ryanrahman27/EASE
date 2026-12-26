# E208 · Tracing joint 4 during case 100 descent

## Where the issued command separated

The two fixed-calibration placements had identical joint-4 targets after clearance for descent commands 1–8 (−40 mrad). The gripper was already 2.96 mm higher on the missed placement after command 8. Joint 4's issued target therefore cannot explain the entire early height difference. Its targets first separated at command 9, at −32.52 mrad on the miss and −37.37 mrad on the successful placement.

| Stage at command 17 (mrad) | Original miss | Original success |
|---|---:|---:|
| E120 reference joint-4 increment | +40.00 | +40.00 |
| Unbounded correction proposal | +40.00 | +25.32 |
| Bounded E120 request passed to clearance | +40.00 | +39.00 |
| Diagnostic projection using only joint and actuator limits | +40.00 | +39.00 |
| Issued after full clearance projection | −8.79 | −25.87 |
| Measured joint-4 travel | −5.98 | −14.52 |
| Measured gripper descent (mm) | 0.42 | 1.99 |

The original solver succeeded on both trajectories throughout commands 1–17. The table inequalities for model geometries `link1`, `link2`, and `link3` were tight. The gripper inequalities were slack. The active rows had effectively zero direct joint-4 gradient at command 17. The solver adjusts all six joints together to preserve the tool motion predicted by E120 while satisfying the bounds. Both recovery routes were inactive during the window.

To distinguish the source of the difference, we reran the projection at each command for all eight exchanges of the full requested six-joint target, the feasible set (geometry, bias, joint position and bounds), and the E120 task-space metric. At command 17, the 17.08 mrad joint-4 gap (miss minus success) decomposed into **+26.44 mrad from the metric, −9.27 mrad from the requested target, and −0.09 mrad from the feasible set**, averaging marginal contributions over all exchange orders. Both native outputs reproduced. This identifies which inputs changed the solver output at these states. It does not establish why the estimated metric diverged or whether either metric is inaccurate.

![Joint-4 targets, measured travel, and horizontal alignment](joint4_trace.png)

## Bounded correction tests

Changes were limited to 6 mrad on joint 4 and 3 mrad per compensating joint. A privileged one-command MuJoCo preview rejected moves with insufficient extra descent, worse horizontal alignment, contact, or a failed clearance check. Accepted moves also satisfied the original linearized clearance and actuator limits. E120 weights, calibration, the online motion update, frozen bias, probe, recovery, and interaction budget matched the original controller. Paired episodes ran through final task scoring. Native baselines matched every archived simulator state exactly.

| Rule on the originally missed placement | Commands changed | Additional depth at command 17 | Change in horizontal error at command 17 |
|---|---:|---:|---:|
| Joint 4 alone | 0 | 0.000 mm | 0.000 mm |
| Joint 4 with independent horizontal compensation | 0 | 0.000 mm | 0.000 mm |
| Jointly optimize under clearance and horizontal constraints | 9 | +1.336 mm | +1.088 mm |
| Also require horizontal gain at least as large as extra descent | 9 | +0.985 mm | +0.309 mm |
| Apply the preceding rule once, at command 17 | 1 | +0.067 mm | −0.078 mm |

Positive depth means lower than the frozen baseline. Negative horizontal error means closer to the placement. The repeated rules improved next-step horizontal error relative to the native action **on the same current state**. Subsequent controller decisions took place on a different trajectory. By command 17 the original miss had accumulated more horizontal error, and by the pre-close checkpoint its cube gap had increased from 33.64 mm to 39.57 mm or 39.03 mm, respectively.

The single-command intervention starts from a verified identical prefix. On the missed placement it issued a −2 mrad joint-4 adjustment with bounded compensation. It improved both coordinates and still missed the grasp. On the originally successful placement the same rule gained 0.116 mm of descent and reduced horizontal error by 0.132 mm on command 17. These effects are small relative to the baseline's 11.81 mm height gap between placements by that command.

All five candidates used the same two outcome-selected placements. The constrained, stricter and single-command variants were added after examining the preceding variants. The simulator lookahead makes them privileged diagnostics. These episodes measure the local mechanism and the consequences on this pair. They do not estimate generalization or a change in population success rate.

Every candidate preserved the neighboring placement success, and every candidate still missed the original grasp. All twelve complete episodes were collision-free. E120 remains the baseline.

## Data and replays

- [Complete outcome table](summary.json), [all controller stages and measured motions](joint4_commands_1_17.csv), and [all eight projection exchanges per command](projection_swaps.csv)
- [Video gallery](videos/index.html) and [single-command comparison on the missed placement](videos/pulse17_failed_endpoint.mp4)
- [Protocol](protocol.json), [first amendment](constrained_amendment.json), [horizontal-progress amendment](dual_progress_amendment.json), [single-command amendment](pulse17_amendment.json), [source inputs](inputs.json), and [artifact hashes](hashes.json)

The condition directories contain complete states, scene XML, actions, trials, baseline/candidate outcomes and per-command clearance data. The clearance trace records the native solver status separately from the final candidate increments and all candidate rejection reasons. The source snapshot includes the experiment driver and report generator.
