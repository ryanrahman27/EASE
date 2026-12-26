# E210 · A single motion estimate reverses both case 100 outcomes

The originally missed placement completed the grasp, lift and placement when its clearance solver used the successful placement's estimate of how joint 5 moves the gripper along world X. On the originally successful placement, the reverse swap lost the grasp. Both native controls and both primary swap episodes were collision-free.

## Full episodes

| Placement and condition | Joint 4 issued on descent command 9 | First recovery-route command | Height before close | Horizontal cube gap before close | Outcome |
|---|---:|---:|---:|---:|---|
| Original miss, native E120 | −32.52 mrad | None | 271.26 mm | 33.64 mm | No grasp |
| Original miss, success value supplied | −38.27 mrad | 60 | 237.88 mm | 7.73 mm | Grasped, lifted, placed |
| Original success, native E120 | −37.37 mrad | 60 | 238.28 mm | 7.30 mm | Grasped, lifted, placed |
| Original success, miss value supplied | −27.45 mrad | 100 | 279.92 mm | 7.24 mm | No grasp |

The pre-close measurements are taken immediately before the first close command, after the probe. They are gripper-center heights in the world frame and horizontal distances to the actual cube. The descent target height is 240 mm. The small horizontal gap on the reverse-swap miss masks a **39.92 mm height error**. Neither finger pad touched the cube during that close phase.

On the rescued placement, the gripper had descended **5.32 mm farther** by command 17, while its horizontal error to the starting placement was **8.62 mm larger** than native E120. The frozen recovery route activated on command 60. By closing, the horizontal cube gap had fallen to 7.73 mm and the gripper reached bilateral contact. On the reverse swap, the gripper was **8.12 mm higher** by command 17 and recovery started **40 commands later**. These are consequences of the complete swap intervention. The independent contribution of recovery timing was not tested.

![Gripper height and horizontal cube gap for each placement](descent_trajectories.png)

## Intervention and verification

The two positions are 6.28 mm apart on the same six-joint fitting arm with the same calibration. Starting at descent command 9, each eligible clearance solve took one scalar from the opposite **archived native** trajectory at the same descent command. Only the world-X row and joint-5 column entry in the recipient's reference Jacobian was replaced. The solver rebuilt its task-motion metric from this matrix. The E120 model weights, recipient's normal online history updates and frozen bias, requested-action calculation, clearance constraints, recovery rules, probes, time budgets, and success scoring all used the existing code. Recovery could activate at different times as the state evolved.

The native controls are the E209 state-verified replays. Each intervention matched the native calibration, initial estimate, states, commands and task trace through descent command 8. The incoming E120 action at command 9 also matched. The actual first changes to the issued joint-4 command were **−5.7515 mrad** on the original miss and **+9.9225 mrad** on the original success. Both matched the independent offline predictions from E209. We checked each supplied scalar against its donor record and verified that the executed command agreed with the solver output.

The rescued placement used matched donor entries for all 262 remaining descent commands (9–270). The modified metric changed at least one issued joint target on 70 of them, relative to the native solver on the same evolving state. The reverse direction used all 92 available donor entries (9–100), of which 91 changed an issued joint target. None of the primary solves used a fallback.

## Donor exhaustion and interpretation

In the reverse direction the donor's native descent lasted 100 commands while the recipient descended for 300. The primary test resumed the recipient's own estimate after command 100. A separate complete episode held the last donor value through command 300 and reproduced the primary trajectory through command 100 exactly. It also missed the grasp without a collision. Before closing, the gripper was 286.71 mm high and 6.88 mm from the cube horizontally.

The bidirectional reversal shows that this one estimate in the clearance solver can determine the full-task outcome for these two fitting placements, with E120 and recovery frozen. Each condition still placed one of the two cubes. The donor series uses a known counterpart trajectory; it is a diagnostic input and the experiment does not establish a deployable correction or a transfer success rate.

## Saved artifacts

- [Side-by-side rescue video](videos/failed_endpoint_matched.mp4), [reverse-swap failure](videos/grasp_endpoint_matched.mp4), [hold-last check](videos/grasp_endpoint_hold_last.mp4), and [video gallery](videos/index.html)
- [Episode outcomes](outcomes.json), [per-command descent measurements](descent_steps.csv), [protocol](protocol.json), [source-input hashes](inputs.json), and [artifact hashes](hashes.json)
- Each intervention directory includes the complete states, simulator scene, actions, task trace and a record of the native and substituted projection on every eligible descent step.
