# E189 | Which calibration component changes the outcome at placement 142?

A single-component swap reversed the winner in 0 of the six primary comparisons. A reversal requires that the former winner fails and the former loser succeeds.

Each comparison fixes the cube, target, six-joint arm, post-calibration joint positions and velocities. The baseline runs online E120 throughout. Its paired branch runs the same E120 approach, then switches permanently to the analytical estimator after three completed descent commands. The receiving arm executes its usual 32 calibration probes. A separate scratch simulation reconstructs the alternative calibration. All model weights, phase budgets, gripper protections and bounded recovery are inherited from E188.

## Single-component interventions

| Recipient calibration | Replaced with other calibration | Online E120 | Analytical switch | Peak drift, E120 / switch (mm) | Winner |
|---:|---|---|---|---:|---|
| 47 | none | Failure | Success | 0.95 / 0.00 | Analytical switch |
| 47 | history | Failure | Success | 0.95 / 0.00 | Analytical switch |
| 47 | motion | Failure | Failure | 37.17 / 0.00 | Both fail |
| 47 | bias | Failure | Success | 0.00 / 0.00 | Analytical switch |
| 142 | none | Success | Failure | 0.00 / 45.67 | E120 |
| 142 | history | Success | Failure | 0.00 / 45.67 | E120 |
| 142 | motion | Success | Success | 9.88 / 0.00 | Both succeed |
| 142 | bias | Success | Success | 0.00 / 0.00 | Both succeed |

## What was exchanged

- **History** is the ordered buffer of the last 32 observed joint and tool-motion increments. Both motion matrices and the joint bias stayed at the recipient values in the history-only condition.
- **Motion estimate** is the calibration Gram matrix of joint increments and their cross-products with measured tool changes. E120 maps these statistics through its frozen networks. The analytical estimator solves for its motion map from the same statistics. Subsequent online updates proceed normally.
- **Joint bias** is the six-component estimate of the difference between commanded and measured joint motion. The controller carries this value through the episode. It enters joint commands, the probe routine and the existing protection calculations.

Changing just the rolling buffer gave exactly identical simulator state sequences, task traces and controller logs in 16/16 comparisons matched on physical state, motion matrices, bias and branch. The first explicit history rebuild occurred after 113–245 post-calibration steps. It contained at most 0 of the original 32 calibration entries. Calibration already contributes to the motion matrices and bias independently of that buffer.

## Reciprocal contrasts and interactions

At each fixed physical state the experiment also tests every source combination. Adjacent cells below change exactly one component; all other sources stay fixed. Exact reproduction of all four corresponding E188 native and full-memory control pairs was verified, including every state and controller log. This deterministic diagnostic measures sufficiency on one selected placement and two calibration histories.

| Physical | History source | Motion source | Bias source | Online E120 | Analytical switch | Peak drift, E120 / switch (mm) |
|---:|---:|---:|---:|---|---|---:|
| 47 | 47 | 47 | 47 | Failure | Success | 0.95 / 0.00 |
| 47 | 47 | 47 | 142 | Failure | Success | 0.00 / 0.00 |
| 47 | 47 | 142 | 47 | Failure | Failure | 37.17 / 0.00 |
| 47 | 47 | 142 | 142 | Success | Failure | 0.00 / 6.78 |
| 47 | 142 | 47 | 47 | Failure | Success | 0.95 / 0.00 |
| 47 | 142 | 47 | 142 | Failure | Success | 0.00 / 0.00 |
| 47 | 142 | 142 | 47 | Failure | Failure | 37.17 / 0.00 |
| 47 | 142 | 142 | 142 | Success | Failure | 0.00 / 6.78 |
| 142 | 47 | 47 | 47 | Failure | Success | 34.06 / 0.00 |
| 142 | 47 | 47 | 142 | Success | Success | 9.88 / 0.00 |
| 142 | 47 | 142 | 47 | Success | Success | 0.00 / 0.00 |
| 142 | 47 | 142 | 142 | Success | Failure | 0.00 / 45.67 |
| 142 | 142 | 47 | 47 | Failure | Success | 34.06 / 0.00 |
| 142 | 142 | 47 | 142 | Success | Success | 9.88 / 0.00 |
| 142 | 142 | 142 | 47 | Success | Success | 0.00 / 0.00 |
| 142 | 142 | 142 | 142 | Success | Failure | 0.00 / 45.67 |

## Why the individual branch outcomes changed

From physical state 47, retaining the native history and swapping both motion and bias changed the winning outcome from Analytical switch to E120.
From physical state 142, retaining the native history and swapping both motion and bias changed the winning outcome from E120 to Analytical switch.

| Physical state | Swap | First switch-branch pad contact | Switch-branch recovery route | Switch branch grasped / lifted |
|---:|---|---|---|---|
| 47 | none | close, action 262 | Started at action 73 | True / True |
| 47 | bias | close, action 263 | Started at action 74 | True / True |
| 47 | motion | close, action 150 | No route used | False / False |
| 47 | motion + bias | descend, action 75 | No route used | False / False |
| 142 | none | descend, action 66 | initial_robot_object_contact | False / False |
| 142 | bias | close, action 268 | Started at action 79 | True / True |
| 142 | motion | close, action 263 | Started at action 74 | True / True |
| 142 | motion + bias | close, action 262 | Started at action 73 | True / True |

On native physical state 142, the analytical branch landed its first pad contact during descent and the recovery planner rejected the existing contact. Changing either the motion statistics or the bias moved first contact into closing after an available recovery route, allowing the analytical branch to succeed. On state 47 with only the motion swap, the analytical branch preserved the cube through descent but never secured and lifted it. Avoiding a push and completing a placement are distinct outcomes here.

Peak drift is the largest horizontal cube displacement before closing, sampled every 40 ms. The per-condition event files record first pad contact and native drift at 2 ms resolution. All video pairs replay executed states and verify the gripper and object positions against the recorded trajectory.

[Success and failure video gallery](videos/index.html) · [Outcomes, command differences and contact events](results.json) · [History trajectory comparisons](history_equivalence.json)
