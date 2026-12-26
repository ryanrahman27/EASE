# E211 · Choosing the joint-5-to-world-X estimate from the recipient's own motion

The arm completed both case 100 placements when it reduced the weight of the joint-5-to-world-X coefficient according to how independently joint 5 had moved. Fixed half scaling also completed both placements. Choosing the coefficient with the smallest recent horizontal prediction error completed only the original success. All six intervention episodes and both native controls were collision-free.

| Rule, starting at descent command 9 | Originally missed placement | Originally successful placement | Pre-close horizontal cube gaps, miss / success |
|---|---|---|---:|
| Frozen native E120 | No grasp | Placed | 33.64 / 7.30 mm |
| Choose by recent X-motion prediction error | No grasp | Placed | 40.13 / 7.30 mm |
| Scale by independent joint-5 motion | Placed | Placed | 7.73 / 7.31 mm |
| Fixed 50% scaling of native E120 | Placed | Placed | 7.72 / 7.31 mm |

Every placement success included grasp and lift. The placements are 6.28 mm apart on the same simulated six-joint arm and share calibration. These are the two fitting trajectories that motivated the test.

## What the history rule measured

For each control step, we used up to the last 32 completed approach and descent transitions to regress joint-5 travel on travel of the other five joints. The regression used a small ridge penalty and no intercept. The residual energy divided by joint-5 travel energy measures how much of joint 5's observed motion varied independently. When that fraction is small, the history provides little independent evidence about joint 5's contribution to horizontal gripper motion. We scaled the native coefficient by half plus half this fraction, so the clearance solver used between 50% and 100% of E120's value. This is a regularization rule for the solver. Independent motion is a proxy for available evidence, rather than a calibrated uncertainty estimate.

At command 9, independent motion was **3.34%** on the original miss. The rule changed the coefficient from **−0.06966 to −0.03600 m/rad**. The unchanged recovery logic activated on command 64. The gripper reached **237.88 mm** in height before closing, 7.73 mm from the cube horizontally, then grasped, lifted and placed it. On the original success, independent motion was **8.84%**. The rule used **−0.02062 m/rad** instead of −0.03790, recovery activated on command 60, and that placement remained successful.

The fixed-scale control used −0.03483 and −0.01895 m/rad at command 9. It completed both tasks and activated recovery at commands 61 and 60, respectively. Both native estimates already depend on the arm's own history. The control isolates the extra decision about how strongly to weight that estimate. On this pair, measuring independent joint motion added no placement successes beyond fixed half scaling.

## Prediction-based choice

The primary predictive rule kept a rolling score for three candidates: native E120, a bounded analytical estimate from the recipient's running history, and half the native coefficient. Each candidate predicted the world-X displacement associated with the subsequently measured joint travel. The rule chose the smallest mean squared error from the preceding eight completed transitions. The incoming command's transition was unavailable at selection time. The analytical coefficient was bounded within 0.05 m/rad of E120.

On the original miss, native E120 won at command 9 and on 62 of the 92 decisions. The analytical estimate won 28 times and half scaling won twice. Recovery never activated. Before closing the gripper was 266.02 mm high, with a horizontal cube gap of 40.13 mm. Better recent X-motion prediction alone was an insufficient criterion for correcting the full task on this placement.

## Controls and scope

Only the joint-5-to-world-X entry in the clearance metric could change, beginning at descent command 9. The raw action head, other Jacobian entries, model weights, ordinary online motion updates, fixed bias, geometry constraints, recovery, probe and task budgets used the frozen baseline code. All three rules used identical parameters on both placements. The selector derived its measurements from the recipient's executed motion. No donor trace, placement identity, future state, or outcome label was supplied to it. All three rules were specified together before the new episode outcomes were read; the earlier successful donor intervention informed the choice to test attenuation.

For each branch we checked calibration, initial estimator, exact state and action prefixes through command 8, and equality of the incoming nominal action at command 9. We matched logged joint travel and X displacement against saved simulator states and actions and replayed the selection using only preceding samples. The native comparisons are archived E209 control episodes. These findings apply to the two known fitting placements; testing the same rules on fresh placements is necessary to distinguish a broadly useful history rule from a fixed rescaling.

## Saved comparisons

- [Original miss rescued by own-history scaling](videos/failed_endpoint_excitation.mp4) · [Original success retained](videos/grasp_endpoint_excitation.mp4) · [Prediction-rule failure](videos/failed_endpoint_prediction.mp4) · [All six paired videos](videos/index.html)
- [Paired outcomes](paired_outcomes.csv) · [Detailed outcomes](outcomes.json) · [Per-command decisions](descent_steps.csv) · [Protocol](protocol.json) · [Inputs](inputs.json) · [Artifact hashes](hashes.json)
