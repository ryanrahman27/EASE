# E192 · Can the gripper’s approach predict a cube push?

A pre-contact gripper score ranked later analytical pushes with AUROC near 0.65 in both fitting cohorts. It was less consistent at identifying pushes introduced by switching, particularly among placements on the same arm. E120 remains the baseline.

## Design

We retrospectively scored paired, complete pick-and-place trajectories from the existing frozen-controller archives. Both branches shared every recorded observation through three completed descent commands. One continued with E120 and one switched permanently to the analytical estimator. All protections, recovery, release and interaction budgets were identical. No controller was retrained.

Of 672 placements, 657 had a contact-free task prefix and a stationary cube at the decision. The screen removed 10 E185 and 5 E187 placements. Each command records the union of pad contacts and other prohibited contacts over its twenty physics ticks. Stationarity uses a 1e-6 mm tolerance on the recorded pre-switch horizontal drift. These filters define the evaluation population.

The position model uses signed offsets from the commanded grasp center, horizontal distance, offsets in the gripper’s horizontal closing frame and tilt. The motion model adds average tool velocity over 120 ms, final 40 ms velocity, approach speed and a constant-velocity estimate of lateral offset near grasp height, capped at 160 ms. The gripper’s measured pose was reconstructed from saved joint state and the simulator’s kinematics. The pick goal was supplied. Object motion and contacts supplied eligibility and outcome labels only.

Each logistic classifier used the same fixed penalty, with feature standardization learned on other E185 arms. Historical features and candidate actions from E186 were refit on the new push targets using the same folds. Each of the 16 E185 bodies was excluded in its entirety from its own model. Each later E187 placement was scored by the corresponding E185 model excluding its arm. The three E187 arms were chosen in earlier work for difficult switch decisions and include neighborhoods of prior failures. These are reused fitting data.

## Prediction

A push means that horizontal cube displacement exceeded 1 mm at a 40 ms sample before closing. An added push means that only the analytical branch crossed that threshold. Those two targets have separately fitted classifiers. AUROC gives half credit for ties. Average precision (AP) is reported against the event frequency. The within-arm AUROC averages only arms with both outcomes, weighting each arm equally.

| Cohort | Endpoint | Input | Events / cases | AUROC | AP | Mean within-arm AUROC |
|---|---|---|---:|---:|---:|---:|
| E185 | analytical push | event rate | 78 / 374 | 0.128 | 0.137 | 0.500 |
| E185 | analytical push | prior history | 78 / 374 | 0.587 | 0.273 | 0.499 |
| E185 | analytical push | prior actions | 78 / 374 | 0.668 | 0.301 | 0.548 |
| E185 | analytical push | position | 78 / 374 | 0.595 | 0.255 | 0.616 |
| E185 | analytical push | position motion | 78 / 374 | 0.649 | 0.306 | 0.576 |
| E185 | added push | event rate | 34 / 374 | 0.089 | 0.059 | 0.500 |
| E185 | added push | prior history | 34 / 374 | 0.748 | 0.210 | 0.633 |
| E185 | added push | prior actions | 34 / 374 | 0.779 | 0.229 | 0.633 |
| E185 | added push | position | 34 / 374 | 0.679 | 0.140 | 0.510 |
| E185 | added push | position motion | 34 / 374 | 0.747 | 0.202 | 0.487 |
| E187 | analytical push | event rate | 119 / 283 | 0.413 | 0.386 | 0.500 |
| E187 | analytical push | prior history | 119 / 283 | 0.672 | 0.551 | 0.637 |
| E187 | analytical push | prior actions | 119 / 283 | 0.682 | 0.550 | 0.649 |
| E187 | analytical push | position | 119 / 283 | 0.655 | 0.539 | 0.595 |
| E187 | analytical push | position motion | 119 / 283 | 0.650 | 0.533 | 0.606 |
| E187 | added push | event rate | 44 / 283 | 0.287 | 0.130 | 0.500 |
| E187 | added push | prior history | 44 / 283 | 0.665 | 0.247 | 0.611 |
| E187 | added push | prior actions | 44 / 283 | 0.635 | 0.222 | 0.492 |
| E187 | added push | position | 44 / 283 | 0.606 | 0.237 | 0.497 |
| E187 | added push | position motion | 44 / 283 | 0.587 | 0.223 | 0.440 |

The E185 95% arm-bootstrap interval for gripper position and motion AUROC was 0.491 to 0.783. Its paired AUROC difference from position alone had interval -0.006 to 0.114, and from the earlier candidate-action inputs -0.109 to 0.088. These intervals resample arms with predictions fixed. A training event-rate score is constant within each fold. Leaving a high-risk arm out lowers its training event rate, which can invert the pooled ordering for this comparator.

![Ranking within each fitting arm](within_arm.png)

## Can a warning improve pick and place?

For the primary score we flagged the highest-risk quarter of each training fold, using that fold’s numerical threshold at evaluation. The resulting rule kept E120 for a warning and switched otherwise. The table uses actual paired rollout outcomes on the same eligible placements. The number of test warnings varies with the test distribution.

| Cohort | Decision | Switches | Completions | Pushes | Pushes added over E120 | Task gains / losses vs E120 | Collision episodes |
|---|---|---:|---:|---:|---:|---:|---:|
| E185 | E120 | 0 | 239 | 67 | 0 | 0 / 0 | 40 |
| E185 | always | 374 | 232 | 78 | 34 | 11 / 18 | 43 |
| E185 | risk veto | 279 | 233 | 65 | 12 | 6 / 12 | 42 |
| E187 | E120 | 0 | 159 | 123 | 0 | 0 / 0 | 30 |
| E187 | always | 283 | 160 | 119 | 44 | 42 / 41 | 37 |
| E187 | risk veto | 158 | 165 | 119 | 17 | 22 / 16 | 26 |

E185 produced 42 correct warnings, 53 false alarms and 36 missed pushes. The warning can avoid an analytical push while E120 itself can still push the cube.

E187 produced 71 correct warnings, 54 false alarms and 48 missed pushes. The warning can avoid an analytical push while E120 itself can still push the cube.

## Sensitivity to larger pushes and the motivating placement

As a follow-up, we evaluated the same primary risk scores against an 8 mm pre-close peak. This is the drift magnitude used in grasp readiness. A peak can subside before the controller checks the gripper at close entry.

- E185 had 67 larger pushes in 374 eligible pairs. AUROC was 0.615 and AP was 0.248.
- E187 had 92 larger pushes in 283 eligible pairs. AUROC was 0.608 and AP was 0.393.

The eight E191 conditions below are a descriptive check on the known placement that motivated this experiment. They share a single arm and placement. One native condition duplicates an E185 trajectory. They contribute no additional cases to the cohort totals. Scores come from the model that excluded that arm.

| Calibration start | Swapped | Risk score | Warning | Analytical peak drift | Analytical completion |
|---:|---|---:|---|---:|---|
| 1902 | bias | 0.293 | no | 0.00 mm | success |
| 1902 | both | 0.317 | yes | 22.58 mm | failure |
| 1902 | motion | 0.282 | no | 4.01 mm | success |
| 1902 | native | 0.282 | no | 0.00 mm | success |
| 208 | bias | 0.250 | no | 0.00 mm | success |
| 208 | both | 0.220 | no | 0.00 mm | success |
| 208 | motion | 0.228 | no | 0.00 mm | success |
| 208 | native | 0.250 | no | 0.06 mm | success |

On placement 208, the score warned only for the combined swap on start 1902, where the analytical branch pushed the cube 22.6 mm and failed. The motion-only swap also caused a push under the primary definition (4.0 mm), which the score missed. Both controllers nevertheless completed that task. This distinction matters when using a push warning to make a task decision.

Across the three later arms, within-arm AUROC for analytical pushes was 0.444, 0.559 and 0.814. For the separately fitted added-push model the mean within-arm AUROC was 0.440. The single favorable warning on placement 208 therefore provides insufficient evidence to promote a switching rule.

## Artifacts

The 11 synchronized videos show correct warnings, missed pushes, false alarms, rescues and lost task successes. The renderer checked the complete shared state prefix, verified displayed gripper and cube positions against recorded trajectories and decoded each output to verify the frame count.

[Videos](videos/index.html) · [Fold predictions](predictions.json) · [Per-arm metrics and paired outcomes](summary.json) · [Sensitivity checks](sensitivity.json) · [Protocol](protocol.json)
