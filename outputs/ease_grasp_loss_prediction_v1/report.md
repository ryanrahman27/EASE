# E193 · Predicting when switching loses an E120 grasp

Combining the measured gripper trajectory with both protected candidate joint commands reduced grasp-loss ranking accuracy relative to gripper measurements alone on both fitting cohorts. The combined warning preserved some grasps and also blocked some successful analytical rescues. E120 remains the baseline.

## Matched comparison

We reused 657 existing six-joint fitting placements with a contact-free approach. E120 was common to both branches for three completed descent commands. At the decision, one branch continued E120 and the other permanently switched to the analytical estimator. The recovery controller, protections, interaction budgets and release fix were frozen. The 15 placements already excluded by E192 stayed outside this evaluation.

The primary event required E120 to finish the entire pick-and-place while the switched arm never lifted the cube with both pads above 0.275 m. This definition includes failures to acquire a two-pad grasp and failures to convert two-pad contact into a lift. A switched branch that lifted the cube and failed later belongs to a separate category. We also scored the same predictions on the broader definition in which E120 only needs to lift.

| Cohort | Eligible placements | E120 completions | Lost grasp | Never had two-pad contact | Contact without lift | Lost task after lift |
|---|---:|---:|---:|---:|---:|---:|
| E185 | 374 | 239 | 11 | 9 | 2 | 7 |
| E187 | 283 | 159 | 39 | 39 | 0 | 2 |

## Held-arm prediction

The gripper model used pre-switch position, tilt and motion over the last 120 ms. The action model used the two proposed six-joint commands and eight descriptors of their differences, projection and predicted endpoint effects. The combined model concatenated these inputs. The earlier history/action comparator uses the E186 representation. Candidate commands include the existing geometry-based protections. Post-switch contact, cube motion and task success were used only for labeling or evaluation.

Each logistic fit used the same fixed L2 penalty and standardized features on E185 training arms only. Each of the 16 fitting arms was held out in turn. E187 collected later placements enriched for difficult switch decisions on three of those arms. Their entire bodies were excluded from their respective E185 fits. Training folds, coefficients and all held-arm scores are archived.

| Inputs | E185 AUROC | E187 AUROC | E185 average precision | E187 average precision | E185 / E187 mean within-arm AUROC |
|---|---:|---:|---:|---:|---:|
| Gripper pose and motion | 0.696 | 0.662 | 0.063 | 0.301 | 0.599 / 0.468 |
| Candidate actions | 0.407 | 0.571 | 0.026 | 0.163 | 0.417 / 0.504 |
| Gripper and candidate actions | 0.566 | 0.631 | 0.039 | 0.261 | 0.524 / 0.462 |
| Earlier history and action summaries | 0.694 | 0.658 | 0.051 | 0.254 | 0.561 / 0.563 |

Loss prevalence was 2.9% in E185 and 13.8% in E187. Only five of the 16 broader-panel arms supplied a positive event. Mean within-arm AUROC uses arms with both classes. The combined E185 AUROC had a 95% arm-bootstrap interval of 0.423 to 0.752. Its paired difference from gripper alone was bounded by -0.222 to 0.091. Intervals resample arms with predictions fixed and omit draws containing a single outcome class.

On the subset where E120 completed the task, the combined score had AUROC 0.611 and 0.612. When the broader label counted any E120 lift that switching lost, AUROC was 0.563 and 0.629. These checks use the primary classifier without refitting.

## Action representation sensitivity

After the primary comparison we removed the twelve raw joint-command coordinates and repeated the fits. A second variant included the earlier motion-estimator history channels. This was an exploratory comparison on the same outcomes.

| Inputs | E185 AUROC | E187 AUROC | E185 average precision | E187 average precision | E185 / E187 mean within-arm AUROC |
|---|---:|---:|---:|---:|---:|
| Gripper and action summaries | 0.671 | 0.633 | 0.057 | 0.272 | 0.574 / 0.474 |
| Gripper, history and action summaries | 0.735 | 0.660 | 0.065 | 0.287 | 0.633 / 0.524 |

Removing the raw commands raised broader-panel AUROC. Adding history reached 0.735 there and 0.660 on the later placements. Gripper alone reached 0.662 on those later placements.

## Actual task outcomes at the warning threshold

Each model warned at its training-score 75th percentile. The decision rule retained E120 for warnings and switched elsewhere. Counts below use the two archived continuations for each placement. A foregone rescue is a task the analytical branch would have completed and E120 failed.

| Cohort | Rule | Switches | Completions | Grasp losses prevented / missed | False alarms | Foregone rescues | Task gains / losses vs E120 | Collisions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E185 | E120 throughout | 0 | 239 | — | — | — | 0 / 0 | 40 |
| E185 | Always switch | 374 | 232 | — | — | — | 11 / 18 | 43 |
| E185 | Gripper pose and motion | 282 | 236 | 7 / 4 | 85 | 4 | 7 / 10 | 43 |
| E185 | Candidate actions | 288 | 237 | 2 / 9 | 84 | 0 | 11 / 13 | 39 |
| E185 | Gripper and candidate actions | 288 | 235 | 4 / 7 | 82 | 2 | 9 / 13 | 39 |
| E187 | E120 throughout | 0 | 159 | — | — | — | 0 / 0 | 30 |
| E187 | Always switch | 283 | 160 | — | — | — | 42 / 41 | 37 |
| E187 | Gripper pose and motion | 176 | 164 | 25 / 14 | 82 | 21 | 21 / 16 | 28 |
| E187 | Candidate actions | 246 | 159 | 6 / 33 | 31 | 7 | 35 / 35 | 41 |
| E187 | Gripper and candidate actions | 201 | 166 | 21 / 18 | 61 | 15 | 27 / 20 | 28 |

The combined rule completed four fewer tasks than E120 on the broader set and seven more on the later set. A false alarm here means the paired grasp-loss event did not occur. Some false alarms can still prevent a later task failure. The later placements concentrate on difficult neighborhoods of three arms, and the two cohorts do not support a consistent completion gain.

![Held-arm ranking of grasp losses](ranking.png)

All 12 paired videos were rendered from the recorded states. The renderer checked the shared prefix, displayed cube and gripper positions, outcome labels and decoded frame count. The gallery includes all four warning outcomes, switch rescues and losses after a successful lift.

[Success and failure videos](videos/index.html) · [Summary and per-arm results](summary.json) · [Held-arm predictions](predictions.json) · [Bootstrap intervals](arm_bootstrap.json) · [Protocol](protocol.json)
