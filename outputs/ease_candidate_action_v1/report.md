# E186 | Do candidate commands identify when to switch estimators?

## Finding

Both estimators favored switching on placement 144. Comparing candidate commands improved the ranking of rescues versus harms across held-out fitting arms. The fixed rule rescued case 144, missed the other five clean rescues, and had no net task gain in the later-placement replay. E120 remains the reference controller.

## Placement 144

After three completed descent commands, the tool was 130.2 mm laterally from the descent target. Over the preceding three commands the online and analytical motion prediction errors were 1.58 mm and 0.67 mm RMS, respectively. At the decision, the frozen protection layer changed the E120 joint command by 0.0847 rad in Euclidean norm. The analytical command passed through unchanged. The resulting candidates pointed about 71° apart in joint space. Scoring both candidates with the E120 map predicted 20.4 mm less remaining lateral error under the switch. The analytical map predicted 35.4 mm less. The saved first transition showed a 12.3 mm advantage. The online branch eventually displaced the cube 74.7 mm and failed. The switched branch completed the placement with less than 0.001 mm peak pre-close drift.

## Paired design

We reused all 384 E185 fitting placements on 16 six-joint arms. For each we checked identical pre-action joint and full simulation state, goal, frozen bias and estimator sufficient statistics. Both protected joint commands were available at the same decision. The observed outcomes are full continuations with E120 or with a permanent switch to the analytical estimator. Later behavior can contribute to the outcome. The task, interaction budgets and privileged geometry/recovery are inherited from E185. No simulator step is used to produce features for the selector.

The history control has six early-motion features. The state control adds measured lateral and signed vertical tool-to-goal error. The action model also adds the joint-command gap, cosine distance, signed norm and projection differences, and the difference in predicted remaining lateral and vertical error for each of the two estimated Jacobians. Both estimators score both bias-corrected candidate commands. Geometry enters indirectly through the frozen controller's proposals. Outcome labels use cube state. All models use the same standardized ridge objective, task-success difference target (+1, 0, −1), training placements including ties, penalty of 10 and switch threshold of 0.10. This target differs from the E185 push-prevention gate. Predictions for each arm exclude its own placements.

The enriched contrast contains all six E185 missed rescues where switching prevented an early push, completed the task and avoided forbidden collision, and all 18 E120 successes lost by switching at this checkpoint. Five other task wins count toward overall success but fall outside the strict clean-rescue definition. Both-direction comparisons below use the full matched baseline. Later-round results are a retrospective replay with all model fitting restricted to rounds one and two and other bodies.

| Evaluation | Decision inputs | Switches | Task success | Wins / losses vs E120 | Clean rescues | Collision episodes | New pushes | Contrast AUROC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 384 | E120 | 0 | 241/384 | 0 / 0 | 0/6 | 44 | 0 | 0.500 | 0.250 |
| All 384 | Always switch | 384 | 234/384 | 11 / 18 | 6/6 | 47 | 34 | 0.500 | 0.250 |
| All 384 | History | 0 | 241/384 | 0 / 0 | 0/6 | 44 | 0 | 0.269 | 0.197 |
| All 384 | History + tool-to-goal error | 5 | 240/384 | 0 / 1 | 0/6 | 44 | 0 | 0.481 | 0.258 |
| All 384 | History + tool-to-goal error + candidates | 32 | 242/384 | 2 / 1 | 1/6 | 41 | 5 | 0.778 | 0.585 |
| Later 128 | E120 | 0 | 70/128 | 0 / 0 | 0/2 | 18 | 0 | 0.500 | 0.222 |
| Later 128 | Always switch | 128 | 67/128 | 4 / 7 | 2/2 | 19 | 17 | 0.500 | 0.222 |
| Later 128 | History | 0 | 70/128 | 0 / 0 | 0/2 | 18 | 0 | 0.286 | 0.226 |
| Later 128 | History + tool-to-goal error | 0 | 70/128 | 0 / 0 | 0/2 | 18 | 0 | 0.571 | 0.325 |
| Later 128 | History + tool-to-goal error + candidates | 12 | 69/128 | 0 / 1 | 0/2 | 18 | 6 | 0.714 | 0.417 |

On these 24 contrast cases, average precision for a constant score is 0.25. Excluding case 144, AUROC was 0.733 for the action model, 0.467 for the state control and 0.289 for history alone. The six rescues came from 3 arms. Only one arm contributed both a clean rescue and a lost success. On that arm all three models had the same concordance, 0.667. The pooled ranking may therefore reflect differences between bodies or placements. Nearby placement samples are correlated.

A paired whole-arm bootstrap with fixed cross-fitted scores gave a descriptive 95% interval of +0.091 to +0.636 for the action-minus-state AUROC difference and -0.52 to +1.04 percentage points for the task-success difference versus E120. The ranking interval used 19237 of 20,000 resamples with both kinds of outcomes. These intervals omit model-refitting uncertainty.

## Which placements looked different?

![Paired model scores for rescue and harm cases](candidate_scores.png)

Positive lateral advantage means the analytical command leaves the tool closer to the common descent target. The two predicted columns are available before execution. The observed columns are diagnostic measurements after one or ten commands and never enter the gate. After ten commands the trajectories may already have diverged substantially. A score above 0.10 switches.

| Outcome of switching | Case | Body | Joint gap (rad) | Predicted XY advantage, E120 / analytical (mm) | Observed XY advantage, 1 / 10 commands (mm) | Action score |
|---|---:|---:|---:|---:|---:|---:|
| Clean rescue | 144 | 1850102 | 0.078 | 20.38 / 35.45 | 12.26 / 44.73 | 0.561 |
| Clean rescue | 153 | 1850103 | 0.032 | 2.00 / 3.60 | 1.98 / 4.01 | -0.008 |
| Clean rescue | 208 | 1850110 | 0.052 | -1.40 / -0.22 | 0.67 / 17.04 | -0.015 |
| Clean rescue | 211 | 1850110 | 0.049 | 1.25 / 1.63 | 1.85 / 14.01 | 0.033 |
| Clean rescue | 282 | 1850103 | 0.037 | -0.77 / -0.60 | -0.49 / 7.52 | -0.028 |
| Clean rescue | 341 | 1850110 | 0.045 | 2.29 / 2.77 | 2.78 / 14.69 | 0.055 |
| Lost success | 25 | 1850103 | 0.032 | -3.13 / -1.70 | -1.14 / 12.40 | 0.015 |
| Lost success | 92 | 1850111 | 0.015 | -0.28 / -0.12 | 0.15 / 9.38 | 0.115 |
| Lost success | 93 | 1850111 | 0.036 | -2.93 / -5.74 | -2.46 / 9.63 | -0.042 |
| Lost success | 154 | 1850103 | 0.016 | 0.47 / 1.10 | 0.50 / 8.89 | -0.078 |
| Lost success | 162 | 1850104 | 0.017 | 2.38 / 2.92 | 0.76 / 1.59 | 0.049 |
| Lost success | 191 | 1850107 | 0.014 | 0.17 / -0.02 | -0.07 / 0.18 | -0.039 |
| Lost success | 203 | 1850109 | 0.040 | -6.07 / -6.75 | -0.71 / 4.73 | -0.098 |
| Lost success | 217 | 1850111 | 0.092 | -1.17 / -7.24 | 0.44 / -12.37 | -0.195 |
| Lost success | 250 | 1850115 | 0.024 | -0.77 / -0.17 | 0.02 / -7.17 | 0.003 |
| Lost success | 252 | 1850115 | 0.041 | -2.12 / 0.00 | 0.17 / -7.70 | -0.008 |
| Lost success | 253 | 1850115 | 0.016 | -0.42 / -0.02 | -0.01 / -10.57 | -0.079 |
| Lost success | 260 | 1850100 | 0.026 | 1.65 / 1.97 | 1.53 / 11.13 | 0.016 |
| Lost success | 284 | 1850103 | 0.005 | -0.23 / -0.38 | -0.15 / 8.17 | -0.090 |
| Lost success | 328 | 1850109 | 0.028 | -0.63 / 1.21 | 0.36 / 2.31 | -0.023 |
| Lost success | 331 | 1850109 | 0.023 | -2.86 / -3.70 | -1.62 / -2.55 | -0.083 |
| Lost success | 350 | 1850111 | 0.033 | -10.34 / -13.13 | -4.35 / -7.18 | -0.114 |
| Lost success | 356 | 1850112 | 0.076 | -5.75 / -3.57 | -1.91 / -11.93 | -0.187 |
| Lost success | 380 | 1850115 | 0.094 | -1.76 / 1.46 | 2.41 / 6.05 | 0.007 |

Cases 208 and 282 illustrate a different failure mode. Both Jacobians slightly favored E120 laterally on the first command, yet the analytical continuation eventually rescued both placements. On case 162 both maps favored the analytical candidate laterally and switching lost a successful placement. A one-step lateral score alone leaves both kinds of error.

## Publication assessment

The current evidence supports a simulation study of when learned and analytical controllers diverge during contact-rich transfer. In E181, the prospective 12-arm evaluation gave 34/48 successes for online E120, 35/48 for analytical and 32/48 for calibration-only E120 with matched protections. The paired body-level intervals included zero for both comparisons. E186 identifies a candidate-action signal on a previously inspected fitting cohort. A performance claim for learned adaptation needs a frozen policy evaluated on fresh arms, paired against analytical and history controls under equal budgets, with enough independent bodies to resolve a task-success difference of practical interest. An additional axis family or named arm would test breadth. The current experiments use simulated privileged geometry and contact protections.

[Synchronized success and failure videos](videos/index.html) · [Placement 144](videos/case_144.mp4) · [Scores](summary.json) · [Case-level commands](contrast_cases.json) · [Body-level intervals](arm_bootstrap.json)
