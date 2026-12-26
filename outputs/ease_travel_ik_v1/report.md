# E232 · Joint travel and tracking accuracy on non-repeating paths

**Conventional differential IK tracked more accurately on all four simulated arm designs.** With moderate model errors and per-path travel matched within 0.5%, adaptive IK averaged 35.08 mm of position RMSE and conventional IK 11.42 mm. The difference was 23.66 mm [19.92, 27.41]. This fully matched result uses a supplemental travel-only refinement. The original locked comparison gave a similar difference of 23.50 mm [19.75, 27.24].

![Matched and fixed comparisons](comparison.png)

## What changed since E231

E231 compared one common servo setting on repeated loops. E232 generated 192 distinct paths, with 16 development and 32 test paths per arm. Each path starts near the arm's home pose and follows three orthogonal directions in joint space at three randomized frequencies. We generated 120 distinct Cartesian targets per path using the original model's forward kinematics. At 25 Hz this gives 4.8 seconds of continuous tracking. No path restarts at the midpoint. All cases were retained.

The simulated plant, E229 ridge estimator, conventional geometric Jacobian, damped least-squares servo and sensor model follow [E231](../ease_calibration_ik_v1/report.md). Both methods receive external tool feedback with paired 0.5 mm per-coordinate noise. Eight identical calibration commands yield a shared starting state and 13.24 mm mean calibration tool travel on test paths. The moderate condition perturbs only the conventional model by 2° per joint, 4° base yaw and 20 mm at the tool. Error directions are randomized per pose. We also evaluate accurate geometry. The physical plant remains fixed.

## Development and matching

We [locked](lock.json) the [protocol](protocol.json), [cases and path hashes](cases.json) and simulation inputs before evaluation. We ran 4,480 development rollouts. Both methods had the same seven gains and five damping values, the same moderate-error cases and the same starting joint step limit of 0.04 rad. Per arm, the shared development ceiling was 110% of conventional IK's mean travel with the previous servo settings. This choice anchors the budget to one controller. We selected each controller's lowest mean RMSE within that ceiling and froze both before testing. This is per-design servo tuning, so claims about transfer without any arm-specific tuning would go beyond this test.

| Arm | Travel ceiling (rad) | Adaptive gain / damping | Conventional gain / damping | Adaptive dev travel (rad) | Conventional dev travel (rad) |
|---|---:|---|---|---:|---:|
| PiperX | 2.639 | 0.50 / 0.20 | 1.85 / 0.02 | 2.599 | 2.563 |
| OpenArm v1 | 2.832 | 0.85 / 0.13 | 1.10 / 0.08 | 2.647 | 2.438 |
| Panda | 2.629 | 0.50 / 0.20 | 2.30 / 0.02 | 3.106 | 2.587 |
| Kinova Gen3 | 2.347 | 0.50 / 0.20 | 1.85 / 0.13 | 2.224 | 2.229 |

No adaptive Panda candidate met the ceiling. We used the specified least-travel fallback. The ceiling also selected low gain and high damping on PiperX and Kinova. The separate accuracy-first check below addresses this sensitivity.

We measured travel as summed absolute changes in all actual joint angles sampled at command boundaries, excluding probes. For each pair we first ran the frozen settings. The smaller measured travel set the reference. If necessary we reduced the other run's per-joint step limit using bisection and the same initial state. Only travel entered the search. This offline comparison requires replay, and its per-path limits are unavailable at deployment. Travel does not measure energy or substep reversals.

## Paired results

Entries list adaptive / conventional. The E231 engineering pass criterion is whole-path XYZ RMSE at or below 10 mm. The primary outcome is the difference of mean individual trajectory RMSEs under moderate errors. Brackets give paired 95% percentile intervals using 20,000 draws of complete paths within each fixed design, seed 232. The four designs carry equal weight. Intervals condition on settings and designs. All supplementary intervals are descriptive.

| Test | RMSE (mm) | Travel (rad) | Passes out of 128 | Pairs within 0.5% |
|---|---:|---:|---:|---:|
| Moderate, frozen | 26.41 / 1.49 | 2.546 / 2.350 | 32 / 128 | 2 |
| Moderate, locked matching | 34.92 / 11.42 | 2.225 / 2.224 | 12 / 85 | 118 |
| Moderate, refined matching | 35.08 / 11.42 | 2.226 / 2.224 | 12 / 85 | 128 |
| Accurate, frozen | 26.41 / 1.38 | 2.546 / 2.329 | 32 / 128 | 2 |
| Accurate, locked matching | 35.39 / 10.18 | 2.213 / 2.211 | 12 / 88 | 118 |
| Accurate, refined matching | 35.36 / 10.18 | 2.212 / 2.211 | 12 / 88 | 128 |

The initial limit of 20 bisections left ten misses per condition. We kept those observations in the locked results. The supplemental refinement continued the travel-only search on misses, trying alternate starting brackets when travel changed abruptly. No arm, path or controller setting was removed. The refined mean absolute mismatch was 0.253% under moderate errors, with a maximum of 0.494%. Under accurate geometry the maximum was 0.489%.

### Moderate errors with fully matched travel

| Design | RMSE (mm) | Travel (rad) | Passes out of 32 |
|---|---:|---:|---:|
| PiperX | 35.03 / 17.22 | 2.261 / 2.259 | 0 / 16 |
| OpenArm v1 | 20.95 / 3.66 | 2.170 / 2.169 | 12 / 29 |
| Franka Panda | 54.09 / 8.13 | 2.341 / 2.340 | 0 / 25 |
| Kinova Gen3 | 30.27 / 16.67 | 2.130 / 2.128 | 0 / 15 |

Nine paths passed for both, three for adaptive alone, 76 for conventional alone and 40 for neither. Conventional IK also lost accuracy when travel was reduced. Its mean error increased from 1.49 to 11.42 mm. At least one joint hit its step limit on 35.8% of commands after matching versus 0.7% before. For adaptive IK those rates were 40.6% versus 3.9%.

## Sensitivity to servo selection

After the development feasibility issue emerged, we separately selected each method's most accurate configuration across the same development grid regardless of travel. We used the same test paths for this analysis. These are supplementary results on a shared cohort. The conventional winners stayed unchanged.

| Moderate model errors | Adaptive RMSE (mm) | Model RMSE (mm) | Travel (rad) | Passes |
|---|---:|---:|---:|---:|
| Original E231 settings on new paths | 8.33 | 7.79 | 3.384 / 2.267 | 100 / 93 |
| Accuracy first, original step cap | 3.90 | 1.49 | 3.528 / 2.350 | 123 / 128 |
| Accuracy first, refined matched travel | 44.32 | 1.49 | 2.350 / 2.350 | 1 / 128 |

With the original 0.04 rad cap, the accuracy-first adaptive settings used 50.1% more motion and averaged 2.42 mm more error [1.87, 3.06]. Adaptive IK had lower error on only two of 128 paths. The matched version required reducing its cap on all 128 paths to a mean 0.0068 rad. At least one joint hit that cap on 99.0% of commands, up from 9.2%. This suggests the per-step limiter severely restricted tracking. The precise matched error gap depends on the matching procedure.

**Interpretation.** E231's small adaptive lead did not carry to new paths with the original settings. The stronger model-based results after tuning and the cost of limiting motion point to a real disadvantage for this adaptive implementation. The study cannot separate the effects of new path shapes and new poses, or establish a universal ranking of IK algorithms. A useful next test would evaluate a range of motion penalties on development data and freeze complete accuracy-versus-travel curves for new paths. That would show whether the accuracy gap persists without imposing a separate hard step limit on each test path.

## Verification and saved records

An independent audit reconstructed 122,880 moderate-condition commands from recorded states using augmented least squares and a geometric cross-product Jacobian. Maximum reconstruction error was below 1.3 × 10⁻¹⁴ rad. We checked input hashes and matched calibration, path and noise across both selection rules. All 23 full-mesh videos reproduced saved tool positions exactly at command boundaries and decoded to 160 frames each. Each gallery includes the first pose per arm and observed paired outcome. Video frequencies are illustrative. The 18 paired examples already met the tolerance in the original run and remain unchanged after refinement.

- [Matched travel videos](videos/index.html) and [accuracy-first fixed-setting videos](accuracy_first/frozen_videos/index.html)
- [Development selection](selection.json), [selection lock](selection_lock.json), [primary results](results.json), [per-path outcomes](per_episode.json) and [archives](trials/)
- [Full matching](refinement/results.json), [refined paths](refinement/per_episode.json) and [additional searches](refinement/refined.json)
- [Supplementary selection](accuracy_first/selection.json), [supplementary outcomes](accuracy_first/results.json) and [fully matched sensitivity results](accuracy_first/refinement/results.json)
- [Command, step-limit and E231 checks](diagnostics/results.json), [video checks](checks.json), [runtime](runtime.json) and [source snapshots](source/)

## Reproduction

Run from the repository root with the existing E231 environment and [model assets](../ease_known_arm_tracking_v1/reproduction.md). The simulation commands resume complete archives. Use a separate checkout with the same inputs and a fresh output folder for a new run. Locked paths include some absolute paths from this checkout.

~~~powershell
python -m examples.ease_fm.travel_ik
python -m examples.ease_fm.travel_ik_results
python -m examples.ease_fm.travel_ik_sensitivity
python -m examples.ease_fm.travel_ik_results accuracy_first
python -m examples.ease_fm.travel_ik_refine
python -m examples.ease_fm.travel_ik_audit
python -m examples.ease_fm.travel_ik_video
python -m examples.ease_fm.travel_ik_video accuracy_first frozen
python -m examples.ease_fm.travel_ik_report
~~~
