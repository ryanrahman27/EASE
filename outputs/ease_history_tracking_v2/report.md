# E224 · Closed-loop tracking on held-out arm families

Across 12 held-out joint-axis families, the history model averaged 84.45 mm tracking RMSE and the fixed eight-command reuse rule averaged 134.08 mm. Comparator minus learned was +49.64 mm (paired family-bootstrap 95% interval +17.88 to +92.54). The prespecified engineering superiority criterion passed.

## What was tested

Each of 48 six-joint simulated arms tracked from three initial joint poses. Each episode followed a 2.4-second reachable moving Cartesian target at 25 Hz. The fixture uses gravity compensation and disables robot collisions for free-space tracking. All estimators shared the same damped inverse and live noisy XYZ feedback. The target generator used simulated forward kinematics offline. Only the current XYZ target was available to the servo. Noise SD was 0.5 mm per Cartesian coordinate. The exact-Jacobian comparator alone used privileged kinematics to choose actions.

Every branch replayed the same eight executed calibration commands from a reset and verified identical joint and XYZ histories, final simulator state, actuator settings and warm start. Mean cumulative gripper travel between command endpoints was 13.50 mm (range 3.62–38.65); pairing was exact within every episode. The moving target traveled 312.4 mm on average. Holding the gripper fixed at its initial position would yield 66.92 mm mean tracking error.

The learner is a three-seed ensemble of two-hidden-layer MLPs. It reads the initial joint pose, eight measured joint and tool increments, and diagnostics computed from those measurements and the existing motion-map library. It scores five mixtures of the retrieved map and a fresh ridge fit. Supervision came from executing each candidate in closed loop on 240 calibration histories from 20 fitting families (1,200 fitting trajectories). All 12 test axis sequences were disjoint from the training sequences and the archived catalogs checked at protocol lock. Test arms were new draws around existing link-parameter templates, all with six joints and first two axes Z,Y.

The primary comparison isolates the estimate chosen after calibration. Both the learned model and the reuse rule hold that map fixed during tracking. The calibration-only E120 condition uses the frozen reference ensemble. Online E120 refreshes it after measured tracking transitions using the latest 32 observations and the same command budget. Both E120 conditions use the shared tracking servo.

| Estimator | Mean RMSE (mm) | Episodes at or below 5 mm, out of 144 |
|---|---:|---:|
| Learned history | 84.445 | 19 |
| Eight-command rule | 134.082 | 10 |
| E120, calibration only | 99.643 | 10 |
| E120, online | 7.316 | 35 |
| Ridge from scratch | 132.442 | 11 |
| Retrieved prototype | 109.357 | 12 |
| Fixed blend | 82.887 | 26 |
| Exact Jacobian (privileged) | 6.892 | 44 |

## Where the difference came from

The reuse rule chose the from-scratch estimate on 134/144 histories. Numbers of learned choices at prototype weights 0, 0.25, 0.50, 0.75 and 1 were [41, 53, 31, 15, 4]. The best constant weight on fitting rollouts was 0.25. The learned selector improved on that fixed blend by -1.56 mm (paired interval -16.39 to +12.74).

| Family | Learned (mm) | Reuse rule (mm) | Online E120 (mm) |
|---|---:|---:|---:|
| ZYXYXZ | 60.52 | 94.53 | 5.39 |
| ZYZZZY | 53.24 | 103.53 | 9.70 |
| ZYXXXX | 133.04 | 208.12 | 6.54 |
| ZYZXXX | 70.88 | 93.22 | 5.22 |
| ZYYZZX | 58.25 | 165.15 | 10.37 |
| ZYXZYZ | 65.30 | 79.12 | 7.03 |
| ZYZZYZ | 19.24 | 265.31 | 8.00 |
| ZYZZZZ | 61.33 | 63.64 | 9.28 |
| ZYYYZZ | 100.04 | 101.70 | 8.06 |
| ZYXZXZ | 112.18 | 97.52 | 6.17 |
| ZYZYZX | 107.68 | 122.75 | 6.83 |
| ZYYZYX | 171.66 | 214.39 | 5.20 |

| Starting pose | Learned (mm) | Reuse rule (mm) | Online E120 (mm) |
|---|---:|---:|---:|
| 0 | 88.05 | 138.75 | 7.75 |
| 1 | 89.80 | 165.77 | 6.66 |
| 2 | 75.49 | 97.73 | 7.54 |

Inference resamples 12 entire test families with replacement, retaining four bodies and all three poses within each family. The threshold for a positive result required a lower 2.5th percentile above zero and mean improvement of both 0.10 mm and 10%. Each pose uses its own locked calibration and trajectory seed. Pose differences therefore describe operating conditions rather than an isolated causal effect of posture. The study measures simulated free-space tracking, without a grasp or contact phase.

A preliminary training-only setup run exposed gravity compensation flags that MuJoCo had ignored. The corrected fixture compiles gravity compensation into the XML and checks gravity force balance at reset. The corrected run used native Windows Python and the unchanged family split. No preliminary held outcomes were generated.

[Locked protocol](protocol.json) · [Cases and poses](cases.json) · [Per-episode metrics](per_episode.json) · [Results by family, body and pose](results.json) · [Replays](videos/index.html)

## Does conditioning on this arm's history help?

The learned selector reached 84.45 mm. A constant 25% prototype blend selected entirely on training reached 82.89 mm, and a single threshold fitted on training residuals reached 85.79 mm. Replacing the learned weight with the weight selected for another body from the same family and pose index gave 96.26 mm, averaging all three alternatives. The own-history gain of 11.81 mm had a family-bootstrap interval of [-3.21, 28.23]. These comparisons leave a history-specific benefit unresolved. Even selecting each episode’s best fixed mixture using its complete outcomes yielded 35.64 mm. [History ablations and all five branch outcomes](ablation.json)

## What changes when the estimator keeps updating?

In a secondary matched replay both initializers received the same regularized local linear update from up to 32 recent tracking transitions. Their first actions reproduced the original calibration-only branches. The learned initializer reached 7.69 mm and the reuse initializer reached 7.59 mm. The paired difference was -0.10 mm [-0.30, +0.04]. Online ridge initialized from scratch reached 7.54 mm. Online E120 reached 7.32 mm, 0.23 mm lower than online ridge (paired family interval [-0.01, 0.52]). This secondary comparison uses different online estimators with the same interaction budget. The much larger effect is allowing new measurements to update the motion map. [Continuation trials](continuation.json) · [Online baseline comparison](online_comparison.json)

The fixed-map errors were strongly skewed. Median episode RMSE was 19.80 mm for the learned selector and 49.49 mm for the reuse rule. Large tracking failures contributed to the higher arithmetic means. The frozen eight-command rule is a weak baseline for continued tracking in this regime.
