# E185 | Predicting useful switches on a larger fitting cohort

**Result.** The three-command analytical switch prevented 11 of 11 recoverable pushes, but unconditional switching introduced 34 pushes elsewhere. The history gate captured 3 opportunities and rescued 0 failed tasks. Its score on placements with a later push ranked helpful switches with AUROC 0.48 at three commands (chance is 0.50). When frozen after round two, it found 0 of 5 opportunities in the next round. The current early-history features and gate do not support a reliable switching decision on other fitting arms. E120 remains the baseline.

We evaluated 384 placements on 16 newly generated six-joint fitting arms from four axis families. E120 controlled every approach. Full paired continuations either kept E120 online or switched permanently to analytical after three or six completed descent commands. Eligible branches exactly reproduced the baseline state and task history through the decision. All methods used the frozen E180 recovery, collision protections, probe and release rules and phase budgets.

Peak pre-close XY displacement exceeded 1 mm in 77 placements on 13 arms. At least one switch before detectable cube motion prevented the push and completed the placement without collision on 11 placements on 4 arms. Counts are unique placements. The exploratory coverage target was 24 pushes on six arms and eight useful preventions on four arms.

Each gate sees six measured joint/tool-motion features and excludes all placements from the evaluation body when fitting, scaling and calibrating the threshold. The utility gate follows E184. The prevention gate fits ridge regression to the explicit binary prevention label and switches above the training fold's 90th score percentile and zero. Both take the first qualifying checkpoint. Baseline push risk is evaluated separately. Cube state supplies outcome labels only. The recovery controller retains its original privileged inputs.

| Placement set | Policy | Switches | Task successes | Collision episodes | Preserved successes | Useful preventions | New pushes |
|---|---|---:|---:|---:|---:|---:|---:|
| all (384) | online | 0 | 241 | 44 | 229 | 0 | 0 |
| all (384) | after_3 | 384 | 234 | 47 | 226 | 11 | 34 |
| all (384) | after_6 | 384 | 232 | 49 | 218 | 2 | 38 |
| all (384) | utility_gate | 13 | 238 | 45 | 227 | 0 | 3 |
| all (384) | prevention_gate | 53 | 236 | 46 | 226 | 3 | 5 |
| broad (264) | online | 0 | 203 | 19 | 199 | 0 | 0 |
| broad (264) | after_3 | 264 | 194 | 24 | 193 | 2 | 5 |
| broad (264) | after_6 | 264 | 197 | 22 | 193 | 1 | 6 |
| broad (264) | utility_gate | 10 | 202 | 20 | 199 | 0 | 0 |
| broad (264) | prevention_gate | 39 | 198 | 21 | 197 | 2 | 1 |
| near_push (120) | online | 0 | 38 | 25 | 30 | 0 | 0 |
| near_push (120) | after_3 | 120 | 40 | 23 | 33 | 9 | 29 |
| near_push (120) | after_6 | 120 | 35 | 27 | 25 | 1 | 32 |
| near_push (120) | utility_gate | 3 | 36 | 25 | 28 | 0 | 3 |
| near_push (120) | prevention_gate | 14 | 38 | 25 | 29 | 1 | 4 |

Preserved successes require task completion and at most 1 mm peak drift before close. Useful preventions additionally require a baseline push, no prior sampled movement above 0.000001 mm at decision time, and a collision-free switched completion. XY drift is sampled every 40 ms. A missed opportunity can still be a successful online placement.

The prevention gate caught 3 usable opportunities. A descriptive timing reference shuffled its exact decisions among placements within each arm, sampling stratum and eligibility pattern. Across 2,000 shuffles the mean was 1.48 preventions (central 95% range 0 to 3).

| Placement set | Completed commands | Target | Positives / pre-motion decisions | Prevalence | Average precision | AUROC |
|---|---:|---|---:|---:|---:|---:|
| all | 3 | prevent | 11 / 374 | 0.029 | 0.034 | 0.555 |
| all | 3 | risk | 67 / 374 | 0.179 | 0.189 | 0.541 |
| all | 3 | gain | 21 / 374 | 0.056 | 0.036 | 0.238 |
| all | 6 | prevent | 2 / 372 | 0.005 | 0.009 | 0.551 |
| all | 6 | risk | 65 / 372 | 0.175 | 0.184 | 0.540 |
| all | 6 | gain | 15 / 372 | 0.040 | 0.027 | 0.243 |
| broad | 3 | prevent | 2 / 262 | 0.008 | 0.023 | 0.744 |
| broad | 3 | risk | 19 / 262 | 0.073 | 0.105 | 0.606 |
| broad | 3 | gain | 5 / 262 | 0.019 | 0.014 | 0.223 |
| broad | 6 | prevent | 1 / 261 | 0.004 | 0.009 | 0.558 |
| broad | 6 | risk | 18 / 261 | 0.069 | 0.103 | 0.617 |
| broad | 6 | gain | 5 / 261 | 0.019 | 0.015 | 0.281 |
| near_push | 3 | prevent | 9 / 112 | 0.080 | 0.076 | 0.452 |
| near_push | 3 | risk | 48 / 112 | 0.429 | 0.372 | 0.430 |
| near_push | 3 | gain | 16 / 112 | 0.143 | 0.118 | 0.396 |
| near_push | 6 | prevent | 1 / 111 | 0.009 | 0.019 | 0.536 |
| near_push | 6 | risk | 47 / 111 | 0.423 | 0.354 | 0.395 |
| near_push | 6 | gain | 10 / 111 | 0.090 | 0.066 | 0.291 |

Among placements where E120 later pushed the cube, does the held-arm score identify the placements where switching helps? This retrospective subset tests whether the score conveys information beyond flagging future pushes. The running gate has no access to this subset label.

| Commands | Useful switches / pre-motion decisions with a future push | Prevalence | Average precision | AUROC |
|---:|---:|---:|---:|---:|
| 3 | 11 / 67 | 0.164 | 0.161 | 0.479 |
| 6 | 2 / 65 | 0.031 | 0.045 | 0.492 |

Rankings pool held-body predictions at one checkpoint. Prevalence is the no-information reference for average precision. Neighbor placements sampled around prior fitting pushes are correlated and outcome-enriched. Broad and enriched placement results are shown separately. The two decision checkpoints share a baseline episode. Repeated placements and checkpoints should not be counted as independent arms. Body-bootstrap intervals in summary.json describe paired differences for the fitted predictions. These fitting results support exploratory conclusions on the sampled distribution.

## Size of the baseline push

| Minimum baseline peak drift | Placements | Bodies | Successful prevention to ≤1 mm available | Captured by prevention gate |
|---|---:|---:|---:|---:|
| >1 mm | 77 | 13 | 11 | 3 |
| >5 mm | 63 | 13 | 7 | 1 |
| >8 mm | 57 | 12 | 7 | 1 |

Of the 11 placements with a useful prevention available, E120 already completed 5 despite moving the cube. Switching could rescue the pick-and-place task itself in the other 6. Across all placements, the prevention gate gained 0 task completions and lost 5 relative to E120.

## Collection rounds

| Round | Arms | Placements | Near a previous push | Baseline pushes | Useful preventions available |
|---|---:|---:|---:|---:|---:|
| 1 | 16 | 128 | 0 | 12 | 1 |
| 2 | 16 | 128 | 54 | 32 | 5 |
| 3 | 16 | 128 | 66 | 33 | 5 |

## Forward placement check

After round two and before round-three switch outcomes, we locked supplementary coefficients using the first 256 placements and excluding the arm being evaluated. This third round contains 128 placements and 5 useful prevention opportunities. Placement enrichment follows earlier local observations on the same fitting arms.

| Method | Switches | Preventions | Successes | Collision episodes | Preserved successes |
|---|---:|---:|---:|---:|---:|
| online | 0 | 0 | 70 | 18 | 64 |
| utility | 3 | 0 | 70 | 18 | 64 |
| prevention | 15 | 0 | 69 | 19 | 63 |

![Pushes and preventions by fitting arm](arm_counts.png)

[Paired results](paired.json) · [Summary and per-arm results](summary.json) · [Success and failure videos](videos/index.html)
