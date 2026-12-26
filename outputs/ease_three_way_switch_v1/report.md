# E196 · Can the controller decide to keep E120?

E195 compared switching to the analytical estimator after three or six descent commands. E196 adds a third choice at the same decision point. The arm can keep its online E120 estimator for the rest of the episode. The primary outcome is full pick-and-place completion.

## Design

This is a retrospective analysis of three recorded continuations from each eligible placement. The controller, recovery, contact protections, interaction budget and simulation trajectories are those of E195. Every decision uses the same 20 measured gripper position and velocity features available at the end of command three. Choosing the six-command branch commits to that switch using command-three information. The policy gets no later observation or rescue label.

Two ridge outputs estimate the difference in paired binary task success between each switch and E120. Each fit uses all eligible E185 placements from other arms, including placements on which every branch agrees. The scaler and regression exclude the evaluation arm. The L2 penalty of 100 and minimum predicted gain of 0.05 were fixed before running this analysis. A switch is selected only when the largest score exceeds that margin. The model was evaluated once with these settings. The E195 fresh cohort was already known to the researchers and is reused here. Its 71 placements cover three previously studied fitting arms with outcome-enriched placement neighborhoods.

## Matched task completions

| Cohort | Eligible | Keep E120 | Always switch at 3 | Always switch at 6 | Three-choice policy | E120 failures rescued | E120 successes lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| E185, held-arm folds | 374 | 239 | 232 | 230 | 238 | 3 | 4 |
| E187, later placements | 283 | 159 | 160 | 150 | 156 | 3 | 6 |
| E195 fresh placement archive | 71 | 36 | 34 | 24 | 34 | 0 | 2 |

On the 71 placements the policy kept E120 for 65, selected the early switch for two and the late switch for four. All six selected switches failed. Four of those placements failed under every branch. On placement 12, keeping E120 and switching early both succeeded, while the selected late switch failed. On placement 23, only E120 succeeded. Both regressions occurred on arm 1850102.

In hindsight, 50 of 71 placements succeeded under at least one recorded choice. This ceiling consists of 36 E120 successes plus 14 additional placements with an available analytical rescue. The policy kept E120 on all 14. Ten were on arm 1850110, where the fixed early switch completed 16/24 compared with E120’s 6/24. On 1850103 the ordering reversed, with 5/24 for early switching and 13/24 for E120. The held-arm model failed to recover this difference from the measured gripper features. Repeated placements from three arms do not support an independent-body generalization claim.

## Research decision

Keep E120 as the working baseline. The next discriminating test is whether calibration-time command–response measurements can rank the benefit of switching across arms before the gripper approaches the cube. Establish how reliably such a ranking predicts the direction of the effect on held-out fitting arms before spending another unseen-body evaluation.

[Fixed protocol](protocol.json) · [Paired decisions](predictions.json) · [Per-arm results](summary.json) · [Model coefficients and arm exclusions](folds.json) · [Matched success and failure videos](videos/index.html)

