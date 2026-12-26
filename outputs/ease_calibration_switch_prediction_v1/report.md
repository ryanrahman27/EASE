# E197 · Does calibration predict when switching helps?

The measured arm response gave a modest signal about which fitting arms benefited from switching early. Decisions on individual placements were less reliable. The calibration-only policy gained two completions in each of the first two cohorts and tied E120 in the last. E120 remains the baseline.

## Paired full-task completions

| Previously recorded cohort | Arms | Eligible placements | E120 | Always at 3 | Always at 6 | Calibration-only | Rescues / losses vs E120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E185, leave one fitting arm out | 16 | 374 | 239 | 232 | 230 | 241 | 2 / 0 |
| E187, later placements | 3 | 283 | 159 | 160 | 150 | 161 | 3 / 1 |
| E195, later calibration seeds and placements | 3 | 71 | 36 | 34 | 24 | 36 | 0 / 0 |

A rescue means the selected continuation completed pick-and-place and E120 failed at the identical placement. A loss reverses those outcomes. On E187 the rule rescued placements 11, 93 and 257 and lost placement 160. On E195 it kept E120 on 70 placements. Its only switch, at placement 68, finished a task E120 also completed. It missed all 14 placements on which at least one analytical continuation could have rescued an E120 failure.

## Protocol

Each simulated six-joint arm produced 32 joint commands and 32 post-command tool positions during calibration. Starting with the second command gives 31 observed command–displacement pairs. For each episode, a regularized linear fit maps the six commanded joint increments to three measured tool displacements. Its 18 signed gains, three intercepts and three residual RMS values are the policy inputs. This captures local command response, including tracking dynamics. No arm ID, placement coordinates, object state, task outcome or descent measurement enters the calibration-only prediction.

A two-output ridge model estimates the paired change in full-task completion from switching to analytical after three or six descent commands. It selects the largest score above 0.05 and otherwise keeps E120. This repeats the E196 decision margin and penalty of 100. Every fit and scaler uses only E185 placements from the other 15 arms. E187 and E195 contain later placements on three of the fitting arms, all excluded from their corresponding fits. The eligible matched continuations, recovery, protections, weights and interaction budget are inherited from the archived trials. No extra calibration or task actions were added. The analysis verifies frozen-file hashes and branch calibration records. This is retrospective, with repeated placements and three later arms.

## Where the predictive signal appears

Across the 16 held-out E185 arms, the mean calibration score for switching early had Spearman correlation **0.55** with the observed arm-average gain. It predicted the sign on **8/12** arms with nonzero gain. For the six-command switch, the corresponding correlation was **0.06**. The early-switch score ranked a rescue above a loss with pooled AUROC 0.763 on E185, 0.557 on E187 and 0.692 on E195. These comparisons include only placements where switching changes success. On E185 only one arm had both early-switch rescues and losses, and its within-arm AUROC was 0.50. The mean within-arm AUROCs on E187 and E195 were 0.513 (three arms) and 0.450 (two arms). The early-switch signal therefore has little support for distinguishing placements on the same arm.

On E195, the observed early-switch effects were −4/23, −8/24 and +10/24 completions on arms 1850102, 1850103 and 1850110 respectively. The predicted mean gains were +1.85, −2.20 and +1.90 percentage points. The two positive estimates were almost identical despite opposite actual effects. The arm ordering alone overstates how accurately the model estimated the benefit.

## Input controls

| Decision input | E185 completions | E187 completions | E195 completions |
|---|---:|---:|---:|
| Calibration command means and RMS only | 238 | 160 | 36 |
| Measured calibration response | 241 | 161 | 36 |
| Three-command descent motion (E196) | 238 | 156 | 34 |
| Calibration response and descent motion | 238 | 157 | 36 |

The descent control reproduced all 728 E196 decisions and scores. The combined model rescued two E195 failures and lost two E120 successes. For early-switch rescue-versus-loss ranking the command-summary control itself reached pooled AUROCs of 0.676 on E187 and 0.821 on E195. Measured response has yet to demonstrate a consistent incremental benefit. A prospective test would freeze this analysis and evaluate fixed, outcome-independent placement sets across additional independent arms, reporting the predicted and observed gain for each arm.

[Protocol](protocol.json) · [Per-arm results](summary.json) · [Within-arm ranking](within_arm.json) · [Predictions](predictions.json) · [Calibration measurements](measurements.json) · [Folds and model weights](folds.json) · [Eight matched replay videos](videos/index.html)

The videos show top and side projections of the recorded gripper and cube positions in all three continuations. Each clip identifies the selected branch. The renderer checks the shared trace before each switch and decodes the output video. Windows Python ran the analysis after WSL failed to start. Trajectory projections were used because Windows application control blocked the MuJoCo renderer.

