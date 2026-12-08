# E184b | Early descent history as a switch signal

These are 48 additional, unfiltered fitting placements on the same two arms, selected prospectively after the initial fitting batch had zero positive examples. The table below evaluates the original training recipe refit with each wide-placement body excluded. Applying the original E184 coefficients directly (also excluding the evaluation body) gave 4 switches, 44/48 successes, 0 collision episodes and 43 successful placements with ≤1 mm pre-close drift.

Frozen E120 starts each episode. At two fixed points after 3 and 6 completed descent commands, the policy can switch permanently to analytical estimation. All candidates use the E180 bounded alignment recovery, calibrated bias, clearance protections and interaction caps. There are 24 fitting placements on each of two six-joint bodies.

At each checkpoint the model uses only completed joint and tool transitions: position prediction RMSE for E120 and analytical, RMS disagreement of their predictions, cumulative lateral tool travel, net downward travel, and RMS joint displacement. All features are available before the switched action. Object pose, contact, body identifier and placement identifier are excluded from these models. The controller retains its original privileged protections.

Each held-body prediction uses a separate ridge model trained on the other body at that checkpoint. The paired score rewards task success (2 points) and successful placement with ≤1 mm peak pre-close horizontal cube drift (1 point), and subtracts one point for a collision episode. A predicted gain above 0.10 triggers the first switch. Each chosen policy path is scored from its full recorded branch or its archived E180 stay-online trajectory. Calibration, physical states and task traces match exactly up to each intervention. Peak drift is measured at 40 ms endpoints.

| Policy | Task successes / 48 | Collision episodes | Successful placements with ≤1 mm drift | Total score |
|---|---:|---:|---:|---:|
| online | 44 | 0 | 43 | 131 |
| always_3 | 44 | 1 | 42 | 129 |
| always_6 | 42 | 0 | 41 | 125 |
| history_gate | 43 | 0 | 41 | 127 |
| hindsight | 48 | 0 | 46 | 142 |

The held-body gate selected 21 switches, 21 before detectable cube motion (peak pre-decision drift ≤0.000001 mm). Among the selected switches, 2 increased the paired score, 4 decreased it and 15 tied. Across the full 48 placements, 4 offered a positive-score switch at either checkpoint. The hindsight row uses the observed outcomes to select a branch and measures this ceiling.

## Before-motion ranking by held body

AUROC measures how often the model ranks a positive case above a negative case on the same body. A dash means that one class was absent. The push-risk target is baseline peak drift >1 mm. The gain target is a strictly better paired score after switching.

| Body | Descent commands | Before-motion decisions | Baseline pushes | Risk AUROC | Beneficial switches | Gain AUROC |
|---|---:|---:|---:|---:|---:|---:|
| 84000 | 3 | 24 | 1 | 0.50 | 1 | 1.00 |
| 84000 | 6 | 24 | 1 | 0.50 | 0 | — |
| 84001 | 3 | 24 | 0 | — | 3 | 0.68 |
| 84001 | 6 | 24 | 0 | — | 2 | 0.34 |

With two fitting bodies the folds test transfer in two directions. Repeated placements share morphology. Positive and negative counts determine which ranking comparisons can be interpreted. The fresh-body cases motivating the experiment did not enter the fits, thresholds or scoring.

[Paired results](paired.json) · [Held-body predictions](predictions.json) · [Verified video gallery](videos/index.html)

[Interpretation across both fitting batches](interpretation.md)
