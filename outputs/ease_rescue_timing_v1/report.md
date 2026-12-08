# E195 · Predicting which placements need an early analytical switch

The gripper model chose the early switch for 20/21 later early-only rescues and waited for 1/13 late-only rescues. Its ranking AUROC was 0.484. On 71 fresh eligible placements, the locked gap rule correctly chose early for 6/8 and waited for 1/1.

## What counts as a rescue

All three continuations use the same calibrated simulated arm and placement. E120 either controls the entire task or switches permanently to the analytical estimator immediately after three or six completed descent commands. The interval between switch opportunities is 120 ms. Recovery, protections, phase budgets and release behavior stayed frozen. An early-only rescue requires E120 and the six-command switch to fail, with the three-command switch completing the full pick-and-place. A late-only rescue reverses the two switch outcomes. The labels express necessity relative to these two tested times.

In the broader E185 cohort, six placements needed the early switch and five needed the late switch. Five more were rescued at either time. In the later E187 cohort those counts were 21, 13 and 21. The primary timing model learned only from the 11 exclusive E185 examples across four arms. The test arm was excluded from training, feature scaling and threshold fitting. The three later fitting arms were scored by their corresponding E185 folds. E187 itself supplied no training rows.

## How the two groups approached the cube

The first decision used observations through the end of the third command. Horizontal gap is measured from the gripper center to the commanded grasp center. Closing speed is positive toward that goal. The failing switch was checked for a two-pad lift independently of full-task completion.

| Cohort | Successful switch time | Cases | Median horizontal gap | Median horizontal closing speed | Failing branch never lifted | Failing branch failed after lift |
|---|---|---:|---:|---:|---:|---:|
| E185 | early only | 6 | 15.1 mm | -46.8 mm/s | 6 | 0 |
| E185 | late only | 5 | 7.3 mm | -8.6 mm/s | 5 | 0 |
| E187 | early only | 21 | 15.6 mm | -50.6 mm/s | 20 | 1 |
| E187 | late only | 13 | 6.3 mm | -19.7 mm/s | 13 | 0 |

## Direct held-arm classification

The primary model uses the established 20 gripper-pose and velocity measurements. A second fit adds the three actual six-joint command vectors and their three measured tool displacements. Both use the E193 logistic penalty, training-only standardization and a fixed early threshold of 0.5. Only observations already available to both branches enter the predictors. The classifier’s score is conditional on the two exclusive classes. The all-placement rule below chooses a switch time on every eligible placement without knowing whether it is rescuable.

| Cohort | Features | Early-only correctly routed | Late-only correctly routed | AUROC | Mean within-arm AUROC | Average precision |
|---|---|---:|---:|---:|---:|---:|
| E185 | gripper | 6/6 | 1/5 | 0.600 | 0.528 | 0.706 |
| E185 | gripper and executed | 6/6 | 0/5 | 0.633 | 0.639 | 0.795 |
| E187 | gripper | 20/21 | 1/13 | 0.484 | 0.569 | 0.597 |
| E187 | gripper and executed | 19/21 | 2/13 | 0.366 | 0.526 | 0.547 |

The retrospective E185 gripper AUROC of 0.600 has a 95% arm-bootstrap interval of 0.278 to 1.000. Only two source arms had examples of both timing classes. The E187 gripper rule chose the successful time on 21/34 exclusive placements, the same count as always switching early. Its average within-arm AUROC was 0.569 over those three arms. Full fold membership, class counts and held-arm scores are retained.

## Locked test of a simpler gap rule

The scalar gap was identified after inspecting both archived cohorts. Its archival results are exploratory. Before running any new outcome, we fixed the direction (larger gap selects early) and per-arm threshold (midpoint of early-only and late-only median gaps on other E185 arms). The three thresholds were 6.17 mm on 1850102, 110.80 mm on 1850103, 7.56 mm on 1850110. These estimates come from sparse folds.

We then simulated 72 distinct placements on the three fitting arms, with fresh calibration seeds and matched E120, early-switch and late-switch continuations. Each arm received 12 jitters near historical early-only placements and 12 near late-only placements. Anchor families were enriched using historical outcomes; all fresh coordinates, cutoffs, fold parameters and calibration seeds were fixed before evaluation. 71 placements met the original early eligibility and contact screen; 1 were excluded. Six-command eligibility was 71/71 among included cases. The fresh set tests new placements on previously studied arms. Models still exclude the evaluation arm from fitting.

| Cohort and predictor | Early-only correctly routed | Late-only correctly routed | Ranking AUROC | Mean within-arm AUROC |
|---|---:|---:|---:|---:|
| E185 · gap | 3/6 | 3/5 | 0.533 | 0.278 |
| E187 · gap | 14/21 | 7/13 | 0.458 | 0.264 |
| Fresh · gap | 6/8 | 1/1 | 0.750 | 0.000 |
| Fresh · gripper | 7/8 | 0/1 | 0.125 | 0.000 |

Gap AUROC uses the raw distance before thresholding. On fresh placements the gap rule got seven of nine exclusive timings right. Always switching early got eight. The sole late-only rescue was on arm 1850103. The gap rule waited for it but also waited for both early-only rescues on that same arm. Its pooled AUROC of 0.750 therefore rests on a single late case and does not establish within-arm discrimination. The fresh data use previously sampled neighborhoods, and repeated jitters around an anchor are dependent.

## What happens across complete episodes

| Cohort | Eligible | E120 throughout | Always switch at 3 | Always switch at 6 | Gripper timing rule | Gap timing rule |
|---|---:|---:|---:|---:|---:|---:|
| E185 | 374 | 239 | 232 | 230 | 233 | 233 |
| E187 | 283 | 159 | 160 | 150 | 162 | 157 |
| Fresh | 71 | 36 | 34 | 24 | 33 | 31 |

Full-episode counts include placements E120 already completes and placements for which neither timing rescues the task. Prospective predictions do not get an E120-outcome or rescue-membership indicator. The full gripper model finished 33/71 fresh tasks and the gap rule finished 31/71, compared with 34/71 for the fixed early switch and 36/71 for E120. Neither timing predictor improved on the fixed early switch on fresh placements. E120 remains the baseline.

![Horizontal gap at the third command](gap_distribution.png)

The 54 three-way videos cover the compared early-only and late-only rescues. In each video E120 fails, one analytical switch succeeds, and the other fails. The renderer checked state equality through the switch, each displayed gripper and cube position and the decoded frame count.

[Success and failure videos](videos/index.html) · [Held-arm predictions](predictions.json) · [Per-arm results](summary.json) · [Gap-rule results](gap_comparison.json) · [Fresh placements and predictions](fresh/analysis_rows.json) · [Protocol](protocol.json)
