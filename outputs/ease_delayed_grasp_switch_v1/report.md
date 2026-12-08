# E194 · Waiting three more descent commands before switching

E185 retained 5/11 original analytical rescues after waiting. The six-command warning caught 9/13 grasp losses and blocked 1/10 rescues still available. E187 retained 21/42 original analytical rescues after waiting. The six-command warning caught 19/38 grasp losses and blocked 17/34 rescues still available.

We compared a permanent analytical switch after three descent commands with the same switch after six. Three more commands cost 120 ms. The arm continued under online E120 during the wait. E120, recovery, geometry protections, release behavior and phase budgets were frozen.

## Matched placements and labels

The full denominator is the 657 E193 fitting placements with a contact-free prefix at the early decision. The 16-arm E185 set had archived three- and six-command continuations. We ran the missing later continuations on the three-arm E187 set. Each eligible six-command run reproduced the E120 calibration, full recorded prefix, and every joint position and velocity through the decision. An unavailable late decision retains E120. Neither object displacement nor contact status is used by the warning rule.

A grasp loss means E120 completes pick-and-place and the switched branch never achieves a two-pad lift above 0.275 m. An analytical rescue means switching completes the task on a placement where E120 fails. These are paired labels for a particular switch time. The table follows individual early rescues through the later switch.

| Placements | Eligible at 6 | Contact during wait | Grasp losses at 3 → 6 | Rescues at 3 | Still rescued at 6 | Lost during wait | Newly rescued at 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E185 (374) | 374 | 2 | 11 → 13 | 11 | 5 | 6 | 5 |
| E187 (283) | 283 | 2 | 39 → 38 | 42 | 21 | 21 | 13 |

## Does waiting reveal which switch will lose the grasp?

Each checkpoint model uses measured gripper pose relative to the commanded pick goal and motion over the preceding 120 ms. A timing control uses early measurements to predict the exact same six-command outcomes. A secondary model uses both windows to retain the full 240 ms of observed descent. Inputs exclude candidate actions and outcomes. All models use the same L2-regularized logistic fit, training-fold standardization and test-arm exclusion as E193. E187 uses the E185 fold excluding the entire corresponding arm and never enters training. The early gripper scores and thresholds reproduced E193 to 1e-12.

Loss-versus-rescue AUROC counts how often a loss receives a higher warning score than a rescue. Overall AUROC and average precision (AP) include all eligible placements. Within-arm AUROC averages arms with both classes equally.

| Cohort | Decision and measurements | AUROC | AP | Within-arm AUROC | Loss-versus-rescue AUROC | AUROC on common contact-free subset |
|---|---|---:|---:|---:|---:|---:|
| E185 | Switch at 3, measure at 3 | 0.696 | 0.063 | 0.599 | 0.645 | 0.694 |
| E185 | Switch at 6, measure at 3 | 0.497 | 0.047 | 0.490 | 0.608 | 0.495 |
| E185 | Switch at 6, measure at 6 | 0.656 | 0.078 | 0.641 | 0.715 | 0.655 |
| E185 | Switch at 6, use both windows | 0.631 | 0.123 | 0.574 | 0.692 | 0.629 |
| E187 | Switch at 3, measure at 3 | 0.662 | 0.301 | 0.468 | 0.602 | 0.660 |
| E187 | Switch at 6, measure at 3 | 0.595 | 0.167 | 0.404 | 0.554 | 0.595 |
| E187 | Switch at 6, measure at 6 | 0.602 | 0.243 | 0.390 | 0.503 | 0.600 |
| E187 | Switch at 6, use both windows | 0.608 | 0.216 | 0.371 | 0.483 | 0.607 |

For E185, the paired 95% arm-bootstrap interval for the change in six-command loss-versus-rescue AUROC with updated measurements was -0.167 to +0.329. This resamples whole test arms with predictions fixed. Bootstrap results include the number of draws containing both outcomes.

On identical six-command outcomes, updating the gripper measurements improved loss-versus-rescue AUROC from 0.608 to 0.715 on E185. On the later E187 placements it fell from 0.554 to 0.503. Using both motion windows gave 0.483 on E187. The later observed motion therefore helped distinguish the two outcomes in the broader cohort only.

## What the warnings would do in a full episode

A warning retains E120. With no warning, the arm switches at the stated checkpoint. The primary cutoff is the 75th percentile of the training scores. A second cutoff is at least that high and strictly above every rescue score in that training fold. It tests whether protecting all training rescues carries over to held arms. There was no test-set threshold search.

| Cohort | Decision | Cutoff | Caught / missed grasp losses | Blocked / available rescues at decision | Original early rescues realized | Task completions |
|---|---|---|---:|---:|---:|---:|
| E185 | E120 throughout | — | — | — | 0 / 11 | 239 / 374 |
| E185 | Switch at 3, measure at 3 | Always switch | 0 / 11 | 0 / 11 | 11 / 11 | 232 / 374 |
| E185 | Switch at 3, measure at 3 | Training upper quarter | 7 / 4 | 4 / 11 | 7 / 11 | 236 / 374 |
| E185 | Switch at 3, measure at 3 | Protect training rescues | 3 / 8 | 4 / 11 | 7 / 11 | 231 / 374 |
| E185 | Switch at 6, measure at 6 | Always switch | 0 / 13 | 0 / 10 | 5 / 11 | 230 / 374 |
| E185 | Switch at 6, measure at 6 | Training upper quarter | 9 / 4 | 1 / 10 | 5 / 11 | 239 / 374 |
| E185 | Switch at 6, measure at 6 | Protect training rescues | 5 / 8 | 1 / 10 | 5 / 11 | 234 / 374 |
| E185 | Switch at 6, use both windows | Training upper quarter | 5 / 8 | 2 / 10 | 5 / 11 | 234 / 374 |
| E185 | Switch at 6, use both windows | Protect training rescues | 4 / 9 | 2 / 10 | 5 / 11 | 232 / 374 |
| E187 | E120 throughout | — | — | — | 0 / 42 | 159 / 283 |
| E187 | Switch at 3, measure at 3 | Always switch | 0 / 39 | 0 / 42 | 42 / 42 | 160 / 283 |
| E187 | Switch at 3, measure at 3 | Training upper quarter | 25 / 14 | 21 / 42 | 21 / 42 | 164 / 283 |
| E187 | Switch at 3, measure at 3 | Protect training rescues | 25 / 14 | 18 / 42 | 24 / 42 | 167 / 283 |
| E187 | Switch at 6, measure at 6 | Always switch | 0 / 38 | 0 / 34 | 21 / 42 | 150 / 283 |
| E187 | Switch at 6, measure at 6 | Training upper quarter | 19 / 19 | 17 / 34 | 10 / 42 | 152 / 283 |
| E187 | Switch at 6, measure at 6 | Protect training rescues | 19 / 19 | 15 / 34 | 12 / 42 | 154 / 283 |
| E187 | Switch at 6, use both windows | Training upper quarter | 21 / 17 | 17 / 34 | 10 / 42 | 155 / 283 |
| E187 | Switch at 6, use both windows | Protect training rescues | 21 / 17 | 16 / 34 | 11 / 42 | 155 / 283 |

“Blocked” counts rescues still available at the chosen checkpoint. The original-rescues column also charges the strategy for rescue opportunities that disappeared during the wait. Other task losses after a lift are included in completion counts. These fitting cohorts have different placement distributions. E187 concentrates difficult neighborhoods from three previously selected fitting arms.

![Grasp protection and original rescue retention](rescue_tradeoff.png)

With the primary cutoff the delayed rule matched E120 at 239 completions on E185 and completed seven fewer tasks on E187 (152 versus 159). Only 10 of the 42 original E187 rescues were realized after both waiting and applying the warning. The cutoff designed to spare every training rescue still blocked 15 of the 34 available late rescues on E187. These results support retaining E120 as the baseline.

## Artifacts

The 12 synchronized videos show E120, switching at three, and switching at six on the same placement. Each displayed gripper and cube pose was checked against the trial record, and every video was decoded to verify its frame count.

[Success and failure videos](videos/index.html) · [Metrics and decisions](summary.json) · [Per-placement predictions](predictions.json) · [Fold parameters](folds.json) · [Protocol](protocol.json)
