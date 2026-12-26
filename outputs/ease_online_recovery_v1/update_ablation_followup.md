# Did post-change motion estimates help E120?

This exploratory reanalysis applied the E226/E227 uninterrupted 3 mm endpoint to the saved E225 joint-3 trials. It reused all 72 arm–pose cases from 12 families. Each live or fixed condition was compared with its own unchanged trajectory under the same update rule. All conditions retained live tool-position feedback.

| Post-change motion estimate | E120 passes | Ridge passes |
|---|---:|---:|
| Continue updating | 54/72 | 45/72 |
| Hold last pre-change estimate fixed | 41/72 | 47/72 |

Updating added 13 net passes for E120 and cost ridge two. The difference between those two effects was +20.8 percentage points. A paired percentile bootstrap over the 12 whole families gave an exploratory 95% interval of +6.9 to +36.1 points (20,000 draws, seed 228). The arms could have arrived at different poses under the two estimators before the intervention. Within each estimator the live and frozen runs started from the same state and produced the same first command.

To reproduce, use the [E225 trial archives](trials/). For each estimator, calculate tool-to-target Euclidean error in mm for the 60-degree and unchanged branches, matching the suffix (live or fixed). Prepend the last four pre-change error samples to each branch and calculate a trailing five-command RMS. Count a pass if the changed-minus-unchanged RMS never exceeds 3 mm. Within each family calculate (E120 live pass rate minus E120 fixed pass rate) minus (ridge live pass rate minus ridge fixed pass rate). Average across families and resample those family differences for the interval.

The follow-up test would give both estimators the same state and measured history at the instant the joint changes. The primary comparison would repeat this four-condition contrast across joint locations on a fresh cohort with the protocol fixed before evaluation. [E225 report](report.md) · [Multi-joint tracking result](../ease_joint_location_transfer_v1/report.md)
