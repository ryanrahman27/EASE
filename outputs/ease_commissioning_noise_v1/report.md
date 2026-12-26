# E222 · Noise robustness after eight calibration commands

The frozen E120 reference ensemble reduced local translation prediction error by 39.4% against the project's native analytical estimator on 48 fresh simulated arms. It improved on every arm. Accounting for position noise directly in analytical estimation eliminated this advantage. A library of motion maps from other arms gave the lowest error on these four familiar layouts.

| Estimator | Gripper translation RMSE (mm) | E120 improvement (mm), paired 95% interval | Arms with lower E120 error |
|---|---:|---:|---:|
| Native analytical | 5.235 | +2.065 [1.797, 2.341] | 48/48 |
| E120 reference ensemble | 3.170 | — | — |
| Tuned ridge on increments | 3.109 | −0.060 [−0.152, 0.030] | 23/48 |
| Tuned ridge on absolute positions | 2.989 | −0.180 [−0.278, −0.081] | 14/48 |
| Prototype plus ridge on increments | 0.591 | −2.579 [−2.739, −2.422] | 0/48 |
| Prototype plus ridge on absolute positions | 0.511 | −2.658 [−2.828, −2.488] | 0/48 |

E220 identified this noise condition while testing two schedules, two noise levels and four budgets. E222 fixed one comparison before generating any confirmation outcomes. Each of 48 independently perturbed six-joint arms supplied two eight-command calibration histories and 24 common query movements at one home pose. The sampled geometry and home pose varied around 12 prior templates. Each calibration history contained two small joint targets, each held for four 40 ms commands. Independent Gaussian noise with 0.5 mm standard deviation was added to each absolute tool coordinate. Joint measurements and query labels were clean. Query scoring used measured joint displacement. The engineering threshold required at least 0.10 mm and 10% mean improvement and a positive lower one-sided 97.5% bootstrap bound. Resampling used complete arms within four fixed axis families.

Differencing adjacent position readings uses an interior noise sample twice with opposite signs. The native estimator fits those differences. The noise-aware estimator fits absolute positions after subtracting their mean to allow an unknown origin. Ridge strength was selected on the 24 E220 development arms. The prototype method selects a motion map from 24 separate library arms by its agreement with calibration and updates it using the new measurements. Both analytical controls can operate on a new arm without its kinematic model. The E120 ensemble and library methods have different offline data budgets.

The native comparison met the predefined threshold. The comparison against noise-aware ridge failed it. The experiment establishes robustness relative to the deployed estimator in this noise regime. It does not establish a neural-specific advantage or a pick-and-place improvement.

[Locked design and regularization strengths](lock.json) · [All comparisons](results.json) · [Per-arm trials](trials/) · [Two calibration replays](videos/index.html) · [Changed joint layouts in E223](../ease_commissioning_axis_shift_v1/report.md)
