# E223 · When can a new arm reuse another arm’s motion model?

Eight noisy calibration commands were enough to decide when a stored motion model could be reused in a matched simulation of 48 arm designs. A fixed rule selected the closest stored map when its calibration residual was small and otherwise fitted a new local map from the same eight commands. On an equal mixture of familiar and altered joint layouts, this reduced mean prediction error from 2.50 to 1.83 mm against always using the library, and from 3.04 to 1.83 mm against always fitting from scratch.

| Local estimator | Original layout (mm) | Altered third joint (mm) | Equal mixture (mm) |
|---|---:|---:|---:|
| Frozen E120 reference ensemble | 3.343 | 4.602 | 3.973 |
| Native analytical | 5.387 | 5.093 | 5.240 |
| Noise-aware ridge from scratch | 3.109 | 2.974 | 3.041 |
| Closest stored map, updated with ridge | 0.516 | 4.476 | 2.496 |
| Reject poor matches and use ridge from scratch | **0.689** | **2.974** | **1.831** |
| Reject poor matches and use E120 | 0.717 | 4.602 | 2.659 |

## Design and statistical unit

Forty-eight newly sampled six-joint arm designs were each run twice. The first layout used its original joint axes. The second replaced joint 3 with a local Z axis, yielding four sequences absent from the E220 library and E181 axis catalog. The two layouts shared link lengths, masses, actuator parameters, numerical home joint angles, calibration commands, probe directions and noise draws. Numerically equal joint angles can put different layouts at different world poses. Two eight-command calibration repeats per layout give 96 histories per group. Each estimator predicted 24 tool translations conditional on measured query joint displacement from the reset home. The metric averages query squared vector error within repeat, takes its square root, then averages repeats and arms.

The rule selected the best of 24 library maps by squared residual on centered absolute calibration positions. If even that map's squared residual divided by the sensor variance exceeded 42.98, it used a fresh ridge fit. This fixed scale was motivated by nine three-coordinate measurements and an unknown XYZ intercept. It is a heuristic cutoff. No target layout label, query outcome, true kinematics or contact flag entered the rule. All parameters and the paired design were locked before the simulations. The prospective criterion required mean improvements of at least 0.10 mm and 10% over both fixed estimators with positive lower paired bootstrap bounds. Each draw preserved both layouts and both calibration repeats within each sampled design, stratified by original axis family.

The rule improved over always reusing a map by **0.665 mm**, paired 95% interval **[0.507, 0.826]**, and over always fitting from scratch by **1.210 mm [1.120, 1.296]**. Both comparisons passed. It rejected the library in 6/96 familiar and 96/96 altered-layout calibration histories. On familiar layouts, the six rejections collectively increased mean error by 0.17 mm relative to always using the library. On altered layouts, the rule equaled the from-scratch fit. The mix of layouts matters. For example, the library alone was preferable on the familiar-only cohort.

## Additional comparisons

An additional post hoc comparison allowed a single fixed mixture of the library and from-scratch predictions, including fractional weights. Even choosing the most favorable weight on all E223 outcomes yielded 2.359 mm. Choosing the weight on three families and applying it to the fourth yielded 2.448 mm versus 1.831 mm for the frozen calibration rule. This tests whether a compromise shared by every arm could explain the gain. A soft mixture whose weights change with the calibration observations remains a distinct comparator. [Constant-mixture audit](constant_blend_audit.json)

The original simulation registered forbidden calibration contact in 8/96 familiar and 48/96 altered-layout histories. A post hoc replay disabled all robot collision geometry during calibration and queries while retaining the same motors, gravity, geometry, noise, arms and estimators. Every design and repeat was rerun. The rule rejected 4/96 familiar and 88/96 altered histories. Its mixed error was **2.000 mm** versus **2.274 mm** for always using the library and **3.265 mm** for always fitting from scratch. The respective paired improvements were 0.274 mm [0.156, 0.386] and 1.265 mm [1.179, 1.351]. Contacts amplified the observed library-rejection benefit in the original scene. The replay provides a sensitivity check on the same designs. [Contact sensitivity results](contact_sensitivity/results.json)

## Contribution and next decision

This supports a narrowly scoped engineering result about how much target-arm motion is needed to decide whether to reuse a previous arm model. E120 is the frozen neural comparator. The best mixed estimator uses a data-derived library and analytical fitting. These tests measure one local pose, one specified positional noise model and six-joint kinematics in simulation. The transfer library and test poses share a template-generation procedure. No full episode, commanded-motion tracking accuracy, hardware sensor model or change of joint count was evaluated in this series.

Predictive-error-based model selection already appears in motor control, learned Jacobian fields have controlled diverse robots, and prior experience has guided rapid robot adaptation. The defensible paper direction is to quantify **when reuse pays for itself at a fixed physical calibration budget**, across held-out designs and increasingly distant layouts, with the analytical and retrieval baselines retained. Any claim to algorithmic priority requires additional evidence. [Multiple paired forward and inverse models](https://www.sciencedirect.com/science/article/pii/S0893608098000665) · [Controlling diverse robots by inferring Jacobian fields with deep networks](https://www.nature.com/articles/s41586-025-09170-0) · [Robots that can adapt like animals](https://www.nature.com/articles/nature14422)

For a prospective follow-up, train a history-conditioned estimator specifically on how well a stored map will generalize to an unprobed motion. Compare it with this fixed rejection rule, noise-aware ridge, nearest-map retrieval and continuous model averaging. Reserve robot families, probe directions and operating poses before model selection. Run matched closed-loop reach trajectories at the same calibration budget and report millimetres of tracking error, calibration travel and additional probes required to reach a predeclared accuracy. Retain these one-step results as the mechanism check.

[Locked design](lock.json) · [Paired arm definitions](pairs.json) · [All effects and intervals](results.json) · [Per-pair trials](pairs/) · [Replay of a useful and a costly rejection](videos/index.html)

## Reproduction

Run from the repository root with the archived model checkpoints. The evaluation used native Windows Python 3.10.11, PyTorch 2.11.0+cu128, MuJoCo 3.8.0 and NumPy 2.2.6. The original E220 manifest records the evaluator source by its absolute path on this machine. When auditing a relocated checkout, map that source entry to the byte-identical evaluator in the new checkout. The start-to-finish ordering below locks both E220 and E221 before opening the shared confirmation set.

```text
python -m examples.ease_fm.commissioning_frontier prepare
python -m examples.ease_fm.commissioning_frontier library
python -m examples.ease_fm.commissioning_frontier development
python -m examples.ease_fm.commissioning_frontier select
python -m examples.ease_fm.commissioning_prior lock
python -m examples.ease_fm.commissioning_frontier confirmation
python -m examples.ease_fm.commissioning_report
python -m examples.ease_fm.commissioning_noise lock
python -m examples.ease_fm.commissioning_noise run
python -m examples.ease_fm.commissioning_replays
python -m examples.ease_fm.commissioning_axis_shift lock
python -m examples.ease_fm.commissioning_axis_shift run
python -m examples.ease_fm.commissioning_contact_audit
python -m examples.ease_fm.commissioning_blend_audit
python -m examples.ease_fm.commissioning_axis_replay
```
