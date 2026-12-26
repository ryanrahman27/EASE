# E224 reproduction

Run from the repository root on an installation with the existing E120 checkpoints, MuJoCo bindings, PyTorch and OpenCV. The frozen E220 library and E222 regularization settings are also required. The completed run used native Windows because WSL had no installed distribution. File digests in the original E220 manifest include the original machine’s absolute evaluator path. Verify a byte-identical evaluator when auditing a relocated checkout.

```text
python -m examples.ease_fm.history_tracking lock
python -m examples.ease_fm.history_tracking train
python -m examples.ease_fm.history_tracking fit
python -m examples.ease_fm.history_tracking_ablation lock
python -m examples.ease_fm.history_tracking_continuation lock
python -m examples.ease_fm.history_tracking held
python -m examples.ease_fm.history_tracking_ablation run
python -m examples.ease_fm.history_tracking_continuation run
python -m examples.ease_fm.history_tracking_results
```

The primary protocol and families were fixed before fitting or evaluating. Two secondary controls were specified before inspecting held-out tracking costs. They use the existing held trajectories and fresh branch replays. The training lock identifies the fitting data, feature normalization and three frozen networks. Each held archive contains calibration joint states and tool positions, target path, estimator choices, full executed joint configurations, measured tool paths and tracking costs. Secondary online states are in the continuation directory. Videos decode against the archived states and include both sides of the predefined 5 mm episode threshold. The primary calibration travel metric sums gripper displacement between successive command endpoints. Replaying the same deterministic physics from the same state also matches within-command motion.
