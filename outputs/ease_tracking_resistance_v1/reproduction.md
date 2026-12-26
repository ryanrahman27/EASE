# Reproducing E226

Run these commands from the repository root with the existing E120 checkpoints, E224/E225 inputs, MuJoCo, NumPy, SciPy, PyTorch, Pillow and OpenCV. This study used native Windows Python because WSL listed no installed distribution. The original locks record some absolute source paths; map those entries to byte-identical files when auditing a relocated checkout.

```text
python -m examples.ease_fm.tracking_resistance lock
python -m examples.ease_fm.tracking_resistance run
python -m examples.ease_fm.tracking_resistance_verify
python -m examples.ease_fm.tracking_resistance_results
```

The lock predates the simulations and specifies the cases, measurements, interventions, primary analysis and video selection. Each trial archive contains common targets, noise, calibration states and travel, plus each estimator’s executed states, tool motion and commands. Prefixes and unchanged controls are stored once per estimator. The independent calibration audit records hashes of both controllers’ identical 2 ms tool paths. The source files and video manifest accompany the results.
