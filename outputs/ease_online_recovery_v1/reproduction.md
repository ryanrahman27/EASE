# Reproducing E225

Run from the repository root with the E120 checkpoints, archived E222 and E224 inputs, NumPy, SciPy, PyTorch, MuJoCo and OpenCV. The completed run used native Windows Python because WSL listed no installed distributions. The historical input and experiment locks record absolute paths for some source files. A relocated checkout needs those paths mapped to byte-identical files.

```text
python -m examples.ease_fm.online_recovery lock
python -m examples.ease_fm.online_recovery run
python -m examples.ease_fm.online_recovery_handoff lock
python -m examples.ease_fm.online_recovery_handoff run
python -m examples.ease_fm.online_recovery_handoff analyze
python -m examples.ease_fm.online_recovery_verify
python -m examples.ease_fm.online_recovery_results
```

The primary protocol and all simulation seeds were fixed before running the main cohort. The secondary identical-state handoff was specified while primary simulations were in progress and before inspecting primary recovery scores. Both studies retained every locked case. The trial archives contain shared calibration, one first loop per estimator and each executed second-loop branch. A suffix of `fixed` denotes a motion estimate held at its pre-change value. The video manifest includes episode identifiers, decoded frame counts and hashes.
