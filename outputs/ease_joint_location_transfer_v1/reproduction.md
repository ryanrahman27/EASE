# Reproducing E227

Run the four commands from the repository root with the E120 checkpoints and the E224–E226 experiment inputs available. This run used native Windows Python with MuJoCo, NumPy, SciPy, PyTorch, Pillow and OpenCV. WSL had no installed distribution.

```text
python -m examples.ease_fm.joint_location_transfer lock
python -m examples.ease_fm.joint_location_transfer run
python -m examples.ease_fm.joint_location_verify
python -m examples.ease_fm.joint_location_results
```

The [protocol](protocol.json) and [cohort](cases.json) were locked before running the simulations. The runner verifies the existing lock, checks the upstream E226 lock and resumes at the first missing case archive. Some lock entries include the original checkout path. When moving the experiment, use the same checkout path or resolve those entries against byte-identical source files.

Each archive in `trials/` contains the calibration inputs and states, shared tracking targets and observations of sensor noise, each estimator's executed commands and tool positions, and joint positions for replay. The branch numbers are one-based joint locations. Branch 0 is the unchanged comparison. The pre-change trajectory is stored once per estimator per case.

The independent audits compare calibration paths at the physics timestep, validate individual hinge changes against separately compiled XML arm models, and replay one arm through the earlier E226 implementation. The scorer pairs each changed trajectory with its own unchanged trajectory and resamples whole arm families. The [video manifest](videos/manifest.json) records each replay's arm–pose case, joint, two outcomes, frame count and SHA-256. The four [study modules](source/) are archived alongside the outputs.
