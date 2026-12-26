# Reproducing E228

Use the repository root, the E224–E227 experiment dependencies and the E120 reference checkpoints. This run used native Windows Python. Choose GLFW explicitly on Windows so the MuJoCo worker processes inherit the platform-compatible graphics backend.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
python -m examples.ease_fm.matched_update lock
python -m examples.ease_fm.matched_update run
python -m examples.ease_fm.matched_update_results
python -m examples.ease_fm.matched_update_video
python -m examples.ease_fm.matched_update_report
```

The [lock](lock.json) hashes the [protocol](protocol.json), [cohort](cases.json), rollout code and E227 lock before any scoring. The upstream locks refer to some source files by their original absolute paths. Use the original checkout path or resolve those entries to byte-identical files.

Each completed trial archive is written atomically in `trials/`. It contains the common prefix, full integration snapshot, calibration substeps, measured trajectory, target positions, noise draws, motion map at the handoff and all 28 continuations. Joint 0 denotes the unchanged continuation, joints 1 through 6 denote separate positive 60-degree disturbances. All four branches share the same measured prefix. During each continuation, new measurements depend on the commands actually executed.

The scorer independently recomputes each windowed error and the [handoff audit](handoff_audit.json) records the calibration, switch-state and measured-history hashes. The [video manifest](videos/manifest.json) records the four outcomes, frame count and SHA-256 digest for every clip. Source snapshots are in [source](source/).
