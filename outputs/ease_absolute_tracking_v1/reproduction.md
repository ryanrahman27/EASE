# Reproducing E229

Use the repository root with the upstream E220–E228 inputs and E120 reference checkpoints available. The experiment ran on native Windows Python. The local locks include absolute source paths, so use the original checkout location or resolve each path against byte-identical source files.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
python -m examples.ease_fm.absolute_tracking
python -m examples.ease_fm.absolute_tracking_factors
python -m examples.ease_fm.absolute_tracking_results
python -m examples.ease_fm.absolute_tracking_report
```

The first command locks [the cohort](cases.json), [development cases](development.json), [analysis plan](protocol.json) and rollout source. It selects a comparator on the archived development arms, records the [selection](selection.json) and its hash, then evaluates all methods on fresh cases. The second command runs the two secondary incremental-ridge settings. Each command skips existing complete trial archives. Use a clean output folder to simulate again from scratch.

The third command rescans the trajectories, checks first-command identity across site forks and saves [per-trial errors](per_episode.json). It renders the first example of each observed paired outcome. It verifies each tool position against the raw archive and decodes the complete clip before saving the [manifest](videos/manifest.json). The fourth command independently rebuilds the incremental command sequence on one case per family, checks the secondary replays against the primary controls, rescans historical RMSE and writes the figure and report.

The [source snapshots](source/) and [runtime versions](runtime.json) accompany the [primary lock](lock.json). The primary archive contains each method's own approach, seven continuations, target and sensor noise. Every arm–pose calibration was replayed to check agreement, including an independent 2 ms trace. The [incremental audit](increment_audit.json) compares a stepwise recurrence against the vectorized fit.
