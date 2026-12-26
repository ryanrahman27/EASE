# E233 supplementary data

This archive supports the E233 figures and outcomes in *How Much Motion Does It Take to Track a Path on an Unfamiliar Arm?* It contains analysis data and command replays. Simulator assets, solver dependencies, raw states and the separate E225–E232 archives remain in the research checkout.

After extraction, open `outputs/ease_efficient_ik_v1/videos/index.html` for the main experiment or `outputs/ease_efficient_ik_v1/pace/videos/index.html` for the timing comparison. The galleries sample paired outcomes. They are not random samples.

## Data guide

Files are relative to `outputs/ease_efficient_ik_v1`. The main and pace experiments have separate case lists, protocols, results, CSVs and per-episode JSON files. Each CSV uses one row per seed, controller and duration. Join on seed within experiment, keeping the two durations paired. All arms except UR5e and iiwa14 were development designs. Use the mean of per-path RMSEs, not the pooled mean squared error. Travel is summed absolute changes across joint angles sampled at 25 Hz during tracking. A 1 in the passed column denotes RMS position error at or below 10 mm.

| Code | Controller |
|---|---|
| short | One-step ridge, 12 transitions |
| memory | Two-step discounted ridge |
| measured | Model Jacobian with moderate calibration errors and external tool feedback |
| exact | Accurate model Jacobian with external tool feedback |
| same_servo | One-step estimator with two-step servo settings |
| legacy | Previous per-arm E232 adaptive controller |

Each E233 development file contains the error and travel for each setting in dev_lock.json, in grid order. The selected settings and trade-off points appear in selection.json. Bootstrap draws resample paired paths within each fixed design. The pace cohort was specified after the main study. Each pace path includes 120 shared waypoints, plus 120 interpolated midpoints in the longer condition. The timing figure uses common waypoints and the table uses full trajectories.

## Regenerating figures

From the extraction root, run `python papers/ease-motion/figures.py` with NumPy and Matplotlib installed. The script writes the PDF figures beside itself. The separate LaTeX archive includes these figures prebuilt.
