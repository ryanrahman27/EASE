# E200 · Is the calibration rule too conservative?

This secondary analysis tests one predeclared change to the switching decision. Both positive-gain requirements use the exact same calibration scores, model, physics, eligibility screen, task controller, and matched trajectories. The zero-margin variant executes the higher-scoring analytical switch whenever it has strictly positive predicted gain. The original rule requires a gain greater than 0.05. The protocol was locked before inspecting either panel’s aggregate results.

| Panel | Starts | E120 | Original | Zero margin | Decisions changed | Extra gains / losses vs original |
|---|---:|---:|---:|---:|---:|---:|
| E198 | 104 | 72 | 72 | 71 | 22 | 0 / 1 |
| E199 | 64 | 49 | 49 | 49 | 15 | 0 / 0 |

The lower margin did not beat both comparators on both panels. Keep the five-point rule as the experimental reference and E120 as the task baseline.

Both panels are simulated six-joint fitting-family evaluations. E198 uses thirteen additional arms already represented in the original held-arm folds. E199 uses eight new physical parameter variants and shared placements, with parent-excluded coefficients. This secondary policy comparison uses the same trajectories as those two panels. It does not add independent episodes.

[Per-arm results](per_arm.csv) · [Paired choices](paired.json) · [Protocol](protocol.json) · [Matched success and failure videos](videos/index.html)
