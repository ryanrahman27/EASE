# E201 · Switching before approach

E198 showed zero eligible analytical rescues at either descent checkpoint. E201 tests whether an intervention immediately after calibration can change that ceiling. The new branch uses the analytical estimate from the first approach command. Joint bias, E120 action pipeline, protections, calibration and bounded recovery stay frozen. This is a timing diagnostic selected after E198. It applies to every start regardless of subsequent descent eligibility.

| Panel | Starts | E120 | Original frozen rule | Switch at start | Rescues vs E120 | Losses vs E120 | Rescues unavailable at either descent time |
|---|---:|---:|---:|---:|---:|---:|---:|
| E198 | 104 | 72 | 72 | 69 | 4 | 7 | 4 |
| E199 | 64 | 49 | 49 | 46 | 2 | 5 | 1 |

A start-only rescue requires E120 and both eligible descent alternatives (using the original fallback) to fail while the immediate switch completes pick-and-place. Every new trial was checked against the matched baseline for identical scene XML, calibration history, initial estimator and frozen joint bias. Full traces and states are under the corresponding panel and case. The per-arm table also records lift and collision counts.

The observed rescue count measures what this additional action could make possible in hindsight. A deployable selector would need to identify those cases before approach without using any of the paired outcomes.

[Per-arm CSV](per_arm.csv) · [Paired outcomes](paired.json) · [Protocol](protocol.json) · [Videos](videos/index.html)
