# E203 · Lower approach waypoint under frozen E120 recovery

Lowering only the approach waypoint by 30 mm rescued 3 complete tasks and lost 11 on 168 matched placements. Of the original 29 no-grasp failures, 2 grasped and 0 completed the full task.

The candidate changes the Cartesian approach target from 330 mm to 300 mm. The descent and closing goals, all phase budgets, estimator weights, home configurations, calibration seeds, contact protections and recovery code are unchanged. Each new rollout matched the corresponding native initial estimator, full calibration history, frozen bias and model XML. The intervention was specified after diagnosing existing failures and before simulating any alternate outcomes. These are fitting-family results from previously studied placements.

| Panel | Starts | Original completions | Lower completions | Rescues / losses | Grasps original → lower | Collisions original → lower |
|---|---:|---:|---:|---:|---:|---:|
| E198 | 104 | 72 | 68 | 2 / 6 | 77 → 76 | 17 → 18 |
| E199 | 64 | 49 | 45 | 1 / 5 | 55 → 52 | 5 → 4 |

The candidate missed the predeclared promotion criterion of a positive completion gain on each panel without an increase in collisions on either. Retain the original approach as baseline.

[All paired outcomes](paired.json) · [Per-arm CSV](per_arm.csv) · [Full summary](summary.json) · [Matched success and failure videos](videos/index.html)
