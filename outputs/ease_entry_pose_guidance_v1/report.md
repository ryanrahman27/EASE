# E206 · Grasp-posture guidance at descent command 1

Exact-model joint guidance issued commands on 131/168 placements, rescued 7 complete tasks and lost 8 relative to E120. Of the 29 original no-grasp cases, 0 grasped and 0 completed.

E202 verified that static, collision-free grasp-ready configurations exist for all 29 failures. This study tests whether a limited joint-space motion toward such a pose helps the actual frozen controller. The candidate receives no future trajectory, prior outcome or successful counterpart as input. It uses exact MuJoCo geometry and a Jacobian and therefore measures what model-assisted guidance can do under the research simulator. It is a privileged diagnostic.

At descent command 1 the candidate can attempt one search. 167 searches ran, 131 produced a usable pose, and 131 placements received at least one candidate command. 0 native trajectories were exactly reused because the trigger could not fire. Any other replay without an issued command was checked for exact trace equality. All active runs reproduced the original calibration, initial estimator and complete pre-intervention trace. Original projection, recovery routing, aperture readiness and phase budgets remain in control.

| Panel | Starts | Guided | E120 completions | Candidate completions | Rescues / losses | Grasps original → candidate | Collisions original → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| E198 | 104 | 76 | 72 | 72 | 3 / 3 | 77 → 81 | 17 → 18 |
| E199 | 64 | 55 | 49 | 48 | 4 / 5 | 55 → 55 | 5 → 7 |

The diagnostic missed the predeclared net-success and collision criteria on at least one panel. Retain the original E120 and recovery as baseline.

[Protocol](protocol.json) · [Outcomes](paired.json) · [Per-arm CSV](per_arm.csv) · [Success and failure videos](videos/index.html)

[Direct paired comparison against guidance at command 49](timing_comparison.json)
