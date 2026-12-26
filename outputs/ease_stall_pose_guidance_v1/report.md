# E205 · Can a grasp-ready posture help a stalled descent?

Exact-model joint guidance issued commands on 1/168 placements, rescued 0 complete tasks and lost 0 relative to E120. Of the 29 original no-grasp cases, 0 grasped and 0 completed.

E202 verified that static, collision-free grasp-ready configurations exist for all 29 failures. E205 tests whether a limited joint-space motion toward such a pose helps the actual frozen controller. The candidate receives no future trajectory, prior outcome or successful counterpart as input. It uses exact MuJoCo geometry and a Jacobian and therefore measures what model-assisted guidance can do under the research simulator. It is a privileged diagnostic.

At descent command 49 the candidate can attempt one search. 34 searches ran, 1 produced a usable pose, and 1 placements received at least one candidate command. 130 native trajectories were exactly reused because the trigger could not fire. Any other replay without an issued command was checked for exact trace equality. All active runs reproduced the original calibration, initial estimator and complete pre-intervention trace. Original projection, recovery routing, aperture readiness and phase budgets remain in control.

| Panel | Starts | Guided | E120 completions | Candidate completions | Rescues / losses | Grasps original → candidate | Collisions original → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| E198 | 104 | 1 | 72 | 72 | 0 / 0 | 77 → 78 | 17 → 17 |
| E199 | 64 | 0 | 49 | 49 | 0 / 0 | 55 → 55 | 5 → 5 |

The diagnostic missed the predeclared net-success and collision criteria on at least one panel. Retain the original E120 and recovery as baseline.

[Protocol](protocol.json) · [Outcomes](paired.json) · [Per-arm CSV](per_arm.csv) · [Success and failure videos](videos/index.html)
