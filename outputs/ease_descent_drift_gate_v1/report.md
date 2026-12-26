# E213 · Gripper motion before scaling on placements 4 and 6

A live history gate preserved the successful native grasp on E212 placement 4 and the scaling rescue on placement 6. Both full gate episodes placed the cube without a collision. The gate was designed after inspecting this pair.

## First divergence

Native, own-history scaling and fixed half scaling had identical state and action prefixes through descent command 8. We aligned shared descent commands by phase index and measured actual world-frame grasp-center displacement over each 40 ms interval. The first changed action and the first changed gripper motion were command 9 for both scaling variants and placements.

| Placement | Scaling rule | Step difference at command 9 (mm) | Scaled minus native world X, Y, Z displacement (mm) | First 1 mm pose separation | First 5 mm |
|---|---|---:|---|---:|---:|
| 4 | Always scale from command 9 | 0.262 | +0.127, -0.200, +0.112 | 11 | 22 |
| 4 | Fixed half scale | 0.293 | +0.143, -0.223, +0.126 | 11 | 21 |
| 6 | Always scale from command 9 | 0.213 | -0.194, +0.088, +0.001 | 12 | 23 |
| 6 | Fixed half scale | 0.257 | -0.234, +0.105, +0.002 | 11 | 19 |

Positive Z means less downward travel. On placement 4 the first own-history correction reduced descent by 0.112 mm. The largest issued-joint changes were J5 (−2.84 mrad) and J4 (+1.29 mrad). On placement 6 the first correction was almost entirely horizontal and changed J5 by +4.15 mrad. It initially increased the horizontal cube gap by roughly 0.06 mm. The useful effect emerged later in the closed-loop trajectory.

Before closing on placement 4, scaling left the gripper at 260.18 mm height versus 254.71 mm for native E120, with similar horizontal gaps (8.63 and 8.98 mm). Neither pad touched during scaled closing. Native reached both pads. On placement 6, scaling reduced the pre-close horizontal cube gap from 23.18 to 3.66 mm, and the maximum pad count during closing rose from one to two.

![Descent trajectories on the two diagnostic placements](first_motion.png)

## Decision available before command 9

Measure the net world-frame displacement of the gripper over descent commands 1–8. Enable the frozen E211 scaling rule for the rest of descent when three times the horizontal travel exceeds the downward travel (with a 1 mm floor on the downward denominator). Otherwise use native E120. No cube pose, placement identifier, donor trace, or observation after command 8 enters this choice. The rule uses a single decision for the episode.

| Placement | Horizontal travel | Downward travel | Ratio | Decision | Full task |
|---|---:|---:|---:|---|---|
| 4 | 5.31 mm | 53.19 mm | 0.100 | Keep native | Placed |
| 6 | 16.41 mm | 35.24 mm | 0.466 | Scale | Placed |

The earlier 4.51 mm and 18.13 mm horizontal cube gaps at command 8 describe target alignment. The gate uses horizontal travel since descent entry, which can be measured without the cube's position.

## Task-level comparison

| Cohort | Native E120 | Unconditional scaling | History gate | Gate selected scaling |
|---|---:|---:|---:|---:|
| E212 development placements | 10/16 | 10/16 | 11/16 | 6/16 |
| E213 fresh same-arm placements | 0/12 | 0/12 | 0/12 | 8/12 |

On the 16 E212 development placements, the retrospective gate selects between two exact archived continuations. We additionally executed it live on placements 4 and 6. On the 12 fresh placements, all three conditions ran to completion with identical calibration seeds within each placement. We locked the fresh coordinates, seeds, gate and scoring before running any fresh episode and retained every start.

| Fresh comparison | Rescued case IDs | Lost case IDs |
|---|---|---|
| Native E120 → Always scale from command 9 | None | None |
| Native E120 → History gate | None | None |
| Always scale from command 9 → History gate | None | None |

Native and unconditional scaling differed in placement outcome on 0 of the 12 fresh cases. Even choosing the better branch after seeing its outcome could place only 0/12. This puts a ceiling on what this particular gate could achieve on this panel.

Fresh Native E120 episodes recorded 1 grasps, 1 lifts and 2 forbidden collisions.

Fresh Always scale from command 9 episodes recorded 1 grasps, 1 lifts and 3 forbidden collisions.

Fresh History gate episodes recorded 1 grasps, 1 lifts and 3 forbidden collisions.

We verified calibration and pre-intervention states for each pair and checked every state, action, task trace and terminal estimator of all 14 live gated episodes against the branch selected by the history rule. E120, recovery, clearance protections, probes, task budgets and scoring stayed frozen; online estimates continued to update on each recipient's own history.

[Paired videos](videos/index.html) · [Command-by-command motion](motion.csv) · [First events](first_events.json) · [Decisions by placement](decisions.csv) · [Episode outcomes](episodes.csv) · [Paired contrasts](contrasts.json) · [Locked protocol](protocol.json) · [Fresh placements](fresh_cases.json)

The 6 videos include both original divergence replays, both live focal decisions, and the first fresh episode in each observed combination of native outcome, scaled outcome and gate choice. Complete simulator states are saved for every new episode.
