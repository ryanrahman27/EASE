# E187 | Can candidate actions distinguish rescues from losses on the same arm?

The study collected 288 fresh fitting placements across three six-joint simulation arms. 21 placements were clean rescues, and 41 lost an E120 success when switched. 3 arms exhibited both. Across those arms, rescue-versus-loss concordance was 43.8% with candidate actions, 39.4% with motion history and tool-to-goal error, and 36.5% with motion history alone. A constant score gets 50%.

The earlier E186 ranking of 77.8% pooled rescues and losses across fitting arms. On the new placements the action model ordered clean rescues above losses 43.8% of the time within arms, averaging each arm equally. The fixed rule selected 5 of the 21 clean rescues, concentrated on 1 arm. The data support using online E120 as the reference and treating the usefulness of these candidate-command features as arm-dependent.

The fixed action-aware rule completed 162/288 tasks against 159/288 for E120. It gained 6 tasks and lost 3. These placements were deliberately sampled near prior outcome changes; observed rates describe this fitting distribution.

## Protocol

E120 controls every approach. After three completed descent commands, the alternative switches permanently to the analytical estimator. Both continuations run to the original task endpoint using the same bounded recovery, phase limits, clearance protections, probe and release rules. For eligible decisions we checked exact common state and trace prefixes, identical calibration, and the same pre-action state and sufficient statistics. The controller still has privileged geometry. The scoring features use the two available protected commands and measured history. Cube drift and future motion enter labels only.

Before collection, we froze the E186 history, history-plus-state, and history-plus-state-and-actions models and their threshold (>0.10). Each model was originally fit on other arms. No new outcomes entered model fitting. New simulator placements retained the arms, home configurations and pick-and-place task. Each arm received 12 rescue-neighborhood, 12 loss-neighborhood or proxy, 6 boundary and 2 broad placements per batch. Sampling could use earlier outcome locations; new placements never duplicated a previous XY on the same body. Every accepted placement counts, including ties. The stopping rule required at least three new clean rescues and three new losses on each arm, with a cap of three batches.

Completed 3 batches. The coverage target was not reached before the collection cap. 288 decisions were eligible to switch.

## Ranking within each arm

A clean rescue requires an E120 failure and >1 mm pre-close lateral cube drift, followed by a successful collision-free switch with ≤1 mm drift. Cube movement through the decision must be ≤0.000001 mm. A loss means E120 succeeded and switching failed. Each rank statistic compares every rescue with every loss on that same body. Tied scores receive half credit. The primary mean weights informative bodies equally.

| Arm | Placements | All switch gains | Clean rescues | Switch losses | Rescue–loss comparisons | History | History + state | History + state + actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1850102 | 96 | 7 | 2 | 12 | 24 | 41.7% | 37.5% | 0.0% |
| 1850103 | 96 | 18 | 6 | 26 | 156 | 34.6% | 50.0% | 46.8% |
| 1850110 | 96 | 17 | 13 | 3 | 39 | 33.3% | 30.8% | 84.6% |

Adding the candidate commands improved the within-arm ordering over the state control on 1 of 3 informative arms. Omitting one arm at a time, the difference in mean concordance ranged from -20.4 to +25.3 percentage points. This sensitivity analysis holds the pretrained scores fixed.

| Equal-arm mean concordance | Informative arms | History | History + state | History + state + actions |
|---|---:|---:|---:|---:|
| Clean rescues vs losses | 3 | 36.5% | 39.4% | 43.8% |
| All task gains vs losses | 3 | 39.4% | 41.7% | 56.4% |
| One-to-one matches within 10 mm | 3 | 69.4% | 27.8% | 38.9% |
| Placements sharing an ancestral sampling anchor | 3 | 44.4% | 38.2% | 35.1% |

The local comparison uses 8 distinct rescue–loss pairs. It maximizes the number of one-to-one same-arm matches within 10 mm initial XY distance, then minimizes total distance. The shared-anchor check compares placements descended from any common sampling anchor. Neighboring placements and repeated pair comparisons are dependent; pair counts should not be treated as independent replications. Inference is limited to the three deliberately chosen fitting arms.

## Decisions on all placements

| Policy | Switches | Completed tasks | Tasks gained | Tasks lost | Clean rescues selected | Collision episodes | New pushes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online E120 | 0 | 159 | 0 | 0 | 0 | 35 | 0 |
| Always switch | 288 | 160 | 42 | 41 | 21 | 41 | 44 |
| History alone | 0 | 159 | 0 | 0 | 0 | 35 | 0 |
| History + tool-to-goal error | 4 | 159 | 0 | 0 | 0 | 34 | 1 |
| History + tool-to-goal error + candidate actions | 32 | 162 | 6 | 3 | 5 | 31 | 6 |

## Collection and placement effects

| Batch | Arm | New clean rescues | New lost successes |
|---:|---|---:|---:|
| 1 | 1850102 | 2 | 6 |
| 1 | 1850103 | 1 | 8 |
| 1 | 1850110 | 4 | 0 |
| 2 | 1850102 | 0 | 3 |
| 2 | 1850103 | 1 | 9 |
| 2 | 1850110 | 5 | 2 |
| 3 | 1850102 | 0 | 3 |
| 3 | 1850103 | 4 | 9 |
| 3 | 1850110 | 4 | 1 |

| Arm | Rule switches | E120 successes | Action-rule successes | Task gains / losses |
|---|---:|---:|---:|---:|
| 1850102 | 14 | 55 | 54 | 1 / 2 |
| 1850103 | 4 | 50 | 49 | 0 / 1 |
| 1850110 | 14 | 54 | 59 | 5 / 0 |

![Three frozen scores for rescues and losses on each fitting arm](same_arm_scores.png)

## Closest opposite outcomes

Each displayed pair comes from the one-to-one spatial match. XY distance measures the difference between initial cube placements, not controller state. The tool approach and earlier descent history can differ across placements. A score above 0.10 selects the analytical switch.

| Arm | Rescue / loss placement | XY distance (mm) | Action score, rescue / loss | History + state score, rescue / loss |
|---|---:|---:|---:|---:|
| 1850102 | 25 / 198 | 4.66 | -0.112 / 0.004 | -0.099 / -0.095 |
| 1850103 | 47 / 142 | 0.49 | -0.197 / -0.099 | -0.095 / -0.035 |
| 1850110 | 269 / 160 | 0.84 | -0.016 / -0.016 | -0.022 / -0.028 |

[All paired placements and frozen scores](scored_placements.json) · [Matched neighbors](local_pairs.json) · [Success and failure replays](videos/index.html)

The saved models, protocol, batch manifests and source snapshots are in this experiment directory. Each baseline retains its executed states, trial and control log in `online`. Each matched continuation is under `case_i/after_3`; case numbers are local to E187. The video gallery includes every new placement where task completion differed between the two controllers.
