# E212 · Prospective comparison on fresh placements

Own-history scaling completed **10/16**, fixed 50% scaling completed **10/16**, and native E120 completed **10/16**. The two scaling rules produced identical placement outcomes on every case.

All 16 placements and their calibration seeds were saved and hashed before simulation. The panel contains eight placements on the six-joint arm studied in case 100 and four each on two other fitting arms. No outcomes were used to replace placements, tune parameters or stop early.

| Frozen condition | Placed | Grasped | Lifted | Collision episodes |
|---|---:|---:|---:|---:|
| Native E120 | 10/16 | 10/16 | 10/16 | 0/16 |
| Own-history scaling | 10/16 | 10/16 | 10/16 | 0/16 |
| Fixed 50% | 10/16 | 10/16 | 10/16 | 0/16 |

## Paired outcomes

Each comparison uses the same arm, object placement, destination, home and calibration seed in both columns. A rescue means only the second method completed the placement. A loss means only the first completed it.

| First → second | Rescues (case IDs) | Losses (case IDs) | Both placed | Both failed | Net change |
|---|---|---|---:|---:|---:|
| Native E120 → Own-history scaling | 1 (6) | 1 (4) | 9 | 5 | +0 |
| Native E120 → Fixed 50% | 1 (6) | 1 (4) | 9 | 5 | +0 |
| Own-history scaling → Fixed 50% | 0 | 0 | 10 | 6 | +0 |

## By arm

| Simulated fitting arm | Placements | Native E120 placed | Own history placed | Fixed 50% placed |
|---|---:|---:|---:|---:|
| 1850115 | 8 | 3 | 3 | 3 |
| 1850100 | 4 | 4 | 4 | 4 |
| 1850108 | 4 | 3 | 3 | 3 |

On the 16 placements with an eligible own-history decision, the per-placement median multiplier ranged from 0.500 to 0.706. Fixed scaling always used 0.500.

## Methods and verification

The unchanged E211 rule scales only the joint-5-to-world-X entry used by the clearance solver, beginning at descent command 9. The multiplier is 0.5 plus half the fraction of recent joint-5 motion unexplained by the other joints. The fixed control uses 0.5. Native E120 already learns from the recipient's motion history. Recovery, probe schedule, constraints, estimator weights, online update, bias handling, task budgets and scoring use the same code across all three conditions.

We verified the recorded outcomes against each complete task trace, equal calibration and initial estimator, exact action and simulator-state prefixes through the command before the first estimate change, and equality of the incoming nominal action on that command. Logged scaling decisions were reproduced from previously completed motions. The full state and action sequence is available for every episode.

This is a test of fresh placements and calibration seeds on three known simulation bodies. Counts are paired and descriptive. The observations are clustered by arm, and the case 100 arm carries half of the panel weight.

The gallery contains 10 phase-aligned comparisons. For each method pair and observed placement-outcome combination, the lowest case ID was selected by the locked protocol. All placements are included in the tables.

[Video gallery](videos/index.html) · [All paired outcomes](paired_outcomes.csv) · [Episode metrics](episodes.csv) · [Per-arm results](per_arm.csv) · [Pairwise contrasts](contrasts.json) · [Locked cases](cases.json) · [Protocol](protocol.json) · [Prospective lock](lock.json)
