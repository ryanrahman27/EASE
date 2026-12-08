# E190 | Do calibrated motion and joint bias interact across fitting arms?

The exact E189 winner reversal appeared in 0/32 fixed physical starts (0/2 with a sole native winner), on 0/8 placements and 0/4 arms. It appeared in both directions for 0/16 placement/seed-pair comparisons; 0 had it in one direction only. E120 remains the baseline.

## Design

Four simulated six-joint arms represent four axis families. Each arm supplied two fixed E185 pick-and-place tasks: its first broad placement and one historical controller disagreement. The original E189 arm is excluded. Each placement holds the physical parameters, home, initial cube position and target fixed across all runs. Calibration IDs 47 and 142 form the original pair; 1901 and 1902 form a fresh pair. The simulator RNG seed is 38000 plus the ID. Both IDs in each pair serve in turn as the physical recipient and the donor. There is no exchange between pairs.

After 32 probes, each fixed recipient gets its own components, the donor's calibrated motion statistics, the donor's six-joint bias, or both. Physical position, velocity, raw transition buffer and the recipient's probe record are identical across that group. A scratch simulation provides the donor components. Motion statistics continue updating; the assigned bias stays fixed. Each group retains the same E120 weights, bounded recovery, privileged geometry and contact protections, phase budgets and release logic. Both branches start with E120; the alternative switches permanently to analytical following three completed descent commands when eligible.

All 128 conditions were scored; 128 reached the eligible checkpoint. An ineligible condition falls back to E120. A separate native case-144 run reproduced the archived E185 baseline and switch traces, controller logs and simulator states exactly. Each tested swap was verified against the independently run native donor and recipient. The selection and endpoints were locked before the simulations.

## Exact reversal and factorial interaction

A reversal requires that the native sole winner fails and the former loser succeeds. In the strict E189 pattern the joint swap reverses the winner while neither single swap does. Ties count in the all-start denominator. The placement/seed-pair unit tests whether the pattern repeats under reciprocal calibration. These are repeated, deterministic comparisons on four selected fitting arms.

| Fitting arm | Fixed starts | Sole native winner | Strict pattern | Any component changed task success | Non-additive E120 / switch |
|---|---:|---:|---:|---:|---:|
| 1850102 | 8 | 1 | 0 | 3 | 1 / 2 |
| 1850104 | 8 | 0 | 0 | 3 | 3 / 0 |
| 1850110 | 8 | 1 | 0 | 8 | 4 / 3 |
| 1850115 | 8 | 0 | 0 | 0 | 0 / 0 |

Component exchange changed task completion at 4/16 broad-placement starts and 10/16 starts selected from historical disagreements. As a scoring check, the identical strict rule recovers the two original E189 reversals with native raw history on the original arm. That positive control is excluded from the new panel.

| Calibration pair | Fixed starts | Sole native winner | Strict pattern | Motion-only reversals | Bias-only reversals | Joint reversals of any kind |
|---|---:|---:|---:|---:|---:|---:|
| (47, 142) | 16 | 1 | 0 | 0 | 0 | 0 |
| (1901, 1902) | 16 | 1 | 0 | 0 | 0 | 0 |

At 14/32 starts at least one component exchange changed task success in at least one branch. On the binary task endpoint, the factorial interaction is success(both exchanged) − success(motion exchanged) − success(bias exchanged) + success(native). It was nonzero at 11/32 starts on 3/4 arms: 8 starts for E120 and 5 for the switch branch, with some overlap. This descriptive interaction on 0/1 success does not require a full reversal and can reflect threshold effects in the task. All signed per-start contrasts are saved in comparisons.json.

With native calibration only, changing the seed changed the paired success category at 3/8 placements. At 0/8, both sole winners occurred under different native seeds. The seed changes both the probe-end physical state and its inferred parameters; the within-start component comparisons isolate the latter.

| Components exchanged | E120 successes / 32 | Switch successes / 32 | E120 collision episodes | Switch collision episodes |
|---|---:|---:|---:|---:|
| native | 14 | 14 | 0 | 0 |
| motion | 12 | 13 | 2 | 4 |
| bias | 15 | 13 | 0 | 1 |
| both | 13 | 13 | 2 | 1 |

![Outcome matrix across arms, placements and seeds](outcome_panel.png)

## Placement-level results

| Arm | Placement | Initial cube XY (m) | Prior sampling | Sole native winners / 4 | Strict repetitions / 4 |
|---|---:|---|---|---:|---:|
| 1850102 | 16 | 0.3525, 0.1115 | Broad | 0 | 0 |
| 1850102 | 144 | 0.4566, 0.1315 | Historical disagreement | 1 | 0 |
| 1850104 | 32 | 0.4227, 0.1345 | Broad | 0 | 0 |
| 1850104 | 162 | 0.2793, 0.1017 | Historical disagreement | 0 | 0 |
| 1850110 | 80 | 0.2880, 0.1511 | Broad | 0 | 0 |
| 1850110 | 208 | 0.3044, 0.0884 | Historical disagreement | 1 | 0 |
| 1850115 | 120 | 0.4023, 0.0533 | Broad | 0 | 0 |
| 1850115 | 250 | 0.3051, -0.1076 | Historical disagreement | 0 | 0 |

## An individual factorial comparison

At E185 placement 144 with fresh calibration ID 1902, initial cube position, calibration-end physical state and history are shared by the following four outcomes.

| Components exchanged with ID 1901 | E120 | Analytical switch | Pre-close cube drift, E120 / switch (mm) |
|---|---|---|---:|
| native | Failure | Failure | 15.51 / 0.00 |
| motion | Success | Failure | 0.00 / 28.81 |
| bias | Success | Failure | 0.00 / 0.00 |
| both | Success | Success | 0.00 / 0.00 |

This panel tests reproducibility on named fitting placements. Shared seeds, correlated reciprocal swaps, historical enrichment and only two placements per arm limit population-level inference. The component transplants are experimental interventions using another calibration observation sequence. Task success under such a transplant does not itself specify a deployable selector.

[Synchronized videos](videos/index.html) · [Every paired outcome](outcomes.json) · [Factorial contrasts](comparisons.json) · [Both directions by seed pair](reciprocal_pairs.json)

## Historical-seed sensitivity check

The separate historical-seed check restored a verified sole native winner on each arm. The strict reversal appeared in 1/8 directions, including 0/4 selected historical starts. At placement 208, reads from donor calibration 208 flipped the sole winner from the analytical switch to E120 when starting from physical calibration 1902. The reverse swap preserved the analytical win. The bidirectional E189 pattern appeared in 0/4 supplementary pairs. [Supplementary report](historical_seeds/report.md) · [Supplementary videos](historical_seeds/videos/index.html)
