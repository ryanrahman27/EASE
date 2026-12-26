# E234 · Displacement interval and history length in adaptive IK

**Retaining more observations saved more joint travel than lengthening the displacement interval on both simulated arms.** The two changes together produced the lowest mean tracking error and travel. One-command displacements with full history passed four more paths than the combined condition.

[Paper](../../papers/ease-romoco/main.pdf) · [Replay gallery](videos/index.html) · [Per-path outcomes](paths.csv) · [Means](means.csv) · [Paired contrasts](contrasts.csv) · [Frozen protocol](protocol.json)

## Design

All four controllers used the E233 two-step controller's common servo settings. Gain was one, damping 0.15, mixing zero, ridge penalty 0.0001 and per-command discount 0.96. Each path began with the same eight probes and lasted 120 tracking commands at 25 Hz. The same noise draws were applied at matching times. Each method followed its own feedback trajectory. We crossed lag in commands (L1 or L2) with a window of 12 displacement pairs (S) or all available discounted pairs (L). Both lag choices update every command.

We ran 256 development rollouts on the 64 E232 development paths from PiperX, OpenArm, Panda and Kinova. All 64 L2L scores reproduced the E233 development archive within 10⁻⁸. L1S, L1L, L2S and L2L passed 61, 60, 62 and 64 development paths respectively. We then locked [128 new path specifications](cases.json) and controller inputs before any new test scoring. The [test lock](test_lock.json) has SHA-256 81cac80d6d4cbb1ed9218d7611f5ed3005b90c5b77c9816b05b12fd251caca15. No path hash or seed overlapped E232, E233 primary or E233 pace. The two designs were excluded from tuning, but we already knew their E233 outcomes. This is a follow-up on fresh paths.

## Test results

Each cell gives mean encoder travel in radians, mean XYZ RMSE in mm, then passes at RMSE ≤10 mm. Travel excludes calibration. Lower travel and error are better.

| Condition | UR5e (64) | iiwa 14 (64) | Both (128) |
|---|---|---|---|
| One command, 12 pairs | 4.22 / 30.76 / 4 | 4.73 / 7.43 / 50 | 4.48 / 19.09 / 54 |
| One command, full | 3.71 / 22.39 / 5 | 3.66 / 5.84 / 58 | 3.68 / 14.12 / 63 |
| Two commands, 12 pairs | 4.08 / 25.97 / 4 | 3.94 / 5.69 / 56 | 4.01 / 15.83 / 60 |
| Two commands, full | 3.51 / 20.63 / 4 | 3.28 / 5.29 / 55 | 3.39 / 12.96 / 59 |

The history change saved 0.704 rad [0.642, 0.770] averaged over lags. The lag change saved 0.379 rad [0.325, 0.433] averaged over windows. History's additional saving was 0.325 rad [0.247, 0.404]. That last contrast compares L1L against L2S and is descriptive. The lag saving shrank by 0.178 rad [0.074, 0.286] with full history. The interaction was larger on iiwa. All intervals are pointwise percentiles from 20,000 paired bootstrap draws within each arm with equal arm weights, seed 234. In the CSV, negative differences indicate less travel or lower error. Pass differences use fractions.

L2L used less travel than L1S on 63/64 paths per arm. Both travel and error fell on 57 UR5e and 54 iiwa paths. L2L gained ten passes and lost five versus L1S. Relative to L1L it saved 0.290 rad [0.222, 0.356] but had a pass difference of −3.1 percentage points [−8.6, +2.3]. Lower mean error does not guarantee more paths inside a tolerance.

## Reanalysis of E233

[Paired results](paired_e233.csv) use one-step minus two-step for continuous metrics and two-step minus one-step for pass change. Two-step used less travel on 127/128, improving both metrics on 52/64 UR5e and 28/64 iiwa paths. The E233 baseline used a discount of 0.98 and damping of 0.095. E234 cannot isolate why accuracy differed across these cohorts.

[Servo diagnostics](servo_e233.csv) count steps with any requested increment at the 0.04 rad cap. Primary UR5e fractions were 85.6% for two-step and 83.2% for accurate IK. The [representative trace](trace_e233.csv) uses seed 2330429, nearest median two-step RMSE with lower seed breaking the tie, and the coordinate with greatest target range. A descriptive time shift of 0–6 commands minimizes true XYZ error over the common last 114 samples of the primary trace. The pace traces use the same procedure after omitting the first six points. No pass metric uses shifted targets. Saturation and lag co-occur. These observations cannot identify a unique cause. The separate slower experiment doubled both time and feedback opportunities.

## Validation and replays

[Independent checks](verification.json) reconstructed all 92,160 tracking commands by batch least squares using the same probe response and joint limits. Maximum absolute difference was 1.024 × 10⁻¹³ rad. All path scores were recomputed from saved states. The [eight replays](videos/manifest.json) cover the first example of each observed L2L versus L2S pass combination per arm, including gains and losses. Each decoded to 160 frames and matched the saved tool positions at command boundaries. Frequencies in the gallery are illustrative.

## Reproduction in the original checkout

Run the following from the project root with the E233 models and environment installed. Existing trajectory archives are reused and checked. The input locks record original absolute paths. Use the supplementary analysis script for portable score verification.

```powershell
python -m examples.ease_fm.motion_factorial develop
python -m examples.ease_fm.motion_factorial freeze
python -m examples.ease_fm.motion_factorial test
python -m examples.ease_fm.motion_factorial_results
python -m examples.ease_fm.motion_paper_figures
python -m examples.ease_fm.motion_factorial_video
```
