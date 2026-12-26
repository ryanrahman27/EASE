# E220 · How much calibration does a new six-joint arm need?

All 48 confirmation bodies completed the paired simulation. Each was a new draw around one of 12 earlier body and home-pose templates in four familiar axis families. Selection used 24 separate development bodies. The prototype library used 24 other bodies with 24 labeled movements each. E120 used its existing frozen training checkpoints. Every method received the same target-body calibration observations and predicted Cartesian translation on the same 24 independently issued query movements, conditional on measured joint displacement. The mean per-arm RMS size of those query movements was 4.81 mm. This measures single-posture kinematics in simulation.

| Comparison | Candidate RMSE (mm) | Comparator RMSE (mm) | Comparator minus candidate (mm), 95% interval | Arms improved |
|---|---:|---:|---:|---:|
| Raw E120 vs best non-neural, 8 standard clean commands (primary) | 2.630 | 0.394 | -2.236 [-2.370, -2.105] | 0/48 |
| Best E120 variant vs best non-neural, orthogonal_0_32 (locked on development) | 0.048 | 0.045 | -0.003 [-0.005, -0.001] | 1/48 |
| Raw E120 vs native analytical, 8 standard clean commands | 2.630 | 2.481 | -0.149 [-0.221, -0.077] | 15/48 |
| Selected E120 variant at 8 vs best non-neural at 32, standard clean | 2.463 | 0.168 | -2.295 [-2.448, -2.149] | 0/48 |

Positive differences favor the candidate. Bounds resample complete arms within each fixed axis family, retaining both calibration repeats and all query movements. Each of the two E220 superiority tests uses a one-sided 2.5% lower tail, plus a minimum mean reduction of 0.10 mm and 10%. For the secondary 8-versus-32 comparison the lower bound must exceed −0.10 mm.

## All calibration conditions

| Schedule | XYZ noise SD (mm) | Commands | Travel (mm) | Native (mm) | E120 (mm) | Best non-neural (mm) | Best E120 variant (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| held4 | 0 | 4 | 6.0 | 3.231 | 3.245 | 0.466 | 3.181 |
| held4 | 0 | 8 | 10.3 | 2.481 | 2.630 | 0.394 | 2.463 |
| held4 | 0 | 16 | 18.7 | 1.488 | 1.931 | 0.317 | 1.543 |
| held4 | 0 | 32 | 36.7 | 0.281 | 1.295 | 0.168 | 0.379 |
| held4 | 0.5 | 4 | 6.0 | 5.141 | 3.890 | 1.010 | 3.872 |
| held4 | 0.5 | 8 | 10.3 | 5.036 | 3.152 | 0.618 | 3.135 |
| held4 | 0.5 | 16 | 18.7 | 4.522 | 2.513 | 0.561 | 2.495 |
| held4 | 0.5 | 32 | 36.7 | 2.400 | 1.801 | 0.526 | 1.743 |
| orthogonal | 0 | 4 | 9.4 | 2.087 | 1.986 | 0.337 | 1.905 |
| orthogonal | 0 | 8 | 16.7 | 0.147 | 0.885 | 0.109 | 0.173 |
| orthogonal | 0 | 16 | 31.9 | 0.053 | 0.746 | 0.051 | 0.059 |
| orthogonal | 0 | 32 | 62.0 | 0.045 | 0.750 | 0.045 | 0.048 |
| orthogonal | 0.5 | 4 | 9.4 | 2.982 | 2.701 | 0.734 | 2.701 |
| orthogonal | 0.5 | 8 | 16.7 | 2.405 | 2.040 | 0.646 | 2.040 |
| orthogonal | 0.5 | 16 | 31.9 | 1.577 | 1.508 | 0.566 | 1.484 |
| orthogonal | 0.5 | 32 | 62.0 | 1.107 | 1.181 | 0.539 | 1.073 |

Each standard target is held for four commands. The orthogonal schedule refreshes direction on each command. Travel is mean cumulative gripper travel over calibration. Both include passive motion. A command lasts 40 ms. The 0.5 mm noise condition adds independent noise to absolute XYZ positions before differencing. The analytical baseline also adapts online without a target-arm model.

The reference ensemble predicts translation. The bounded action correction, controller protections and grasp recovery were outside this measurement. No robot hardware or complete pick-and-place episodes were exercised. Methods have different offline experience. A family-matched prototype can be especially strong when the posture resembles a library example.

[Protocol](protocol.json) · [Development selection](selection.json) · [All metrics](results.json) · [Per-arm errors](per_body.json) · [E221 mechanism check](../ease_commissioning_prior_v1/report.md)
