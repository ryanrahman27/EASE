# E218 · Calibration link clearance and complete pick-and-place

**Fresh placement 7 passed the full task with a mirrored calibration probe.** A four-command preview detected the unsafe movement before command 13. Reflecting the target about the calibration home retained the original probe amplitude and changed commands 13–16. Command 17 then cleared the table on its normal feedback command. E120 received the measured responses of the modified trajectory.

## Placement 7

| Calibration rule | Changed commands | Commands with calibration contact | Minimum calibration gap | Later commands with forbidden contact | Final cube XY error | Strict score |
|---|---|---:|---:|---|---:|---|
| E217 parent | — | 4 | -0.023 mm | None | 4.38 mm | Fail |
| Single command, 0.10 mm | 14, 15, 16 | 0 | 0.097 mm | 6 approach, 1 descend | 2.59 mm | Fail |
| Single command, 0.01 mm | 14, 15, 16 | 0 | 0.002 mm | 5 approach, 1 descend | 1.11 mm | Fail |
| Four-command offset | 13, 14, 15, 16 | 0 | 0.100 mm | 6 approach, 1 descend, 22 lower, 2 release | 2.76 mm | Fail |
| Mirrored four-command probe | 13, 14, 15, 16 | 0 | 0.351 mm | None | 1.28 mm | Pass |

The minimum signed gap is taken over all six arm links and all 32 calibration intervals at 2 ms resolution. Negative values indicate penetration. The archived episode contacted the tabletop with links 1 and 2 during commands 14–17. Every guard removed those contacts. The first three variants later registered forbidden contacts and retained a failure under the original scorer. The mirrored variant grasped, lifted and released the cube, which settled at 214.928 mm height. Its final XY error was 1.28 mm (25 mm tolerance).

## Previous successes

The two archived E217 task controllers remain distinct. The pad branch previously placed fresh 2 and 5 plus the six earlier controls. The release branch previously placed the same six controls. Each guard was run on both branches wherever an earlier success existed.

| Guard | Pad branch retained | Release branch retained | Distinct previous successes retained | Entire control replays exactly matched |
|---|---:|---:|---:|---:|
| Single command, 0.10 mm | 8/8 | 6/6 | 8/8 | 14/14 |
| Single command, 0.01 mm | 8/8 | 6/6 | 8/8 | 14/14 |
| Four-command offset | 8/8 | 6/6 | 8/8 | 14/14 |
| Mirrored four-command probe | 8/8 | 6/6 | 8/8 | 14/14 |

The eight placements are fresh 2, 3, 5, 6 and 10, and historical 0, 2 and 4. Tests reused archived seeds, task budgets, E120 weights and recovery behavior. The calibrated estimate and bias were recomputed from the executed physical calibration; the bias remained frozen throughout the task. The replay audit checks the complete trial, commands and saved states on every unchanged control.

## Interpretation

This was an exploratory comparison on one known six-joint fitting arm. Preventing calibration contact was sufficient to remove the original failure event. The downstream score also depended on which safe excitation was used. Mirroring retained the prescribed excitation amplitude and led to collision-free task execution on this placement. These trials do not establish that preserving amplitude alone caused the improvement or that the guard transfers to a new arm.

[Protocol](protocol.json) · [Paired outcomes](paired_outcomes.json) · [Calibration measurements](calibration_replays.json) · [Videos](videos/index.html)
