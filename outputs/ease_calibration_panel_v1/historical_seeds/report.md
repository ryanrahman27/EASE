# E190 supplement | Restoring a known sole winner on each fitting arm

The combined swap reproduced the strict case-142 reversal in 0/4 known-disagreement native starts. Across both physical starts, 1/8 directions met the criterion and 0/4 placement/seed pairs reproduced it reciprocally.

This panel was added after observing many native ties in the main cohort. It deliberately uses the original E185 calibration ID at one placement on each arm, selected for an archived E120-only or switch-only success. Each is paired with calibration ID 1902. Both physical starts undergo all four interventions. The 1902 native branches are independently reproduced main-panel trajectories; the historical native branches independently reproduce the corresponding E185 archives. All eight control pairs matched the archived task traces, controller logs, and every simulator state exactly. This supplementary estimate is conditional on the historical selection and is reported separately.

| Arm | Placement | Physical ID | Donor ID | Native | Motion | Bias | Both | Strict reversal |
|---|---:|---:|---:|---|---|---|---|---|
| 1850102 | 144 | 144 | 1902 | Switch only | Both succeed | Both fail | Both succeed | No |
| 1850102 | 144 | 1902 | 144 | Both fail | Both succeed | Both fail | Both succeed | No |
| 1850104 | 162 | 162 | 1902 | E120 only | Both fail | Both fail | Both fail | No |
| 1850104 | 162 | 1902 | 162 | Both fail | Both fail | Both fail | E120 only | No |
| 1850110 | 208 | 208 | 1902 | Switch only | Switch only | Switch only | Switch only | No |
| 1850110 | 208 | 1902 | 208 | Switch only | Both succeed | Switch only | E120 only | Yes |
| 1850115 | 250 | 250 | 1902 | E120 only | Both fail | E120 only | Both fail | No |
| 1850115 | 250 | 1902 | 250 | Both fail | E120 only | Both fail | E120 only | No |

## Placement 208 with physical calibration 1902

Donor calibration 208 supplies each exchanged component. Every row starts with identical physical state and raw probe history. Drift measures peak lateral cube movement before closing.

| Exchanged | Completed placement | Cube drift, E120 / switch (mm) | First pad contact, E120 / switch | Recovery route, E120 / switch |
|---|---|---:|---|---|
| native | Switch only | 23.57 / 0.00 | descend / close | False / False |
| motion | Both succeed | 7.38 / 4.01 | descend / descend | False / False |
| bias | Switch only | 21.98 / 0.00 | descend / close | False / False |
| both | E120 only | 4.64 / 22.58 | descend / descend | False / False |

The within-start factorial contrast on binary task completion was nonzero for E120 at 2/8 starts and for the analytical-switch branch at 2/8 starts. A nonzero contrast can arise from success changing to a tie and does not require the two controllers to exchange wins.

[New component outcomes](outcomes.json) · [Paired videos](videos/index.html) · [Primary experiment](../report.md)
