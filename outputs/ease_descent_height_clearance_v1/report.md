# E216 · Descent height and clearance on a six-joint fitting arm

All 13 placements use arm 1850115. The common controller combines E215’s descent and pre-close alignment with its post-release clearance guard. Each intervention reuses the baseline placement, calibration seed, E120 weights, online motion update, frozen bias, probe, recovery and interaction budget. The controller makes privileged simulator queries. These are development cases.

## Six height misses

The stall condition requires more than 24 mm excess height and less than 2 mm downward progress over eight commands, starting at descent command 21. The correction multiplies the vertical residual and its Jacobian row by four. The sustained variant retains this weighting on remaining eligible descent commands after the first stall.

| Height control | Median absolute height error at close entry | Commanded close | Lifted | Full placements | Episodes with forbidden contact |
|---|---:|---:|---:|---:|---:|
| E215 common baseline | 67.0 mm | 0/6 | 0/6 | 0/6 | 0/6 |
| During a stall | 44.9 mm | 0/6 | 0/6 | 0/6 | 0/6 |
| Sustained after a stall | 2.0 mm | 2/6 | 2/6 | 0/6 | 3/6 |

The target grasp height is 240 mm. The frozen close check also requires horizontal error within 8 mm, vertical error within 12 mm, tool-axis error below 0.08 and cube drift within 8 mm. Each row below shows the absolute vertical error on entering close after the fixed probe.

| Fresh ID | Baseline | During a stall | Sustained | Sustained outcome |
|---|---:|---:|---:|---|
| 0 | 44.8 mm | 40.4 mm | 1.1 mm | Stayed open |
| 2 | 91.1 mm | 30.7 mm | 10.9 mm | Lifted, forbidden contact during close, lift |
| 4 | 58.1 mm | 53.3 mm | 2.4 mm | Stayed open |
| 5 | 80.9 mm | 49.4 mm | 4.2 mm | Lifted, forbidden contact during lift |
| 9 | 35.6 mm | 30.5 mm | 0.4 mm | Stayed open |
| 11 | 75.9 mm | 50.8 mm | 1.6 mm | Stayed open, forbidden contact during close, lift, transport, lower, release, retreat, settle |

At close entry all six sustained-height replays met the 12 mm vertical tolerance. Placements 2 and 5 grasped, lifted and released stable cubes 11.44 mm and 1.27 mm from their targets. Pad-to-table contacts during close or lift cost both the strict task score. Placement 11 also recorded pad-to-table contact. On the four replays that stayed open, even the closest readiness attempt had 21.5–38.5 mm horizontal error and 0.281–0.446 tool-axis error.

## Placement 7

The descent variant projects the baseline command against the original table constraints and the E215 pad/palm-to-proximal-link barriers during descent. It uses the same 40 mm activation distance, 7 mm clearance target and 20 ms incoming-velocity allowance as the retreat guard.

| Controller | Descent commands with forbidden contact | Lift commands with forbidden contact | Release commands with forbidden contact | Final cube XY error | Grasp / lift / released | Full success |
|---|---:|---:|---:|---:|---|---|
| E215 common baseline | 5 | 16 | 14 | 2.92 mm | yes / yes / yes | False |
| Descent clearance | 0 | 0 | 3 | 4.38 mm | yes / yes / yes | False |

Each contact count is a 40 ms command interval containing at least one forbidden contact. The descent guard preserved the grasp, lift and on-target release. The first post-calibration forbidden contact occurred at release command 31 between the left pad and links 1 and 2. E217 verified that calibration commands 14–17 had already registered link-to-table contacts that also count against full-episode success. The phase table above begins after calibration.

## Regression and verification

Checks cover fresh successes 3, 6 and 10 and historical E212 successes 0, 2 and 4. Historical and fresh IDs index different placements.

| Controller | Preserved | Control episodes with a new descent intervention |
|---|---:|---:|
| E215 common baseline | 6/6 | 0 |
| During a stall | 6/6 | 1 |
| Sustained after a stall | 6/6 | 1 |
| Descent clearance | 6/6 | 3 |

Every baseline reproduced its E215 starting condition through release. The baseline replay for fresh 3 reproduced its E215 retreat success throughout. Every target and control replay matched the common baseline in calibration, commands, states and trace before its first new intervention. Each final score was checked from the saved simulation state and episode contact history.

[Per-episode results](paired_outcomes.json) · [Protocol](protocol.json) · [Paired success and failure videos](videos/index.html)
