# E228 · Online adaptation from an identical handoff

The prespecified comparison supported a larger average update benefit for E120. E120's change in pass rate when enabling updates was +17.7 [+12.3, +23.1] percentage points, versus +9.6 [+6.7, +12.5] for ridge. The difference between those two changes was **+8.1 [+2.3, +13.8] percentage points**. Brackets give paired 95% family-bootstrap intervals.

## Matched experiment

We sampled 20 previously unused joint-axis layouts beginning with Z and X from the E227 exclusion registry's remaining pool. Each contributed two new simulated six-joint bodies and two poses per body. Each of the 80 arm–pose cases experienced a separate +60° change at each joint, yielding 480 paired trials per condition. Each case also had four unchanged continuations. All families and all trials entered the analysis.

Eight calibration commands produced a mean of 10.52 mm of tool travel (range 4.08–27.01 mm). The four conditions shared this exact path. An independent replay measured its 160 physics substeps. A reference servo with simulator access to the exact Jacobian drove the common 60-command prefix. Both estimators saw only joint positions and noisy measured tool positions for motion estimation. At handoff, all branches restored the same integration state and used the same preceding measurements. The hinge tilt preserved all link poses. First commands matched across live/fixed and changed/unchanged branches within each estimator.

All four conditions received current tool feedback, the same moving Cartesian target and identical sensor-noise draws. In the fixed condition only the map from joint motion to tool motion was held at its pre-change value. The live condition continued its usual online update. Model weights, ridge settings and the subsequent tracking servo came from E227. Arm contacts were disabled during this free-space simulation.

A pass required every five-command rolling tool-to-target RMS error for the next 2.4 s to stay within 3 mm above the same estimator and update mode’s unchanged trajectory. The first window includes four prefix samples. Each complete family, including its paired sites, bodies and poses, was the resampling unit in 20,000 bootstrap draws. The pooled difference of update benefits was the single primary endpoint.

## Tracking outcomes

| Condition | In band | Pass rate | Changed mean RMSE | Unchanged mean RMSE |
|---|---:|---:|---:|---:|
| E120, updates on | 330/480 | 68.8% | 7.06 mm | 5.77 mm |
| E120, map fixed | 245/480 | 51.0% | 13.04 mm | 6.42 mm |
| Ridge, updates on | 282/480 | 58.8% | 8.79 mm | 6.48 mm |
| Ridge, map fixed | 236/480 | 49.2% | 21.75 mm | 12.59 mm |

The live versus live pass-rate difference was +10.0 [+5.4, +14.2] points. With both maps held fixed the difference was +1.9 [-2.7, +5.6] points.

Updating E120 converted 99 failures into passes and 14 passes into failures relative to holding its pre-change map.

Updating ridge converted 74 failures into passes and 28 passes into failures relative to holding its pre-change map.

## Results by changed joint

| Joint | E120 live / fixed passes | Ridge live / fixed passes | E120 update gain (pp) | Ridge update gain (pp) | Difference of gains (pp), 95% interval |
|---|---:|---:|---:|---:|---:|
| 1 | 35 / 21 | 26 / 18 | +17.5 | +10.0 | +7.5 [-8.8, +21.2] |
| 2 | 32 / 13 | 21 / 17 | +23.8 | +5.0 | +18.8 [+5.0, +32.5] |
| 3 | 63 / 44 | 55 / 45 | +23.8 | +12.5 | +11.2 [-2.5, +25.0] |
| 4 | 61 / 47 | 51 / 41 | +17.5 | +12.5 | +5.0 [-7.5, +21.2] |
| 5 | 66 / 49 | 58 / 47 | +21.2 | +13.8 | +7.5 [-3.8, +20.0] |
| 6 | 73 / 71 | 71 / 68 | +2.5 | +3.8 | -1.2 [-11.2, +8.8] |

Each joint contributed 80 cases. Site intervals are descriptive and unadjusted.

![Paired difference in the benefit of updating by joint](update_effect.png)

## Sensitivity and scope

With one shared reference curve per case (mean unchanged rolling error over all four conditions), the respective pass counts were 357, 245, 273, 174 in table order. The difference of gains was +2.7 [-5.2, +10.4] points. For absolute post-change tracking RMSE, the live-minus-fixed difference for E120 minus the same difference for ridge was +7.0 [-1.5, +17.7] mm. Lower RMSE favors the method.

Using the same reference curve for all four conditions reduced the estimated interaction, and its interval included zero. Fixed ridge had higher unchanged error, which makes its own unchanged band more forgiving. Updating ridge also reduced absolute RMSE more in this cohort, starting from a larger fixed-map error. Live E120 still had the lowest average absolute error. The differential update benefit is specific to the prespecified relative disruption endpoint.

This experiment identifies the effect of refreshing each implemented estimator after a common handoff in simulated free-space tracking. The two methods follow their own trajectories after handoff. The common prefix uses privileged control. Generalization to autonomous approach trajectories, contact tasks and physical arms requires separate evidence.

All 6 four-way videos replay executed joint positions. Tool positions were checked against the stored trajectories at every frame and all encoded frames were decoded. [Video gallery](videos/index.html) · [Per-case outcomes and traces](per_episode.json) · [Aggregate and family results](results.json) · [Handoff audit](handoff_audit.json) · [Locked protocol](protocol.json) · [Reproduction](reproduction.md)
