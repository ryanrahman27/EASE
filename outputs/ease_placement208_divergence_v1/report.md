# E191 · Why the winner flips in one direction on placement 208

The analytical switch won all four comparisons from calibration start 208. From start 1902, the motion swap rescued online E120. Adding the joint-bias swap then made the analytical branch push the cube beyond grasp readiness. The two effects together produced the sole E120 win.

## Experiment

We replayed E185 fitting placement 208 on simulated six-joint arm 1850110. Each physical start received 32 probes, followed by the native estimator, the other start’s motion matrices, its frozen six-joint command bias, or both. The recipient kept its post-probe positions, velocities and transition buffer. Every condition paired continuous E120 with E120 switching permanently to the analytical estimator after three descent commands. The recovery controller, protections, release behavior, weights and phase budgets were frozen. This placement was selected for its known one-way reversal in the E190 supplementary panel.

## Outcome and first loaded contact

Time is measured from the common switch opportunity within each pair. Positive pad force above 1e-8 N marks contact. Loaded time sums all 2 ms ticks with robot–cube contact before the first close command. Peak displacement is horizontal distance from the initial cube placement, measured at every physics tick. Close-entry displacement is measured at the end of the previous command. E190 sampled peaks once per 40 ms command.

| Start | Swap | Controller | First pad contact, phase and time | Loaded before close | Peak before close | At close entry | Pick and place |
|---:|---|---|---|---:|---:|---:|---|
| 208 | native | E120 | left, descend, 434 ms | 612 ms | 23.51 mm | 22.36 mm | failure |
| 208 | native | switch | left, descend, 346 ms | 2 ms | 0.06 mm | 0.01 mm | success |
| 208 | motion | E120 | left, descend, 652 ms | 608 ms | 21.68 mm | 20.26 mm | failure |
| 208 | motion | switch | left, close, 2106 ms | 0 ms | 0.00 mm | 0.00 mm | success |
| 208 | bias | E120 | left, descend, 424 ms | 632 ms | 24.76 mm | 23.50 mm | failure |
| 208 | bias | switch | right, close, 2026 ms | 0 ms | 0.00 mm | 0.00 mm | success |
| 208 | both | E120 | left, descend, 586 ms | 640 ms | 22.99 mm | 22.13 mm | failure |
| 208 | both | switch | right, close, 2066 ms | 0 ms | 0.00 mm | 0.00 mm | success |
| 1902 | native | E120 | left, descend, 440 ms | 562 ms | 23.57 mm | 22.32 mm | failure |
| 1902 | native | switch | right, close, 2066 ms | 0 ms | 0.00 mm | 0.00 mm | success |
| 1902 | motion | E120 | left, descend, 468 ms | 172 ms | 7.74 mm | 6.28 mm | success |
| 1902 | motion | switch | left, descend, 338 ms | 102 ms | 4.41 mm | 1.68 mm | success |
| 1902 | bias | E120 | left, descend, 464 ms | 584 ms | 21.98 mm | 20.67 mm | failure |
| 1902 | bias | switch | left, close, 2064 ms | 0 ms | 0.00 mm | 0.00 mm | success |
| 1902 | both | E120 | left, descend, 428 ms | 84 ms | 4.70 mm | 1.44 mm | success |
| 1902 | both | switch | left, descend, 350 ms | 710 ms | 22.60 mm | 22.39 mm | failure |

![Pre-close cube motion aligned to each switch](contact_drift.png)

## Where the motion first separates

Each of the three interventions changed the executed joint command on the first approach action. The table compares each swap with its native control from the same physical state and on the same post-calibration clock. Actions are zero-based. A contact difference is the first native tick at which the two paths had different sets of loaded robot geometries on the cube.

| Start | Swap | Controller | First changed command | First tool gap >1 mm | First contact difference (action / substep) |
|---:|---|---|---:|---:|---|
| 208 | motion | E120 | 0 | 0 | 69 / 6 |
| 208 | bias | E120 | 0 | 4 | 87 / 12 |
| 208 | both | E120 | 0 | 0 | 63 / 13 |
| 1902 | motion | E120 | 0 | 0 | 55 / 20 |
| 1902 | bias | E120 | 0 | 3 | 55 / 20 |
| 1902 | both | E120 | 0 | 0 | 55 / 20 |
| 208 | motion | switch | 0 | 0 | 91 / 13 |
| 208 | bias | switch | 0 | 4 | 91 / 13 |
| 208 | both | switch | 0 | 0 | 91 / 13 |
| 1902 | motion | switch | 0 | 0 | 91 / 9 |
| 1902 | bias | switch | 0 | 3 | 96 / 13 |
| 1902 | both | switch | 0 | 0 | 91 / 15 |

## What changes the winner

On start 1902, adding bias to the motion-only swap changed the first approach command by 0.00209 rad in joint-vector norm. The tool paths separated by more than 1 mm at action 4. Both analytical branches switched at action 83. The first difference in loaded contacts was at action 91, substep 9. The motion-only path touched the upper cube edge at x = −10.5 mm relative to the initial cube center. The combined swap touched 12 ms later with contact points at x = −3.6 and −2.7 mm on that side of the cube. Its left pad then stayed loaded intermittently for 710 ms over a 1,312 ms span, versus 102 ms total for motion alone. By closing, the cube was 22.4 mm from its placement, and the tool center was 24.7 mm behind the cube along y. The frozen 8 mm drift check kept the gripper open. The motion-only analytical run entered closing with 1.7 mm of drift and completed the task.

With both components on start 1902, E120 and the analytical branch shared every saved state before action 83. Their executed commands first differed there by 0.0219 rad, and the tool separated by more than 1 mm in that command. The analytical left pad contacted at +350 ms. E120 contacted at +428 ms, spent 84 ms loaded before close and arrived at close with 1.44 mm of cube drift. E120 closed, lifted and placed.

The physical starts already differed by 4.73 mm at the tool after calibration (joint-position difference 0.0194 rad, joint-velocity difference 0.0276 rad/s). Holding both estimator components at their calibration-208 values gives a particularly informative comparison. Both starts switched at action 83. The tool was 13.8 mm short of the original cube center along y on physical start 208 and 30.0 mm short on start 1902. The analytical left pad loaded for 2 ms on start 208 and 710 ms on start 1902. In the reciprocal transplant onto start 208, the analytical path reached closing before touching the cube, while E120 pushed it 22.99 mm before closing. All four conditions on start 208 therefore retained the analytical win.

The initial raw history contained zero surviving calibration entries at the first local-history rebuild in every branch. Before that rebuild, the local estimator updated its motion statistics incrementally. The observed asymmetry is consistent with the interaction of post-probe arm state, estimated motion and command bias along the approach. This replay does not isolate a particular joint or establish a switch rule for other placements. All failures reached the lift check without a qualified grasp. No recovery route was activated and no run registered a disallowed collision.

## Reproducibility and artifacts

All 16 trial records, per-command controller logs and saved position/velocity arrays matched the E190 archive exactly under its runtime settings. A preliminary run with single-thread numerical overrides differed at floating-point precision and was excluded. Every video frame selected from the simulation was verified against saved cube and tool coordinates. The eight paired videos cover all nine successful and seven failed trajectories.

[Success and failure videos](videos/index.html) · [Per-branch measurements](results.json) · [48 matched contrasts](contrasts.json) · [Start states](start_states.json) · [Protocol](protocol.json)
