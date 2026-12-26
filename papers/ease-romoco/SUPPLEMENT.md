# Joint motion in Cartesian tracking

Open [the paper](papers/ease-romoco/main.pdf) or the [E234 report](outputs/ease_motion_factorial_v1/report.md). After extracting the archive, run `python papers/ease-romoco/verify.py` with NumPy installed to reproduce the paired counts, means, travel contrasts, bootstrap intervals and UR5e step-limit fractions from the CSVs. The script needs no simulator.

## Replays

- [Primary comparison](outputs/ease_efficient_ik_v1/videos/index.html)
- [Pace follow-up](outputs/ease_efficient_ik_v1/pace/videos/index.html)
- [Factorial comparison](outputs/ease_motion_factorial_v1/videos/index.html)

Each gallery illustrates selected outcome combinations. Use per-path records for frequencies.

## Records

Under `outputs/ease_efficient_ik_v1`, E233 and its pace subfolder each have their own paths, case lists, protocols and summaries. Match primary methods by arm and seed, and pace methods by arm, seed and duration. Under `outputs/ease_motion_factorial_v1`, E234 includes all development and test metrics, cases, raw command archives, the original protocol and the analysis of the E233 traces. Keys L1 and L2 indicate lag. S denotes 12 pairs and L denotes the full discounted history. The E234 NPZ files contain calibration, common targets, measurement noise and condition-specific commands, states, true tool positions and travel.

This is a data and analysis supplement. The simulation source snapshots depend on the EASE checkout, model files and earlier experiment archives. The original machine-specific input locks and raw E233 simulator states remain in the checkout. The test-lock digest is in the report. File checksums are listed in SHA256SUMS.txt. The separate LaTeX source archive contains the original PaperCept class, main.tex and four vector figures.
