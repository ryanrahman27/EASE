# EASE

Cross-embodiment robot control research. The [technical report](examples/ease_fm/TECHNICAL_REPORT.md) tracks the experiments, methods and outcomes.

The iteration history is a retrospective import. Commits labeled Archive contain saved protocols, reports, report excerpts or available source snapshots associated with each documented experiment. The import date is the commit date. The workspace snapshot includes the current EASE modules and tests. Some experiments depend on earlier generated outputs, model weights, MuJoCo assets and a CUDA-enabled Python environment. Raw simulation outputs and checkpoints are stored separately.

## E234 · How much joint motion does Cartesian tracking require on an unfamiliar arm?

[Conference manuscript](papers/ease-romoco/main.pdf) · [LaTeX source](papers/ease-romoco/source.zip) · [Report](outputs/ease_motion_factorial_v1/report.md) · [Videos](outputs/ease_motion_factorial_v1/videos/index.html)

On 128 fresh paths on the simulated UR5e and KUKA iiwa 14, retaining full discounted history saved 0.704 rad of joint travel on average. Extending displacements from one command to two saved 0.379 rad. We held discount, calibration and servo settings fixed. Combining both changes saved travel on 126 of 128 paths and minimized mean travel and error. One-command displacements with full history passed 63 paths versus 59 for two commands with full history.

[Experiment summary](history/E234.md) · [Per-arm results](outputs/ease_motion_factorial_v1/means.csv) · [Paired contrasts](outputs/ease_motion_factorial_v1/contrasts.csv) · [Supplement with 31 replays](papers/ease-romoco/supplement.zip)

The checkout includes all E234 development and test traces and eight new success and failure videos. Open the galleries locally after cloning or extracting the supplement. Run `python papers/ease-romoco/verify.py` with NumPy to reproduce the main comparisons from the CSV files. The [inventory](history/artifacts/E234.json) lists the file checksums.

## Paper and experiments through E233

[Read the paper](papers/ease-motion/main.pdf) · [LaTeX source](papers/ease-motion/source.zip) · [Supplement with data and replay galleries](papers/ease-motion/supplement.zip) · [E233 report](outputs/ease_efficient_ik_v1/report.md)

**How Much Motion Does It Take to Track a Path on an Unfamiliar Arm?** compares motion estimation on six- and seven-joint simulated arms. On two held-out designs the revised estimator reduced joint travel by 22.7% against one-step ridge. Both passed 62 of 128 paths at the original pace. Model-based IK was more accurate and used less travel.

[Main replays](outputs/ease_efficient_ik_v1/videos/index.html) · [Paired timing replays](outputs/ease_efficient_ik_v1/pace/videos/index.html) · [Earlier tracking manuscript](papers/ease-tracking/main.pdf)

E196 through E233 have one retrospective commit each. The checkout includes the experiment reports, result summaries, source snapshots and 523 recorded videos. Open the HTML galleries locally after cloning or extracting the supplement. [Browse the experiment index](history/E196-E233.md) or [download full results](https://github.com/ryanrahman27/EASE/releases/tag/e196-e233-artifacts). Each experiment ZIP restores the full output folder at the checkout root. The inventories include SHA-256 hashes for the download and its files. Replaying some experiments requires separately obtained upstream models, dependencies and earlier checkpoints. Historical locks may reference the original machine's paths.

## Experiment archive through E195

[Workshop manuscript and extended abstract](papers/workshop/README.md) · [E195 report](outputs/ease_rescue_timing_v1/report.md) · [E195 three-way videos](outputs/ease_rescue_timing_v1/videos/index.html) · [Experiment ledger](outputs/ease_iteration_review_v1/studies.json)

Each experiment from E183 through E195 has a separate retrospective commit, including E184b. The experiment folders contain results, source snapshots and 325 recorded videos. The [complete experiment outputs](https://github.com/ryanrahman27/EASE/releases/tag/e183-e195-artifacts) also include the full rollout logs, states and detailed analyses. Download all ZIP parts for the chosen experiment and extract each at the checkout root to restore its original output paths. Each ZIP is independently extractable. The [per-experiment inventories](history/artifacts) list SHA-256 checksums for archives and their contents. Earlier model weights and task assets have their own provenance in the protocols.
