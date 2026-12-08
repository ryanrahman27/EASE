# EASE

Cross-embodiment robot control research. The [technical report](examples/ease_fm/TECHNICAL_REPORT.md) tracks the experiments, methods and outcomes.

The iteration history is a retrospective import. Commits labeled Archive contain saved protocols, reports, report excerpts or available source snapshots associated with each documented experiment. The import date is the commit date. The workspace snapshot includes the current EASE modules and tests. Some experiments depend on earlier generated outputs, model weights, MuJoCo assets and a CUDA-enabled Python environment. Raw simulation outputs and checkpoints are stored separately.

## Experiment archive through E195

[Workshop manuscript and extended abstract](papers/workshop/README.md) · [E195 report](outputs/ease_rescue_timing_v1/report.md) · [E195 three-way videos](outputs/ease_rescue_timing_v1/videos/index.html) · [Experiment ledger](outputs/ease_iteration_review_v1/studies.json)

Each experiment from E183 through E195 has a separate retrospective commit, including E184b. The experiment folders contain results, source snapshots and 325 recorded videos. The [complete experiment outputs](https://github.com/ryanrahman27/EASE/releases/tag/e183-e195-artifacts) also include the full rollout logs, states and detailed analyses. Download all ZIP parts for the chosen experiment and extract each at the checkout root to restore its original output paths. Each ZIP is independently extractable. The [per-experiment inventories](history/artifacts) list SHA-256 checksums for archives and their contents. Earlier model weights and task assets have their own provenance in the protocols.
