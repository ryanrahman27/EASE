# Reproducing E230

Run from the repository root with the existing E229 environment, reference checkpoints and model files. This run used native Windows Python with CUDA. [Runtime versions](runtime.json)

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m examples.ease_fm.known_arm_tracking lock
python -m examples.ease_fm.known_arm_tracking
python -m examples.ease_fm.known_arm_tracking_results
python -m examples.ease_fm.known_arm_tracking_audit
python -m examples.ease_fm.known_arm_tracking_video
python -m examples.ease_fm.known_arm_tracking_report
```

The first command verifies E229, generates the [pose list](cases.json), checks the mesh-free and full models and hashes the sources, assets and reference network parameters. The second resumes by complete arm. The remaining commands compute scores, run independent model checks, replay recorded controls and regenerate the figure and source snapshots. The narrative report summarizes the archived run. The inherited locks contain some original checkout paths. Resolve those entries against byte-identical source files when relocating the experiment.

## Robot sources

| Design | Model and tool point | Upstream revision |
|---|---|---|
| PiperX | [Existing URDF conversion](../ease_known_arm_demo_v2/models/piperx.xml), Link6 at local z = 0.13503 m | [PiperX setup](https://github.com/axiboai/piperx_lerobot_setup/tree/7af4bcf966e873ba2874e372c70b485c867ddc8d) |
| OpenArm v1 | [Source XML](../../.tmp-openarm-mujoco/v1/openarm.xml), hand at local z = 0.08 m | [Enactic OpenArm](https://github.com/enactic/openarm_mujoco/tree/ee1110561fa64efe041b90c7b274b93825c9bd82) |
| Franka Panda | [Panda XML](../ease_real_arm_assets_v1/franka_emika_panda/panda.xml), hand at local z = 0.1034 m | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/cda5236f98383f6fbaa4820c6b18dba892cd087f/franka_emika_panda) |
| Kinova Gen3 | [Gen3 XML](kinova_gen3/gen3.xml), bracelet at local z = −0.061525 m, matching the included site | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/cda5236f98383f6fbaa4820c6b18dba892cd087f/kinova_gen3) |

The project [PiperX and OpenArm provenance](../ease_known_arm_demo_v2/provenance.json), [Panda manifest](../ease_real_arm_assets_v1/MANIFEST.json) and [Kinova license](kinova_gen3/LICENSE) accompany the asset records. Full meshes are used for replays. Rollouts omit geometries after checking link inertias and comparing calibration traces. The initial poses use each model's home configuration with seeded joint perturbations. PiperX starts from the existing project nominal pose.

Each of 64 compressed archives in `trials/` contains both controllers’ commands, joint states, true tool positions, calibration trace, integration snapshots, target and noise. Site 0 is the unchanged branch. Positive site indices start at the base. [Source snapshots](source/)
