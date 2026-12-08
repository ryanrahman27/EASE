"""Rebuild the poster's two close-entry views from archived simulator states."""
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
archive = here.parents[1] / "outputs/ease_fresh_recovery_v1"
panels = []
for stem in ("6_e120_ensemble_frozen_bias", "6_e120_frozen_frozen_all"):
    trace = json.loads((archive / "trials" / f"{stem}.json").read_bytes())["trace"]
    step = next(i for i, row in enumerate(trace) if row["phase"] == "close") - 1
    model = mujoco.MjModel.from_xml_path(str(archive / "states" / f"{stem}.xml"))
    data = mujoco.MjData(model)
    with np.load(archive / "states" / f"{stem}.npz") as pack:
        state = pack["states"][step]
    data.qpos[:] = state[:model.nq]
    data.qvel[:] = state[model.nq:]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.site("grasp_center").xpos, trace[step]["position"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.body("object").xpos, trace[step]["object"], atol=1e-12, rtol=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.28, .04, .31]
    camera.distance = 1.2
    camera.azimuth = 105
    camera.elevation = -19
    with mujoco.Renderer(model, height=352, width=448) as renderer:
        renderer.update_scene(data, camera=camera)
        panels.append(Image.fromarray(renderer.render().copy()))
figure = Image.new("RGB", (900, 352), "white")
figure.paste(panels[0], (0, 0))
figure.paste(panels[1], (452, 0))
figure.save(here / "uk_grasp_pair.jpg", quality=92)
