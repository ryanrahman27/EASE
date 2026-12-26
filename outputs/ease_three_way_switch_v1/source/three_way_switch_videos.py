"""Render selected fresh E196 decisions from the archived MuJoCo states."""
import hashlib
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from three_way_switch import ROOT, SOURCE, read, save

ACTIONS = ("baseline", "a3", "a6")
NAMES = ("Keep E120", "Switch at 3", "Switch at 6")


def render(row, tag, source, folder):
    case = row["case"]
    prefix = SOURCE / "fresh"
    tracks = []
    for action, step in zip(ACTIONS, (0, 3, 6)):
        root = prefix / (f"case_{case}/after_{step}" if step else "online")
        name = f"{case}_after_{step}_frozen_bias" if step else f"{case}_e120_ensemble_frozen_bias"
        model = mujoco.MjModel.from_xml_path(str(root / "states" / (name + ".xml")))
        with np.load(root / "states" / (name + ".npz")) as packed:
            states = packed["states"]
        trial = read(root / "trials" / (name + ".json"))
        assert trial["success"] == row[action] and len(trial["trace"]) == len(states)
        tracks.append((model, mujoco.MjData(model), mujoco.Renderer(model, height=224,width=288),
                       states, trial["trace"], model.body("object").id, model.site("grasp_center").id))
    for j,k in enumerate((source["k3"],source["k6"]),1):
        np.testing.assert_array_equal(tracks[0][3][:k], tracks[j][3][:k])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*tracks[0][4][0]["object"][:2], .28]
    camera.distance, camera.azimuth, camera.elevation = .88, 128, -26
    last = max(len(track[3]) for track in tracks) - 1
    frames = sorted({*range(0,last,6),last,source["k3"],source["k6"]})
    file = folder / f"fresh_{case}.mp4"
    with imageio.get_writer(file, fps=15,codec="libx264",quality=7,macro_block_size=16) as writer:
        for i in frames:
            canvas = np.full((320,864,3),28,dtype=np.uint8)
            def label(s,x,y,color=(235,235,235)):
                cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.49,color,1,cv2.LINE_AA)
            label(f"Placement {case}   |   {tag}   |   {i*.04:.2f} s",10,20)
            for j,(m,d,renderer,states,trace,obj,site) in enumerate(tracks):
                h = min(i,len(states)-1)
                d.qpos[:], d.qvel[:] = states[h,:m.nq], states[h,m.nq:]
                mujoco.mj_forward(m,d)
                np.testing.assert_allclose(d.xpos[obj],trace[h]["object"],rtol=0,atol=1e-10)
                np.testing.assert_allclose(d.site_xpos[site],trace[h]["position"],rtol=0,atol=1e-10)
                renderer.update_scene(d,camera)
                x = 288*j
                canvas[54:278,x:x+288] = renderer.render()
                chosen = ACTIONS[j] == row["choice"]
                label(NAMES[j]+("  [selected]" if chosen else ""),x+8,44,(125,228,195) if chosen else (235,235,235))
                state = trace[h]["phase"] if h<len(states)-1 else ("Placed" if row[ACTIONS[j]] else "Task failed")
                label(state,x+8,305)
            writer.append_data(canvas)
        for _ in range(12):
            writer.append_data(canvas)
    for track in tracks:
        track[2].close()
    with imageio.get_reader(file) as reader:
        assert reader.count_frames() == len(frames)+12
    return dict(case=case,arm=row["arm"],file=file.name,description=tag,choice=row["choice"],
                success=row["chosen_success"],frames=len(frames)+12,sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def main():
    folder = ROOT / "videos"
    folder.mkdir(exist_ok=True)
    rows = [r for r in read(ROOT/"predictions.json") if r["cohort"] == "Fresh"]
    sources = {r["case"]:r for r in read(SOURCE/"fresh/analysis_rows.json")}
    groups = [
        ("Switch lost an E120 success", lambda r:r["baseline"] and not r["chosen_success"]),
        ("E120 completed the task", lambda r:r["choice"]=="baseline" and r["chosen_success"]),
        ("E120 missed an available rescue", lambda r:r["choice"]=="baseline" and not r["baseline"] and (r["a3"] or r["a6"])),
        ("Selected switch completed the task",lambda r:r["choice"]!="baseline" and r["chosen_success"]),
    ]
    clips = []
    for label,test in groups:
        matches = sorted((r for r in rows if test(r)),key=lambda r:r["case"])
        # Show both regressions and the first qualifying example from each other category.
        for row in matches[:2 if label==groups[0][0] else 1]:
            clips.append(render(row,label,sources[row["case"]],folder))
    assert {r["success"] for r in clips} == {True,False}
    save(folder/"manifest.json",clips)
    html = ['<!doctype html><meta charset="utf-8"><title>E196 matched replays</title><style>body{max-width:900px;margin:2rem auto;font:16px system-ui;color:#20292b}video{width:100%}</style><h1>E196 matched replays</h1><p>Each row shows the same simulated arm and placement. The highlighted label identifies the choice made from three descent commands. Playback is accelerated.</p>']
    for clip in clips:
        html.append(f'<h2>Placement {clip["case"]} · {clip["description"]}</h2><video controls preload="metadata" src="{clip["file"]}"></video>')
    (folder/"index.html").write_text("\n".join(html),encoding="utf-8")
    print([(v["case"],v["description"]) for v in clips])


if __name__=="__main__":
    main()

