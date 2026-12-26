"""Render verified calibration and query endpoints from E222, without task labels."""
from pathlib import Path

import cv2
import mujoco
import numpy as np

from . import commissioning_noise as noise
from . import commissioning_frontier as front

ROOT = noise.ROOT


def video(case, label, path):
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    env=front.PickPlace(front.Arm(**case["arm"]),[.35,0.],[.35,.06])
    with np.load(ROOT/"replays"/f"arm_{case['id']:02d}.npz") as archive:
        data={k:archive[k] for k in archive.files}
    home_xyz=data["calibration_xyz"][0]
    coords=data["calibration_qpos"][:,:6]
    fits=noise.methods(coords,data["observed_xyz"],noise.library(),[])
    ridge=front.read(ROOT/"lock.json")["rules"]["position/zero"]
    predicted={"E120":data["predicted_E120"],"Native":data["predicted_native"],
               "Noise-aware ridge":data["query_dq"]@fits[ridge]}
    errors={k:1000*np.linalg.norm(v-data["query_dx"],axis=1) for k,v in predicted.items()}
    diff=errors["Noise-aware ridge"]-errors["E120"]
    camera=mujoco.MjvCamera()
    camera.lookat[:]=.5*(home_xyz+np.array([0.,0.,.24]))
    camera.azimuth,camera.elevation,camera.distance=132,-17,max(.80,np.linalg.norm(home_xyz)*1.65)
    renderer=mujoco.Renderer(env.model,height=272,width=416)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),12,(864,368))
    if not writer.isOpened():
        raise RuntimeError("WebM video encoder unavailable")
    frames=0
    def frame(state, xyz, header, lines, count):
        nonlocal frames
        env.data.qpos[:]=state
        mujoco.mj_forward(env.model,env.data)
        np.testing.assert_allclose(env.data.site_xpos[env.site],xyz,atol=1e-10,rtol=0)
        renderer.update_scene(env.data, camera)
        img=np.full((368,864,3),(29,23,18),np.uint8)
        img[54:326,12:428]=renderer.render()[:,:,::-1]
        def text(s,x,y,size=.53,color=(225,231,233)):
            cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        text(f"Eight-command calibration  /  arm {case['id']:02d}",14,32,.8)
        text(header,446,88,.67,(106,216,255))
        for i,line in enumerate(lines):
            text(line,446,127+29*i,.48)
        text(label+"   |   executed simulator states   |   slowed replay",16,350,.53)
        for _ in range(count):
            writer.write(img)
            frames+=1
    try:
        for i,(state,xyz) in enumerate(zip(data["calibration_qpos"],data["calibration_xyz"])):
            offset=1000*(xyz-home_xyz)
            frame(state,xyz,f"Calibration   {i} / 8",
                  ["The arm visits two nearby joint targets.","Each target is held for four commands.",
                   "Position sensor noise SD: 0.5 mm","",
                   "Actual offset from home (mm)", "XYZ   "+"   ".join(f"{v:+.2f}" for v in offset)],4 if i else 12)
        for query,headline in ((int(np.argmax(diff)),"Most favorable query vs ridge"),
                               (int(np.argmin(diff)),"Least favorable query vs ridge")):
            frame(data["calibration_qpos"][0],home_xyz,"Query reset",["Each test starts at the same home pose."],7)
            delta=data["query_dx"][query]
            frame(data["query_qpos"][query],home_xyz+delta,headline,
                  [f"Query {query+1} of 24    |    repeat 1",
                   f"Measured tool motion: {1000*np.linalg.norm(delta):.2f} mm","",
                   "Translation prediction error (mm)", *[f"{k}   {err[query]:.2f}" for k,err in errors.items()]],29)
    finally:
        renderer.close()
        writer.release()
    decoder=cv2.VideoCapture(str(path))
    decoded=0
    while True:
        success,img=decoder.read()
        if not success:break
        assert img.shape==(368,864,3)
        decoded+=1
    decoder.release()
    assert decoded==frames
    return dict(file=path.name,case=case["id"],label=label,verified_frames=frames,sha256=front.digest(path))


def run():
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cases=front.read(ROOT/"cases.json")
    trials=[front.read(ROOT/"trials"/f"arm_{c['id']:02d}.json") for c in cases]
    gains=np.array([r["native"]-r["E120"] for r in trials])
    clips=[]
    for idx,label,stem in ((np.argsort(gains)[23],"Median E120 benefit vs native","median"),
                           (np.argmin(gains),"Smallest E120 benefit vs native","smallest")):
        clips.append(video(cases[idx],label,folder/(stem+".webm")))
    front.save(folder/"manifest.json",dict(videos=clips))
    cards="".join(f'<figure><video width="864" style="max-width:100%" controls src="{c["file"]}"></video><figcaption>Arm {c["case"]} · {c["label"]}</figcaption></figure>' for c in clips)
    (folder/"index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>E222 calibration replays</title><body style="font:18px system-ui;max-width:920px;margin:40px auto;color:#273646"><h1>Noisy calibration on fresh arms</h1><p>Each clip replays eight executed calibration commands and two reset-home queries. The two queries illustrate the best and worst E120 errors relative to noise-aware ridge on that arm, using the first calibration repeat. See the <a href="../report.md">report</a> for the full distribution.</p>'+cards+'</body></html>',encoding="utf8")


if __name__=="__main__":
    run()
