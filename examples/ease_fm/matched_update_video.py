"""Render synchronized E228 branches directly from the saved physical trajectories."""
import cv2
import mujoco
import numpy as np

from . import matched_update_results as analysis

study = analysis.study
ROOT = study.ROOT


def render(row, case, path):
    site, seed = row["joint"], row["seed"]
    envs = [study.exp.track.environment(case) for _ in analysis.CONDITIONS]
    for env in envs:
        env.model.vis.headlight.active = 1
        env.model.vis.headlight.ambient[:] = .6
        env.model.vis.headlight.diffuse[:] = .7
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.55, 130, -20
    renderers = [mujoco.Renderer(env.model,height=160,width=352) for env in envs]
    encoder = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),25,(756,610))
    assert encoder.isOpened()
    traces = [np.array(row["conditions"][c]["excess_mm"]) for c in analysis.CONDITIONS]
    low,high = min(-1,min(x.min() for x in traces)),max(5,max(x.max() for x in traces))
    labels = ["E120 | updates on", "E120 | map held fixed", "Ridge | updates on", "Ridge | map held fixed"]
    count = 0
    try:
        with np.load(ROOT/"trials"/f"{seed}.npz") as pack:
            target = pack["target"]
            camera.lookat[:] = .52*pack["cal_xyz"][-1]+.48*envs[0].model.body_pos[envs[0].model.body("link0").id]
            # Cache only the streams displayed in this replay.
            states = [pack[f"{c}_{site}_state"] for c in analysis.CONDITIONS]
            tips = [pack[f"{c}_{site}_xyz"] for c in analysis.CONDITIONS]
            prefix, pre_tip = pack["prefix_state"], pack["prefix_xyz"]
            cal, cal_tip = pack["cal_state"], pack["cal_xyz"]
        for step in range(-8,121):
            frame = np.full((610,756,3),(33,27,23),np.uint8)
            def text(string,x,y,size=.51,color=(232,237,238)):
                cv2.putText(frame,string,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            text(f"Joint {site}   |   {case['family']}   |   arm {case['seed']}   |   pose {row['pose']+1}",14,24,.61)
            stage = (f"Calibration {step+8}/8" if step<=0 else
                     "Shared measured history" if step<60 else f"Joint {site} tilted +60 deg")
            text(f"{stage}    /    {max(step,0)*.04:.2f} s",14,48)
            for i,(env,renderer) in enumerate(zip(envs,renderers)):
                left,top = 12+(i%2)*374,68+(i//2)*258
                if step<=0:
                    q,xyz = cal[step+8],cal_tip[step+8]
                elif step<=60:
                    q,xyz = prefix[step-1],pre_tip[step-1]
                else:
                    q,xyz = states[i][step-61],tips[i][step-61]
                env.data.qpos[:] = q
                mujoco.mj_forward(env.model,env.data)
                if step==60:
                    study.prior.tilt(env,site)
                np.testing.assert_allclose(env.data.site_xpos[env.site],xyz,atol=1e-10,rtol=0)
                renderer.update_scene(env.data,camera)
                scene = renderer.scene
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                points = [(xyz,.010,[.1,.9,.95,1.])]
                if step>0:
                    points.append((target[(step-1)%60],.016,[1,.6,.1,.65]))
                for pos,radius,color in points:
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.full(3,radius),pos,np.eye(3).ravel(),np.array(color,np.float32))
                    scene.ngeom += 1
                frame[top+18:top+178,left:left+352] = renderer.render()[:,:,::-1]
                text(labels[i],left,top+13,.56)
                def y(val):
                    return top+221-round(37*(val-low)/(high-low))
                cv2.line(frame,(left,y(3)),(left+350,y(3)),(65,151,230),1)
                if step>60:
                    coords = np.array([(left+idx*350//59,y(v)) for idx,v in enumerate(traces[i][:step-60])],np.int32)
                    cv2.polylines(frame,[coords],False,(211,216,87),2,cv2.LINE_AA)
                if step==120:
                    text("PASS" if traces[i].max()<=3 else "FAIL",left,top+244,.55)
            text("Cyan: extra rolling error    /    Orange line: 3 mm above own unchanged run",12,596,.48)
            for _ in range(25 if step==120 else (8 if step==60 else 1)):
                encoder.write(frame)
                count += 1
    finally:
        encoder.release()
        for renderer in renderers:
            renderer.close()
    decoder = cv2.VideoCapture(str(path))
    frames = 0
    while True:
        ok,frame = decoder.read()
        if not ok:
            break
        assert frame.shape==(610,756,3)
        frames += 1
    decoder.release()
    assert frames==count
    return dict(file=path.name,seed=seed,joint=site,frames=frames,sha256=study.digest(path),
                passed={c:row["conditions"][c]["passed"] for c in analysis.CONDITIONS})


def main():
    rows = study.read(ROOT/"per_episode.json")
    cases = {c["seed"]:c for c in study.read(ROOT/"cases.json")}
    selected = []
    for live,fixed in ((True,True),(True,False),(False,True),(False,False)):
        match = next((r for r in rows if r["conditions"]["E120_live"]["passed"]==live and
                      r["conditions"]["E120_fixed"]["passed"]==fixed),None)
        if match:
            selected.append(match)
    for passed in (True,False):
        match = next((r for r in rows if r["joint"]==4 and r["conditions"]["E120_live"]["passed"]==passed),None)
        if match and match not in selected:
            selected.append(match)
    folder = ROOT/"videos"
    folder.mkdir(exist_ok=True)
    clips = [render(r,cases[r["body"]],folder/f"joint{r['joint']}_{r['seed']}.webm") for r in selected]
    study.save(folder/"manifest.json",clips)
    cards = []
    for clip in clips:
        flags = ["pass" if clip["passed"][k] else "fail" for k in analysis.CONDITIONS]
        cards.append(f"<section><h2>Joint {clip['joint']} · Case {clip['seed']}</h2><p>E120 on / fixed: {flags[0]} / {flags[1]}. Ridge on / fixed: {flags[2]} / {flags[3]}.</p><video controls preload='metadata' width='756' src='{clip['file']}'></video></section>")
    (folder/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>E228 paired replays</title><main style='max-width:850px;margin:36px auto;font:17px system-ui'><h1>Online updates after a joint changes</h1><p>Each view begins with the same arm, motion and measurements. Cyan follows the measured tool and orange marks the target. Each error trace compares against the same condition's unchanged trajectory.</p>"+"".join(cards)+"</main></html>",encoding="utf8")
    print(f"Verified {len(clips)} four-way replays.",flush=True)


if __name__=="__main__":
    main()
