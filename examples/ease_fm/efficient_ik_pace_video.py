"""Full-mesh E233 side-by-side command replays and local gallery."""
import html

import cv2
import numpy as np
import mujoco

from . import efficient_ik_test as test
from . import efficient_ik as study
from .known_arm_tracking_video import marker, label, INK, CYAN, AMBER

ROOT = study.ROOT/'pace'
FOLDER = ROOT/"videos"
W,H = 454,302
TITLES = {"memory":"Two-step ridge","measured":"Model IK + tool sensor","short":"One-step ridge"}


def replay(row,case,m,renderer):
    scenario,seed,name = "pace",row["seed"],row["arm"]
    n = study.prev.ARMS[name][0]
    tcp = m.site("tracking_tool").id
    path = FOLDER/f"{name}_{scenario}_pose{case['pose']+1:02d}.webm"
    with np.load(ROOT/f"{seed}.npz") as archive:
        p = dict(archive)
    d,cal = study.prev.calibration(m,case)
    np.testing.assert_allclose(p["cal_path"],cal["cal_path"],atol=1e-9,rtol=0)
    camera = mujoco.MjvCamera()
    points = np.vstack([d.xpos[1:],p["target"],p["cal_xyz"]])
    camera.lookat[:] = (points.min(axis=0)+points.max(axis=0))*.5
    camera.distance = max(.8,1.75*np.linalg.norm(np.ptp(points,axis=0)))
    camera.azimuth,camera.elevation = 112,-16
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.sitegroup[:] = 0
    states = [mujoco.MjData(m) for _ in range(2)]
    stats = []
    keys = ["1_memory","2_memory"]
    titles = ["4.8 s path   /   1x playback","9.6 s path   /   2x playback"]
    traces = []
    for mult,key in enumerate(keys,1):
        target = p["target" if mult==1 else "slow_target"]
        errors = 1000*np.linalg.norm(p[key+"_xyz"]-target,axis=1)
        curve = np.sqrt((errors**2).cumsum()/np.arange(1,len(errors)+1))[mult-1::mult]
        traces.append(curve)
        stats.append(dict(rmse_mm=curve[-1],travel_rad=p[key+"_travel"],passed=bool(curve[-1]<=10)))
    upper = max(13,max(np.max(t) for t in traces)*1.08)
    def y(value):
        return 475-round(62*value/upper)
    count,max_error = 0,0.
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),25,(948,552))
    assert writer.isOpened()
    try:
        for t in range(-8,121):
            frame = np.full((552,948,3),(32,24,18),np.uint8)
            label(frame,f"{name}   /   {n} joints   /   pose {case['pose']+1}   /   E233",14,28,.68)
            stage = "Two-step ridge   /   path progress"
            phase = f"Probe {t+8}/8" if t<=0 else f"{stage}    /    {t/1.2:.0f}%"
            label(frame,phase,14,54,.52,AMBER)
            label(frame,"Tool",735,54,.53,CYAN)
            label(frame,"Target",813,54,.53,AMBER)
            for i,key in enumerate(keys):
                data = states[i]
                left = 14+i*466
                if t<=0:
                    data.qpos[:] = p["cal_state"][t+8]
                    if t==0:
                        mujoco.mj_setState(m,data,cal["cal_snapshot"],study.prev.base.exp.STATE)
                    true = p["cal_xyz"][t+8]
                else:
                    for idx in range((t-1)*(i+1),t*(i+1)):
                        data.ctrl[:n] = p[key+"_command"][idx]
                        mujoco.mj_step(m,data,nstep=round(.04/m.opt.timestep))
                        mujoco.mj_forward(m,data)
                        true = p[key+"_xyz"][idx]
                        max_error = max(max_error,float(np.linalg.norm(data.site_xpos[tcp]-true)))
                mujoco.mj_forward(m,data)
                max_error = max(max_error,float(np.linalg.norm(data.site_xpos[tcp]-true)))
                assert max_error<1e-7,(seed,t,max_error)
                renderer.update_scene(data,camera=camera,scene_option=option)
                scene = renderer.scene
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                if t>0:
                    for point in p["target"][::3]:
                        marker(scene,point,.0025,[.95,.57,.16,.55])
                    marker(scene,p["target"][t-1],.012,[1,.58,.12,.7])
                marker(scene,true,.009,[.1,.95,.97,1.])
                frame[94:94+H,left:left+W] = renderer.render()[:,:,::-1]
                label(frame,titles[i],left,83,.6)
                cv2.line(frame,(left,y(10)),(left+W-1,y(10)),AMBER,1)
                if t>0:
                    pts = np.array([(left+k*(W-1)//119,y(v)) for k,v in enumerate(traces[i][:t])],np.int32)
                    cv2.polylines(frame,[pts],False,CYAN,2,cv2.LINE_AA)
                    label(frame,f"{traces[i][t-1]:.2f} mm",left+335,82,.52)
                label(frame,"Running RMSE    /    10 mm final limit",left,504,.49)
                if t==120:
                    flag = "PASS" if stats[i]["passed"] else "FAIL"
                    label(frame,f"{flag}   {stats[i]['rmse_mm']:.2f} mm    /    {stats[i]['travel_rad']:.3f} rad",left,534,.65,
                          CYAN if stats[i]["passed"] else (123,138,255))
            for _ in range(32 if t==120 else 1):
                writer.write(frame)
                count += 1
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    frames = 0
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        frames += 1
        assert frame.shape==(552,948,3)
        if frames==count:
            assert cv2.imwrite(str(path.with_suffix(".jpg")),frame)
    cap.release()
    assert frames==count==160
    return dict(arm=name,pose=case["pose"],scenario=scenario,seed=seed,file=path.name,
                sha256=study.digest(path),frames=count,max_replay_error_m=max_error,
                passed=[s["passed"] for s in stats],rmse_mm=[float(s["rmse_mm"]) for s in stats])




def main():
    FOLDER.mkdir(exist_ok=True)
    cases = test.read(ROOT/"cases.json")
    results = test.read(ROOT/"per_episode.json")
    clips = []
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>E233 · Same path, different pace</title><style>body{max-width:1150px;margin:3vw auto;padding:2vw;background:#0f1926;color:#f4fafb;font:17px/1.5 system-ui}p{color:#cbdbe7;max-width:850px}video{width:100%}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:24px}small{color:#64ddd4}</style>
    <small>E233 &nbsp; / &nbsp; SECONDARY SIMULATION</small><h1>Same path, different pace</h1>
    <p>Both panels show the same adaptive controller. The right run gets twice as much time and is played at double speed so that target positions align. The controller receives 25 measurements per second in both runs. Travel sums absolute joint changes in radians.</p>
    <p>We show the first occurrence of each outcome per arm. A pass requires whole-path RMSE of 10 mm or less. All 64 paths enter the reported averages.</p><section>"""
    cards = []
    for arm in study.EXTERNAL:
        m = study.model_for(arm,True)
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = .54
        m.vis.headlight.diffuse[:] = .52
        m.vis.quality.offsamples = 1
        m.vis.global_.offwidth,m.vis.global_.offheight = W,H
        seen = set()
        with mujoco.Renderer(m,height=H,width=W) as renderer:
            for c in cases:
                if c["arm"]!=arm:
                    continue
                flags = tuple(r["conditions"]["memory"]["passed"] for r in results if r["seed"]==c["seed"])
                if flags in seen:
                    continue
                seen.add(flags)
                clip = replay(c,c,m,renderer)
                assert tuple(clip["passed"])==flags
                clips.append(clip)
                test.save(FOLDER/"manifest.json",clips)
                print(clip["file"],flush=True)
                status = " / ".join("Pass" if f else "Fail" for f in flags)
                filename = clip["file"]
                cards.append(f'<article><h3>{arm} · {status}</h3><video playsinline controls preload="none" poster="{filename[:-5]}.jpg" src="{filename}"></video></article>')
    (FOLDER/"index.html").write_text(header+"".join(cards)+"</section></html>",encoding="utf8")


if __name__=="__main__":
    main()
