"""Full-mesh E232 side-by-side command replays and local gallery."""
import html
import sys
import cv2
import numpy as np
import mujoco

from . import travel_ik as study
from .known_arm_tracking_video import marker, label, INK, CYAN, AMBER

ROOT = study.ROOT/"accuracy_first" if "accuracy_first" in sys.argv else study.ROOT
MODE = "frozen" if "frozen" in sys.argv else "matched"
FOLDER = ROOT/("frozen_videos" if MODE=="frozen" else "videos")
W,H = 454,302
NAMES = {"exact":"Accurate model","moderate":"Moderate errors"}
if MODE=="frozen":
    NAMES = {"moderate":"Moderate errors"}
TITLES = ("Adaptive IK","Model IK + measured XYZ")
OUTCOME = {(True,True):"Both pass",(True,False):"Adaptive alone passes",
           (False,True):"Model IK alone passes",(False,False):"Both fail"}


def replay(row,case,m,renderer):
    scenario,seed,name = row["scenario"],row["seed"],row["arm"]
    n = study.prev.ARMS[name][0]
    tcp = m.site("tracking_tool").id
    path = FOLDER/f"{name}_{scenario}_pose{case['pose']+1:02d}.webm"
    with np.load(ROOT/"trials"/f"{seed}.npz") as archive:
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
    stats = [row["conditions"][k] for k in study.METHODS[:2]]
    traces = []
    for s in stats:
        errors = np.array(s["absolute_mm"])
        traces.append(np.sqrt((errors**2).cumsum()/np.arange(1,121)))
    upper = max(13,max(np.max(t) for t in traces)*1.08)
    def y(value):
        return 475-round(62*value/upper)
    count,max_error = 0,0.
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),25,(948,552))
    assert writer.isOpened()
    try:
        for t in range(-8,121):
            frame = np.full((552,948,3),(32,24,18),np.uint8)
            label(frame,f"{name}   /   {n} joints   /   pose {case['pose']+1}   /   {NAMES[scenario]}",14,28,.68)
            stage = "Matched travel" if MODE=="matched" else "Fixed settings"
            phase = f"Probe {t+8}/8" if t<=0 else f"{stage}    /    {t/25:.2f} s"
            label(frame,phase,14,54,.52,AMBER)
            label(frame,"Tool",735,54,.53,CYAN)
            label(frame,"Target",813,54,.53,AMBER)
            for i,key in enumerate([f"{MODE}_{scenario}_{k}" for k in study.METHODS]):
                data = states[i]
                left = 14+i*466
                if t<=0:
                    data.qpos[:] = p["cal_state"][t+8]
                    if t==0:
                        mujoco.mj_setState(m,data,cal["cal_snapshot"],study.prev.base.exp.STATE)
                    true = p["cal_xyz"][t+8]
                else:
                    data.ctrl[:n] = p[key+"_command"][t-1]
                    mujoco.mj_step(m,data,nstep=round(.04/m.opt.timestep))
                    true = p[key+"_xyz"][t-1]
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
                label(frame,TITLES[i],left,83,.6)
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
                passed=[s["passed"] for s in stats],rmse_mm=[s["rmse_mm"] for s in stats])


def gallery(clips):
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>E232 · Adaptive and model IK</title><style>body{background:#0d1722;color:#f5f7fa;font:16px/1.5 system-ui;max-width:1330px;margin:auto;padding:3vw}
    a,small{color:#74e1dc;margin-right:20px}p{color:#c6d3e1;max-width:850px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:24px}
    h2{margin-top:50px}h3{font-weight:500}video{width:100%;background:#000}article{border-top:1px solid #385064}summary{cursor:pointer}</style>
    <small>E232 &nbsp; / &nbsp; MUJOCO TRACKING</small><h1>Matched joint travel on new paths</h1>
    <p>Both controllers receive the same tool sensing and target stream. Cyan marks the tool, orange the target.
    A pass requires final whole-path RMSE at or below 10 mm. The line shows cumulative RMSE and may cross the threshold during a passing run.</p>
    <p>Each arm shows the first occurrence of every observed paired outcome under accurate and moderate models.
    Model errors affect only the conventional controller. Each clip uses the offline matched pair. The run with more joint motion receives a smaller command cap based only on its actual travel. These examples are selected by outcome, so their frequency does not estimate success rates.</p>
    <p>Moderate errors combine 2° per joint, 4° base yaw and a 20 mm tool offset. The final readout reports summed absolute joint travel over 120 steps.</p>"""
    if ROOT!=study.ROOT:
        header = header.replace("Matched joint travel on new paths","Accuracy-first sensitivity check")
    if MODE=="frozen":
        header = header.replace("accurate and moderate models","moderate model errors")
        header = header.replace("Each clip uses the offline matched pair. The run with more joint motion receives a smaller command cap based only on its actual travel.",
                                "Both use their development settings with the original 0.04 rad command cap. Travel is unrestricted beyond this cap and differs by controller.")
    sections = []
    for name in study.prev.ARMS:
        cards = []
        for c in clips:
            if c["arm"]!=name:
                continue
            outcome = OUTCOME[tuple(c["passed"])]
            f = html.escape(c["file"])
            cards.append(f'<article><h3>{NAMES[c["scenario"]]} · {outcome}</h3>'
                         f'<video controls playsinline preload="none" poster="{f[:-5]}.jpg" src="{f}"></video>'
                         f'<p>Pose {c["pose"]+1} · Adaptive {c["rmse_mm"][0]:.2f} mm · Model {c["rmse_mm"][1]:.2f} mm</p></article>')
        sections.append(f'<h2 id="{name}">{name}</h2><section>{"".join(cards)}</section>')
    nav = "".join(f'<a href="#{name}">{name}</a>' for name in study.prev.ARMS)
    (FOLDER/"index.html").write_text(header+nav+"".join(sections)+"</html>",encoding="utf8")


def main():
    study.verify(True)
    FOLDER.mkdir(exist_ok=True)
    cases = {c["seed"]:c for c in study.read(study.ROOT/"cases.json")}
    rows = study.read(ROOT/"per_episode.json")
    clips = []
    for arm in study.prev.ARMS:
        m = study.prev.model_for(arm,True)
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = .54
        m.vis.headlight.diffuse[:] = .52
        m.vis.quality.offsamples = 2
        m.vis.global_.offwidth,m.vis.global_.offheight = W,H
        with mujoco.Renderer(m,height=H,width=W) as renderer:
            for s in NAMES:
                seen = set()
                for r in rows:
                    if r["mode"]!=MODE or r["arm"]!=arm or r["scenario"]!=s:
                        continue
                    flags = tuple(r["conditions"][k]["passed"] for k in study.METHODS[:2])
                    if flags in seen:
                        continue
                    seen.add(flags)
                    clip = replay(r,cases[r["seed"]],m,renderer)
                    clips.append(clip)
                    study.save(FOLDER/"manifest.json",clips)
                    print(clip["file"],clip["max_replay_error_m"],flush=True)

        gallery(clips)


if __name__=="__main__":
    main()
