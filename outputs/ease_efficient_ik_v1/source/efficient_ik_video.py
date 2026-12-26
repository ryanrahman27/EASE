"""Full-mesh E233 side-by-side command replays and local gallery."""
import html

import cv2
import numpy as np
import mujoco

from . import efficient_ik_test as test
from . import efficient_ik as study
from .known_arm_tracking_video import marker, label, INK, CYAN, AMBER

ROOT = study.ROOT
FOLDER = ROOT/"videos"
W,H = 454,302
TITLES = {"memory":"Two-step ridge","measured":"Model IK + tool sensor","short":"One-step ridge"}


def replay(row,case,m,renderer):
    scenario,seed,name = row["opponent"],row["seed"],row["arm"]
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
    methods = ("memory",scenario)
    stats = [row["conditions"][k] for k in methods]
    selection = test.read(ROOT/"selection.json")
    keys = [f"{k}_{selection[k]['main']}" for k in methods]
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
            label(frame,f"{name}   /   {n} joints   /   pose {case['pose']+1}   /   E233",14,28,.68)
            stage = "Held-out design" if name in study.EXTERNAL else "Fresh path"
            phase = f"Probe {t+8}/8" if t<=0 else f"{stage}    /    {t/25:.2f} s"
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
                label(frame,TITLES[methods[i]],left,83,.6)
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



def select(rows):
    seen = set()
    for r in rows:
        for k in ("measured","short"):
            flags = tuple(r["conditions"][j]["passed"] for j in ("memory",k))
            if (k,flags) in seen or (k=="short" and flags[0]==flags[1]):
                continue
            seen.add((k,flags))
            yield dict(r,opponent=k)


def gallery(clips):
    doc = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>E233 · Tracking from measured motion</title><style>body{background:#0f1926;color:#f4fafb;font:16px/1.55 system-ui;max-width:1280px;margin:auto;padding:3vw}p{color:#c9d4e1;max-width:820px}small,a{color:#64ddd4;margin-right:18px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(470px,100%),1fr));gap:28px}article{border-top:1px solid #415569}h3{font-weight:500}h2{margin-top:48px}video{width:100%}</style>
    <small>E233 &nbsp; / &nbsp; MUJOCO SIMULATION</small><h1>Tracking from measured motion</h1>
    <p>The left controller estimates tool motion from two-step displacements. The right uses either a robot model with moderate errors or a shorter history of one-step motion. Both see noisy tool positions. The cyan tool follows the orange target along a 4.8-second path.</p>
    <p>A pass requires final tracking RMSE at or below 10 mm. The last frame also reports joint travel. Each design shows the first example of each observed outcome against model IK, plus the first gain or loss against one-step ridge where available. Clip frequencies do not represent success rates.</p>"""
    for a in study.EXTERNAL+study.FAMILIAR:
        doc += f'<a href="#{a}">{a}</a>'
    for arm in study.EXTERNAL+study.FAMILIAR:
        group = "Held out from selection" if arm in study.EXTERNAL else "Development design, fresh path"
        doc += f'<h2 id="{arm}">{arm} · {group}</h2><section>'
        for c in clips:
            if c["arm"]!=arm:
                continue
            a,b = ["Pass" if x else "Fail" for x in c["passed"]]
            f = html.escape(c["file"])
            doc += (f'<article><h3>Pose {c["pose"]+1} · {a} / {b}</h3>'
                    f'<video controls playsinline preload="none" poster="{f[:-5]}.jpg" src="{f}"></video>'
                    f'<p>Two-step ridge {c["rmse_mm"][0]:.2f} mm · {TITLES[c["scenario"]]} {c["rmse_mm"][1]:.2f} mm</p></article>')
        doc += "</section>"
    (FOLDER/"index.html").write_text(doc+"</html>",encoding="utf8")


def main():
    test.verify()
    FOLDER.mkdir(exist_ok=True)
    cases = {c["seed"]:c for c in test.read(ROOT/"cases.json")}
    rows = test.read(ROOT/"per_episode.json")
    clips = []
    for arm in study.EXTERNAL+study.FAMILIAR:
        m = study.model_for(arm,True)
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = .54
        m.vis.headlight.diffuse[:] = .52
        m.vis.quality.offsamples = 1
        m.vis.global_.offwidth,m.vis.global_.offheight = W,H
        with mujoco.Renderer(m,height=H,width=W) as renderer:
            for row in select([r for r in rows if r["arm"]==arm]):
                clip = replay(row,cases[row["seed"]],m,renderer)
                print(clip["file"],clip["max_replay_error_m"],flush=True)
                clips.append(clip)
                test.save(FOLDER/"manifest.json",clips)
        gallery(clips)


if __name__=="__main__":
    main()
