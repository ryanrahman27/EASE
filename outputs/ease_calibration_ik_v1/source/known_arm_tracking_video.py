"""Re-simulate selected commands with the full robot meshes for E230."""
import html
import cv2
import mujoco
import numpy as np

from . import known_arm_tracking as study

ROOT = study.ROOT
FOLDER = ROOT/"videos"
WIDTH,HEIGHT = 454,302
INK = (235,240,246)
CYAN = (216,212,79)
AMBER = (60,175,245)


def label(frame,words,x,y,size=.51,color=INK):
    cv2.putText(frame,words,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def marker(scene,xyz,radius,color):
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,radius),
                       np.ascontiguousarray(xyz),np.eye(3).ravel(),np.array(color,np.float32))
    scene.ngeom += 1


def joint_ring(frame,scene,anchor,left):
    """Project the hinge onto the image so an opaque link cannot hide it."""
    camera = scene.camera[0]
    center = (camera.pos+scene.camera[1].pos)/2
    delta = anchor-center
    focal = HEIGHT*camera.frustum_near/(camera.frustum_top-camera.frustum_bottom)
    scale = focal/(delta@camera.forward)
    right = np.cross(camera.forward,camera.up)
    x = round(left+WIDTH/2+scale*(delta@right))
    y = round(97+HEIGHT/2-scale*(delta@camera.up))
    cv2.circle(frame,(x,y),14,(47,21,44),4,cv2.LINE_AA)
    cv2.circle(frame,(x,y),14,(136,85,255),2,cv2.LINE_AA)


def render(row,case,model,renderer):
    name,j,seed = row["arm"],row["joint"],row["seed"]
    n = study.ARMS[name][0]
    tcp = model.site("tracking_tool").id
    path = FOLDER/f"{name}_pose{row['pose']+1:02d}_J{j}.webm"
    with np.load(ROOT/"trials"/f"{seed}.npz") as archive:
        pack = {k:archive[k] for k in archive.files}
    d,cal = study.calibration(model,case)
    np.testing.assert_allclose(cal["cal_path"],pack["cal_path"],atol=1e-9,rtol=0)
    points = np.vstack([d.xpos[1:],pack["target"],pack["cal_xyz"]])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (points.min(axis=0)+points.max(axis=0))*.5
    camera.distance = max(.8,1.72*np.linalg.norm(np.ptp(points,axis=0)))
    camera.azimuth,camera.elevation = 112,-16
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.sitegroup[:] = 0
    states = [mujoco.MjData(model) for _ in study.METHODS]
    for data in states:
        mujoco.mj_setState(model,data,cal["cal_snapshot"],study.base.exp.STATE)
        mujoco.mj_forward(model,data)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),25,(948,544))
    assert writer.isOpened()
    traces = [row["conditions"][method] for method in study.METHODS]
    low = min(-1,min(min(s["excess_mm"]) for s in traces))
    high = max(5,max(max(s["excess_mm"]) for s in traces))
    def y(v):
        return 466-int(50*(v-low)/(high-low))
    original_axes,original_quat = model.jnt_axis.copy(),model.body_quat.copy()
    count,max_error = 0,0.
    try:
        # The two policies reach distinct poses, so each requires its own
        # compensating link rotation even for the same joint and tilt.
        orientations = []
        for step in range(-8,121):
            frame = np.full((544,948,3),(32,24,18),np.uint8)
            label(frame,f"{name if name!='Kinova' else 'Kinova Gen3'}   /   {n} joints   /   pose {case['pose']+1}   /   joint {j} changes",16,28,.69)
            phase = (f"Calibration {step+8}/8" if step<=0 else
                     "Autonomous tracking" if step<60 else f"Joint {j} tilted +60 deg")
            label(frame,phase,16,55,.54,AMBER)
            label(frame,f"{max(step,0)*.04:.2f} s",850,55,.55)
            for i,method in enumerate(study.METHODS):
                left = 14+i*466
                data = states[i]
                if step<=0:
                    data.qpos[:] = pack["cal_state"][step+8]
                    mujoco.mj_forward(model,data)
                    true = pack["cal_xyz"][step+8]
                    if step==0:
                        mujoco.mj_setState(model,data,cal["cal_snapshot"],study.base.exp.STATE)
                        mujoco.mj_forward(model,data)
                else:
                    if step>60:
                        model.body_quat[:] = orientations[i]
                    branch = "pre" if step<=60 else str(j)
                    index = (step-1)%60
                    data.ctrl[:n] = pack[f"{method}_{branch}_command"][index]
                    mujoco.mj_step(model,data,nstep=round(.04/model.opt.timestep))
                    mujoco.mj_forward(model,data)
                    true = pack[f"{method}_{branch}_xyz"][index]
                    if step==60:
                        study.tilt(model,data,j)
                        orientations.append(model.body_quat.copy())
                max_error = max(max_error,float(np.linalg.norm(data.site_xpos[tcp]-true)))
                assert max_error<1e-7,(name,seed,j,step,max_error)
                renderer.update_scene(data,camera=camera,scene_option=option)
                scene = renderer.scene
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                marker(scene,true,.010,[.1,.95,.97,1.])
                if step>0:
                    marker(scene,pack["target"][(step-1)%60],.014,[1,.58,.12,.65])
                if step>=60:
                    marker(scene,data.xanchor[j-1],.021,[.98,.2,.49,.9])
                frame[97:97+HEIGHT,left:left+WIDTH] = renderer.render()[:,:,::-1]
                if step>=60:
                    joint_ring(frame,scene,data.xanchor[j-1],left)
                if step==60 and i==0:
                    model.jnt_axis[:] = original_axes
                    model.body_quat[:] = original_quat
                label(frame,"E120" if i==0 else "Tuned incremental ridge",left,83,.61)
                cv2.line(frame,(left,y(3)),(left+WIDTH-1,y(3)),AMBER,1)
                if step>60:
                    curve = traces[i]["excess_mm"][:step-60]
                    pts = np.array([(left+k*(WIDTH-1)//59,y(val)) for k,val in enumerate(curve)],np.int32)
                    cv2.polylines(frame,[pts],False,CYAN,2,cv2.LINE_AA)
                label(frame,"Extra tracking error     /     3 mm limit",left,490,.48)
                if step==120:
                    flag = "PASS" if traces[i]["passed"] else "FAIL"
                    label(frame,f"{flag}    |    Absolute RMSE {traces[i]['rmse_mm']:.2f} mm",left,525,.58)
            for _ in range(32 if step==120 else (9 if step==60 else 1)):
                writer.write(frame)
                count += 1
    finally:
        writer.release()
        model.jnt_axis[:] = original_axes
        model.body_quat[:] = original_quat
    cap = cv2.VideoCapture(str(path))
    frames = 0
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        assert frame.shape==(544,948,3)
        frames += 1
    cap.release()
    assert frames==count
    return dict(arm=name,seed=seed,joint=j,file=path.name,frames=frames,sha256=study.digest(path),
                max_replay_error_m=max_error,passes=[s["passed"] for s in traces],rmse_mm=[s["rmse_mm"] for s in traces])


def main():
    FOLDER.mkdir(exist_ok=True)
    rows = study.read(ROOT/"per_episode.json")
    cases = {c["seed"]:c for c in study.read(ROOT/"cases.json")}
    clips,sections = [],[]
    for name in study.ARMS:
        m = study.model_for(name,True)
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = .54
        m.vis.headlight.diffuse[:] = .52
        m.vis.quality.offsamples = 2
        m.vis.global_.offwidth,m.vis.global_.offheight = WIDTH,HEIGHT
        seen = set()
        cards = []
        with mujoco.Renderer(m,height=HEIGHT,width=WIDTH) as renderer:
            for row in rows:
                flags = tuple(row["conditions"][k]["passed"] for k in study.METHODS)
                if row["arm"]!=name or flags in seen:
                    continue
                seen.add(flags)
                clip = render(row,cases[row["seed"]],m,renderer)
                clips.append(clip)
                outcome = {(True,True):"Both pass",(True,False):"E120 alone passes",
                           (False,True):"Ridge alone passes",(False,False):"Both fail"}[flags]
                cards.append(f'<article><h3>Joint {clip["joint"]} · {html.escape(outcome)}</h3><video controls preload="metadata" src="{clip["file"]}"></video><p>E120 {clip["rmse_mm"][0]:.2f} mm · Ridge {clip["rmse_mm"][1]:.2f} mm</p></article>')
                print(clip["file"],"verified",flush=True)
        sections.append(f'<h2 id="{name}">{name if name!="Kinova" else "Kinova Gen3"}</h2><section>{"".join(cards)}</section>')
    study.save(FOLDER/"manifest.json",clips)
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E230 · Four-arm tracking</title>
    <style>body{background:#101823;color:#edf4f7;font:17px/1.5 system-ui;max-width:1320px;margin:auto;padding:3vw}
    a{color:#6fdddc;margin-right:24px}p{color:#c8d3da;max-width:850px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(470px,100%),1fr));gap:24px}h2{margin-top:52px}h3{font-weight:500}video{width:100%;background:#000}article{border-top:1px solid #395068}</style>
    <h1>Tracking after an unexpected joint change</h1><p>Simulated replays of the recorded commands. The cyan tool follows the orange target. Pink marks the changed joint. Each caption gives absolute tracking RMSE over the next 2.4 seconds.</p>
    <p>Pass and fail refer to the extra error above each method’s unchanged run. Crossing the orange 3 mm line once counts as a failure. Each arm shows the first observed example of each outcome.</p>"""
    links = "".join(f'<a href="#{name}">{name}</a>' for name in study.ARMS)
    (FOLDER/"index.html").write_text(header+links+"".join(sections)+"</html>",encoding="utf8")


if __name__=="__main__":
    main()
