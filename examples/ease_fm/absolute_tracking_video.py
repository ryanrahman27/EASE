"""E229 autonomous tracking, adapted from the E227 physical state renderer."""
import cv2
import mujoco
import numpy as np

from .absolute_tracking import ROOT, exp, read
from .joint_location_transfer import tilt

N = exp.PHASE
DT = exp.DT
BAND = 3.


def render(row,case,site,label,path):
    with np.load(ROOT/"trials"/f"{row['seed']}.npz") as v:
        data={k:v[k] for k in v.files}
    methods=("E120",read(ROOT/"selection.json")["winner"])
    envs=[exp.track.environment(case) for _ in methods]
    for env in envs:
        env.model.vis.headlight.active=1
        env.model.vis.headlight.ambient[:]=.8
        env.model.vis.headlight.diffuse[:]=.8
        env.model.light_castshadow[:]=0
        arm_geoms=(env.model.geom_bodyid>=env.model.body("link0").id)&(env.model.geom_bodyid<env.obj)
        env.model.geom_rgba[arm_geoms,:3]=[.70,.78,.85]
    renderers=[mujoco.Renderer(e.model,height=226,width=390) for e in envs]
    cam=mujoco.MjvCamera()
    cam.lookat[:]=.52*data["cal_xyz"][-1]+.48*envs[0].model.body_pos[envs[0].model.body("link0").id]
    cam.distance,cam.azimuth,cam.elevation=1.55,130,-20
    summaries=[row["conditions"][m] for m in methods]
    ceiling=max(6,max(max(s["excess_mm"]) for s in summaries)*1.12)
    floor=min(-2,min(min(s["excess_mm"]) for s in summaries)*1.12)
    def yp(v):
        return int(384-58*(v-floor)/(ceiling-floor))
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),25,(816,452))
    assert writer.isOpened()
    count=0
    try:
        for step in range(-8,2*N+1):
            img=np.full((452,816,3),(31,25,22),np.uint8)
            def text(s,x,y,size=.48,color=(234,238,242)):
                cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            text(f"{case['family']}   /   pose {row['pose']+1}   /   {label}",12,26,.65)
            subtitle=(f"Identical calibration   {step+8}/8" if step<=0 else
                      f"Tracking   {step*DT:.2f} s    |    "+("original hinge" if step<N else f"joint {site} tilted +60 deg"))
            text(subtitle,12,52,.54)
            for j,m in enumerate(methods):
                env,ren=envs[j],renderers[j]
                left=8+402*j
                if step<=0:
                    state=data["cal_state"][step+8];pos=data["cal_xyz"][step+8]
                else:
                    branch="pre" if step<=N else str(site);idx=(step-1)%N
                    state=data[f"{m}_{branch}_state"][idx];pos=data[f"{m}_{branch}_xyz"][idx]
                env.data.qpos[:]=state
                mujoco.mj_forward(env.model,env.data)
                if step==N:
                    tilt(env,site)
                np.testing.assert_allclose(env.data.site_xpos[env.site],pos,atol=1e-10,rtol=0)
                ren.update_scene(env.data,cam)
                sc=ren.scene
                sc.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                for loc,sz,color in [(pos,.014,[.1,.95,1.,1.])]+([] if step<=0 else [(data["target"][(step-1)%N],.018,[1,.6,.1,.65])]):
                    mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,sz),
                        np.ascontiguousarray(loc),np.eye(3).ravel(),np.array(color,np.float32))
                    sc.ngeom+=1
                jid=env.model.joint(f"j{site-1}").id
                geom=sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,np.ones(3)*.01,np.zeros(3),np.eye(3).ravel(),np.array([.9,.25,.55,1.],np.float32))
                mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.017,env.data.xanchor[jid]-.055*env.data.xaxis[jid],env.data.xanchor[jid]+.17*env.data.xaxis[jid]);sc.ngeom+=1
                img[83:309,left:left+390]=ren.render()[:,:,::-1]
                text("E120 reference" if j==0 else "Selected analytical fit",left,75,.57)
                cv2.line(img,(left+4,yp(BAND)),(left+384,yp(BAND)),(62,152,230),1)
                if step>N:
                    series=summaries[j]["excess_mm"][:step-N]
                    pts=np.array([[left+4+i*380//59,yp(val)] for i,val in enumerate(series)],np.int32)
                    cv2.polylines(img,[pts],False,(211,216,87),2,cv2.LINE_AA)
                    cv2.circle(img,tuple(pts[-1]),2,(211,216,87),-1)
                text("Excess vs unchanged tracking   |   3 mm band",left,404,.43)
                if step==2*N:
                    s=summaries[j]
                    outcome=("PASS" if s["pass"] else "FAIL")+f"    Tracking RMSE {s['rmse_mm']:.2f} mm"
                    text(outcome,left,435,.62)
            repeat=28 if step==2*N else (10 if step==N else 1)
            for _ in range(repeat):writer.write(img);count+=1
    finally:
        writer.release()
        for renderer in renderers:renderer.close()
    decoder=cv2.VideoCapture(str(path))
    frames=0
    while True:
        ok,im=decoder.read()
        if not ok:break
        assert im.shape==(452,816,3)
        frames+=1
    decoder.release()
    assert frames==count
    return dict(file=path.name,episode=row["seed"],site=site,label=label,frames=frames,sha256=exp.digest(path))
