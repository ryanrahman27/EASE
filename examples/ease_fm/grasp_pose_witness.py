"""Privileged static open-gripper feasibility check on the E202 native pairs."""
from collections import Counter
from pathlib import Path
import csv
import shutil
import numpy as np
import mujoco
from scipy.optimize import least_squares
from .grasp_divergence_replay import ROOT,PANELS,read,save,stem,digest

OUT=ROOT/"pose_feasibility"


def search(p,i,partner):
    b=PANELS[p];tasks=read(b/"cases.json")
    def snapshots(k):
        name=stem(k);trace=read(b/"online/trials"/(name+".json"))["trace"]
        with np.load(b/"online/states"/(name+".npz")) as pack:states=pack["states"]
        close=next(j for j,r in enumerate(trace) if r["phase"]=="close")
        desc=next(j for j,r in enumerate(trace) if r["phase"]=="descend")
        return states[0],states[desc-1,:6],states[close-1,:6]
    native,hover,close=snapshots(i)
    partner_q=snapshots(partner)[2]
    model=mujoco.MjModel.from_xml_path(str(b/"online/states"/(stem(i)+".xml")));data=mujoco.MjData(model)
    site=model.site("grasp_center").id;cube=model.geom("cube").id;table=model.geom("table").id
    xy=np.array(tasks[i]["xy"]);axis=np.array([0.,0.,1.])
    data.qpos[:]=native[:model.nq];data.qpos[6:8]=0;data.qvel[:]=0
    assert all(model.joint(j).name==f"j{j}" for j in range(6))
    def setpose(q):
        data.qpos[:6]=q;mujoco.mj_forward(model,data)
    def metrics():
        dp=data.site_xpos[site]-np.r_[xy,.24]
        return dict(xy_mm=float(np.linalg.norm(dp[:2])*1000),z_mm=float(abs(dp[2])*1000),
                    axis=float(np.linalg.norm(data.site_xmat[site].reshape(3,3)[:,2]-axis)))
    def collision():
        return any(c.dist<=0 and {int(c.geom1),int(c.geom2)}!={cube,table} for c in data.contact[:data.ncon])
    def path_ok(q):
        n=max(1,int(np.ceil(np.max(np.abs(q-hover))/np.deg2rad(2))))
        for pos in np.linspace(hover,q,n+1):
            setpose(pos)
            if collision():return False,n+1
        return True,n+1
    bounds=model.jnt_range[:6].T
    rng=np.random.default_rng([202,tasks[i]["arm"]["seed"],i])
    seeds=[close,hover,partner_q,np.array(tasks[i]["home"]),*rng.uniform(-2.25,2.25,(12,6))]
    witnesses=[];attempts=0
    for dz in (0,.006,-.006):
        goal=np.r_[xy,.24+dz]
        def residual(q):
            setpose(q)
            return np.r_[data.site_xpos[site]-goal,.15*(data.site_xmat[site].reshape(3,3)[:,2]-axis)]
        def jac(q):
            setpose(q);jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
            mujoco.mj_jacSite(model,data,jp,jr,site)
            z=data.site_xmat[site].reshape(3,3)[:,2]
            return np.vstack([jp[:,:6],.15*np.cross(jr[:,:6].T,z).T])
        for j,start in enumerate(seeds):
            attempts+=1
            q=least_squares(residual,np.clip(start,*bounds),jac=jac,bounds=tuple(bounds),max_nfev=100).x
            setpose(q);m=metrics()
            if m["xy_mm"]>8 or m["z_mm"]>12 or m["axis"]>=.08 or collision():continue
            ok,n=path_ok(q)
            witnesses.append(dict(q=q.tolist(),metrics=m,sampled_route_clear=ok,route_samples=n,
                     max_joint_change_from_hover=float(np.max(abs(q-hover))),restart=j,nominal_z_offset=dz))
            if ok:break
        if any(w["sampled_route_clear"] for w in witnesses):break
    witnesses.sort(key=lambda w:(not w["sampled_route_clear"],w["max_joint_change_from_hover"]))
    return dict(panel=p,case=i,arm=tasks[i]["arm"]["seed"],attempts=attempts,witness=witnesses[0] if witnesses else None,
                hover_q=hover.tolist(),nominal_xy=xy.tolist())


def main():
    pairs=read(ROOT/"pairs.json");rows=[];cache={}
    for m in pairs:
        p=m["panel"]
        result={}
        for tag,i,j in (("failure",m["failure"],m["control"]),("control",m["control"],m["failure"])):
            if (p,i) not in cache:
                cache[p,i]=search(p,i,j)
            result[tag]=cache[p,i]
        rows.append(dict(panel=p,failure=m["failure"],control=m["control"],**{k+"_result":v for k,v in result.items()}))
    save(OUT/"paired.json",rows)
    summary={}
    for name in ("failure","control"):
        unique={(r["panel"],r[name]):r[name+"_result"] for r in rows}
        summary[name]=dict(unique=len(unique),witness=sum(v["witness"] is not None for v in unique.values()),
                           route=sum(bool(v["witness"] and v["witness"]["sampled_route_clear"]) for v in unique.values()))
    save(OUT/"summary.json",summary)
    f=summary["failure"];c=summary["control"]
    doc=["# Privileged diagnostic of grasp-pose feasibility","",
        f"Among {f['unique']} native failure placements, numerical inverse kinematics found {f['witness']} collision-free open-gripper poses satisfying the original geometric tolerances. For {f['route']} placements, joint interpolation from E120’s recorded descent-entry posture to a witness also passed the sampled collision test. Among {c['unique']} distinct grasp controls the corresponding counts were {c['witness']} and {c['route']}.",
        "","The check uses the exact simulator model and has access to the task coordinates. The cube is at its recorded initial position, fingers fully open and joints within their original limits. The target is the nominal XY, 240 mm height and a vertical tool axis, with the frozen 8 mm horizontal, 12 mm vertical and 0.08 axis tolerances. Only cube/table contact is allowed. Analytic site Jacobians and bounded least squares are used. Initializations include native hover and close postures, one successful counterpart or paired counterpart, home and twelve random joint configurations; nominal and ±6 mm height objectives are attempted as needed. Geometry and route witnesses are saved for inspection.",
        "","This is a static existence test. A missing witness is inconclusive. The route check samples joint interpolation at up to two-degree spacing with open fingers and the cube fixed. It does not establish continuous clearance, dynamic trackability, a successful close, or deployable E120 performance.",
        "","[Joint configurations and residuals](paired.json) · [Matched rollout report](../report.md)"]
    (OUT/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    print(summary,flush=True)


if __name__=="__main__":main()

