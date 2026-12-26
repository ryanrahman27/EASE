"""Paired, family-level recovery inference and synchronized E225 video replays."""
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

from . import online_recovery as exp

ROOT=exp.ROOT
N=exp.PHASE
DT=exp.DT
WINDOW=5
BAND=3.


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


def rolling(pre,post):
    values=np.r_[pre[-(WINDOW-1):],post]
    return np.sqrt(np.convolve(values**2,np.ones(WINDOW)/WINDOW,"valid"))


def settle(excess):
    high=np.flatnonzero(excess>BAND)
    if len(high)==0:
        return "undisturbed",0.
    last=int(high[-1])+1
    return ("recovered",last*DT) if N-last>=WINDOW else ("unresolved",N*DT)


def distances(pack,method,branch):
    return 1000*np.linalg.norm(pack[f"{method}_{branch}_xyz"]-pack["target"],axis=1)


def metrics(pack,method,angle,freeze=False):
    suffix="_fixed" if freeze else ""
    key=f"{angle}{suffix}"
    before=distances(pack,method,"pre")
    sham=distances(pack,method,"0"+suffix)
    changed=distances(pack,method,key)
    excess=rolling(before,changed)-rolling(before,sham)
    outcome,seconds=settle(excess)
    return dict(outcome=outcome,seconds=seconds,post_mm=rmse(changed),sham_mm=rmse(sham),
                pre_mm=rmse(before),final_mm=rmse(changed[-5:]),peak_excess_mm=float(excess.max()),
                positive_excess_area_mm_s=float(np.maximum(excess,0).sum()*DT),
                quarter_rmse_mm=[rmse(x) for x in np.array_split(changed,4)],
                prediction_rmse_mm=rmse(pack[f"{method}_{key}_prediction_error"]),
                excess_mm=excess.tolist())


def summarize():
    exp.verify()
    assert settle(np.zeros(N))==("undisturbed",0.)
    assert settle(np.r_[np.ones(55)*4,np.zeros(5)])==("recovered",55*DT)
    assert settle(np.r_[np.ones(56)*4,np.zeros(4)])==("unresolved",N*DT)
    cases=exp.read(ROOT/"cases.json")
    families=exp.read(ROOT/"protocol.json")["families"]
    rows=[]
    for case in cases:
        for pose in range(2):
            seed=case["seed"]*10+pose
            with np.load(ROOT/"trials"/f"{seed}.npz") as v:
                assert all(np.isfinite(v[k]).all() for k in v.files if k!="cal_stamp")
                travel=1000*np.linalg.norm(np.diff(v["cal_xyz"],axis=0),axis=1).sum()
                np.testing.assert_allclose(travel,v["travel_mm"],atol=1e-12)
                conditions={}
                for method in exp.METHODS:
                    for angle in (30,60):
                        conditions[f"{method}_{angle}"]=metrics(v,method,angle)
                    if method!="exact":
                        conditions[method+"_60_fixed"]=metrics(v,method,60,True)
                rows.append(dict(seed=seed,body=case["seed"],pose=pose,family=case["family"],
                                 calibration_hash=str(v["cal_stamp"]),travel_mm=travel,conditions=conditions))
    assert len(rows)==72 and len({r["calibration_hash"] for r in rows})==72
    def aggregate(values):
        recovered=[v["seconds"] for v in values if v["outcome"]=="recovered"]
        return dict(n=len(values),time_s=np.mean([v["seconds"] for v in values]),
                    recovered_median_s=float(np.median(recovered)) if recovered else None,
                    counts={k:sum(v["outcome"]==k for v in values) for k in ("undisturbed","recovered","unresolved")},
                    within_10mm_final=sum(v["final_mm"]<=10 for v in values),
                    post_mm=np.mean([v["post_mm"] for v in values]),sham_mm=np.mean([v["sham_mm"] for v in values]),
                    excess_area=np.mean([v["positive_excess_area_mm_s"] for v in values]),
                    quarter_rmse_mm=np.mean([v["quarter_rmse_mm"] for v in values],axis=0).tolist(),
                    fraction_settled_by={str(t):np.mean([v["outcome"]!="unresolved" and v["seconds"]<=t for v in values])
                                         for t in (.4,.8,1.2,1.6,2.,2.4)})
    def pool(subset):
        return {k:aggregate([r["conditions"][k] for r in subset]) for k in rows[0]["conditions"]}
    all_conditions=pool(rows)
    by_family={f:pool([r for r in rows if r["family"]==f]) for f in families}
    draw=np.random.default_rng(225).integers(12,size=(20000,12))
    def contrast(candidate,ref,metric):
        d=np.array([by_family[f][ref][metric]-by_family[f][candidate][metric] for f in families])
        return dict(difference=float(d.mean()),ci=np.percentile(d[draw].mean(axis=1),[2.5,97.5]).tolist(),
                    families_favoring_candidate=int((d>0).sum()))
    tests={k:{m:contrast(a,b,m) for m in ("time_s","post_mm","excess_area")} for k,a,b in
           (("primary","E120_60","ridge_60"),("mild","E120_30","ridge_30"),
            ("E120_updates","E120_60","E120_60_fixed"),("ridge_updates","ridge_60","ridge_60_fixed"))}
    # Absolute tracking control and paired disturbance-only burden measure different quantities.
    primary=tests["primary"]["time_s"]
    resistance=np.array([(sum(r["conditions"]["E120_60"]["outcome"]=="undisturbed" for r in rows if r["family"]==f)
                          -sum(r["conditions"]["ridge_60"]["outcome"]=="undisturbed" for r in rows if r["family"]==f))/6
                         for f in families])
    joint_disruptions=[r for r in rows if all(r["conditions"][m+"_60"]["outcome"]!="undisturbed" for m in ("E120","ridge"))]
    descriptive=dict(in_band_gain_pp=100*resistance.mean(),
        interval_pp=(100*np.percentile(resistance[draw].mean(axis=1),[2.5,97.5])).tolist(),
        both_disrupted=len(joint_disruptions),both_disrupted_means={m:np.mean([r["conditions"][m+"_60"]["seconds"] for r in joint_disruptions])
            if joint_disruptions else None for m in ("E120","ridge")})
    result=dict(conditions=all_conditions,contrasts=tests,passes_primary=bool(primary["ci"][0]>0 and primary["difference"]>=.12),
                calibration_mm=[np.mean([r["travel_mm"] for r in rows]),min(r["travel_mm"] for r in rows),max(r["travel_mm"] for r in rows)],
                by_family=by_family,descriptive_resistance=descriptive)
    exp.save(ROOT/"per_episode.json",rows)
    exp.save(ROOT/"results.json",result)
    print(all_conditions["E120_60"],all_conditions["ridge_60"],tests["primary"],flush=True)
    return rows,result


def report(rows,result):
    cond=result["conditions"]
    e,r=cond["E120_60"],cond["ridge_60"]
    primary=result["contrasts"]["primary"]["time_s"]
    low,high=primary["ci"]
    mean,small,large=result["calibration_mm"]
    lines=["# E225 · Recovery after an unannounced change in arm kinematics","",
           f"Online E120 took {e['time_s']:.3f} s on average to settle after a 60° change in the third hinge axis. Online ridge took {r['time_s']:.3f} s. The paired ridge-minus-E120 difference was {primary['difference']:+.3f} s (95% family-bootstrap interval {low:+.3f} to {high:+.3f}). The predeclared faster-E120 criterion {'passed' if result['passes_primary'] else 'was not met'}.",
           "", "## Test design","",
           "Twelve fresh procedural six-joint axis families were excluded from all axis catalogs audited in E224 and from both of E224’s family splits. Three bodies per family and two starting poses per body gave 72 cases. All cases used gravity-compensated, collision-disabled free-space dynamics. Each controller tracked the same 2.4-second Cartesian target loop twice. At the midpoint the simulator rotated joint 3’s hinge axis in its local frame by 60°, by 30° in a secondary test, or by 0° for the paired unchanged trajectory. The hinge rest orientation was recomputed at the current joint angle. The simulator verified continuity of all world link positions and rotations and verified the prescribed axis angle. The intervention changes future motion without instantly changing tool position. This is a simulated joint reconfiguration, with no estimator access to the new axis or change time.",
           "", f"All controllers started from identical eight-command calibration histories, actuator state and poses. Mean calibration tool travel was {mean:.2f} mm (range {small:.2f}–{large:.2f}). The controller updated every 40 ms with the same target and paired 0.5 mm Cartesian observation noise. Each method’s changed, unchanged and frozen-map suffixes forked from its own identical pre-change simulator state and estimator history. Across estimators, pre-change tracking could produce different switch poses. No weights, cutoff or regularization strength were tuned here.",
           "", "## Recovery time and accuracy","",
           "At each command, trailing five-command tracking RMSE on the changed trajectory was compared with the same controller’s synchronized unchanged trajectory. A case settled when error stayed within 3 mm above that reference for the rest of the episode, with at least five confirming samples. Time marks the start of this sustained return. Cases that never exceeded the band contribute zero. Unresolved cases contribute the 2.4-second observation limit, so long-run recovery time remains unknown. The conditional median below only includes cases that left the band and subsequently recovered.",
           "", "| Third-axis change | Estimator | Capped mean (s) | Never outside | Recovered after leaving | Unresolved | Median among recovered (s) | Post RMSE (mm) | Final RMSE ≤10 mm |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for angle in (60,30):
        for m in exp.METHODS:
            a=cond[f"{m}_{angle}"]
            c=a["counts"]
            t=a["recovered_median_s"]
            median="—" if t is None else f"{t:.2f}"
            lines.append(f"| {angle}° | {m} | {a['time_s']:.3f} | {c['undisturbed']} | {c['recovered']} | {c['unresolved']} | {median} | {a['post_mm']:.2f} | {a['within_10mm_final']}/72 |")
    lines.extend(["","The exact-Jacobian row is a privileged reference that immediately receives the changed kinematics. The fixed target was generated before reconfiguration, so some changes can also affect task difficulty. The time metric is relative to each estimator’s own unchanged performance; the absolute post-change RMSE and final 10 mm check give the corresponding tracking accuracy.",
             "", "## Contribution of online updates","",
             "| Estimator | Live post-change RMSE (mm) | Frozen-map post-change RMSE (mm) | Live unchanged RMSE (mm) | Frozen unchanged RMSE (mm) |",
             "|---|---:|---:|---:|---:|"])
    for m in ("E120","ridge"):
        a,b=cond[m+"_60"],cond[m+"_60_fixed"]
        lines.append(f"| {m} | {a['post_mm']:.2f} | {b['post_mm']:.2f} | {a['sham_mm']:.2f} | {b['sham_mm']:.2f} |")
    lines.extend(["","The freeze ablation holds the last motion map fixed after command 60 and continues to use live Cartesian feedback. Large frozen errors on the unchanged loop also reflect the cost of running a local linear map open to model drift through a changing posture.",
         "", "## Per-family primary comparison","",
         "| Starting joint axes | E120 mean (s) | Ridge mean (s) | E120 post RMSE (mm) | Ridge post RMSE (mm) |","|---|---:|---:|---:|---:|"])
    for f,group in result["by_family"].items():
        a,b=group["E120_60"],group["ridge_60"]
        lines.append(f"| {f} | {a['time_s']:.3f} | {b['time_s']:.3f} | {a['post_mm']:.2f} | {b['post_mm']:.2f} |")
    lines.extend(["","The primary interval resamples complete families 20,000 times. An E120 speed advantage required a positive lower bound and an improvement of at least 0.12 s. All 72 cases enter the primary estimate. State archives contain every target, executed joint configuration, tool position, command, estimator prediction error and local map error. The unchanged and changed branches share their stored prefix. Videos display paired executed states, synchronized unchanged-reference errors and both recovery outcomes.",
         "", "[Locked protocol](protocol.json) · [All results and paired intervals](results.json) · [Per-case outcomes and recovery curves](per_episode.json) · [Trial archives](trials/) · [Recovery and failure videos](videos/index.html)"])
    lines.extend(["", "## How many had settled by each time?", "",
        "Shares include cases that never left the band. The clock starts at reconfiguration and requires sustained return through the observation horizon.", "",
        "| After the 60° change | E120 | Ridge |","|---|---:|---:|"])
    for t,v in e["fraction_settled_by"].items():
        lines.append(f"| {t} s | {100*v:.1f}% | {100*r['fraction_settled_by'][t]:.1f}% |")
    desc=result["descriptive_resistance"]
    dlo,dhi=desc["interval_pp"]
    lines.extend(["",f"E120 stayed inside the primary band throughout {e['counts']['undisturbed']}/72 episodes, compared with {r['counts']['undisturbed']}/72 for ridge. The descriptive paired difference was {desc['in_band_gain_pp']:+.1f} percentage points [{dlo:+.1f}, {dhi:+.1f}]. Among the {desc['both_disrupted']} cases where both left the band, capped mean settling times were {desc['both_disrupted_means']['E120']:.2f} s and {desc['both_disrupted_means']['ridge']:.2f} s respectively. This outcome-selected subgroup describes the sample; the full-cohort comparison remains primary."])
    if (ROOT/"handoff_results.json").exists():
        handoff=exp.read(ROOT/"handoff_results.json")["results"]
        lines.extend(["","## Identical-state handoff and threshold sensitivity","",
            "In the secondary matched-state test, the exact-Jacobian controller drove the common first loop. Both adaptive estimators received its same noisy joint and tool history, then took control from the same saved state. Neither received the exact map. Both continued updating through the second loop. These secondary checks reuse the same families.", "",
            "| Prefix driver | Excess-error band | E120 mean (s) | Ridge mean (s) | Ridge minus E120 (s), 95% interval |",
            "|---|---:|---:|---:|---:|"])
        for setting,label in (("main","Own controller"),("shared","Common reference")):
            for band in (1,3,5):
                s=handoff[f"{setting}_{band}"]
                lines.append(f"| {label} | {band} mm | {s['E120']:.3f} | {s['ridge']:.3f} | {s['gain']:+.3f} [{s['interval'][0]:+.3f}, {s['interval'][1]:+.3f}] |")
        lines.extend(["", "[Matched-state results](handoff_results.json) · [Executed states](handoffs/)"])
    if (ROOT/"implementation_checks.json").exists():
        qa=exp.read(ROOT/"implementation_checks.json")
        err=max(x["compiled_vs_runtime_max_joint_rad"] for x in qa)
        lines.extend(["",f"An independently recompiled changed model reproduced a 40 ms joint command on one arm from each of the 12 families, with maximum joint-position difference {err:.2g} radians. The first test case also reproduced both original E224 controller implementations through all 60 prefix commands. [Numerical checks](implementation_checks.json)"])
    lines.extend(["","[Reproduction instructions](reproduction.md)"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def render(row,case,label,path):
    with np.load(ROOT/"trials"/f"{row['seed']}.npz") as v:
        data={k:v[k] for k in v.files}
    methods=("E120","ridge")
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
    summaries=[row["conditions"][m+"_60"] for m in methods]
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
                      f"Tracking   {step*DT:.2f} s    |    "+("original hinge" if step<N else "hinge 3 tilted 60 deg"))
            text(subtitle,12,52,.54)
            for j,m in enumerate(methods):
                env,ren=envs[j],renderers[j]
                left=8+402*j
                if step<=0:
                    state=data["cal_state"][step+8];pos=data["cal_xyz"][step+8]
                else:
                    branch="pre" if step<=N else "60";idx=(step-1)%N
                    state=data[f"{m}_{branch}_state"][idx];pos=data[f"{m}_{branch}_xyz"][idx]
                env.data.qpos[:]=state
                mujoco.mj_forward(env.model,env.data)
                if step==N:
                    exp.change_axis(env,60)
                np.testing.assert_allclose(env.data.site_xpos[env.site],pos,atol=1e-10,rtol=0)
                ren.update_scene(env.data,cam)
                sc=ren.scene
                sc.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                for loc,sz,color in [(pos,.014,[.1,.95,1.,1.])]+([] if step<=0 else [(data["target"][(step-1)%N],.018,[1,.6,.1,.65])]):
                    mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,sz),
                        np.ascontiguousarray(loc),np.eye(3).ravel(),np.array(color,np.float32))
                    sc.ngeom+=1
                jid=env.model.joint("j2").id
                geom=sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,np.ones(3)*.01,np.zeros(3),np.eye(3).ravel(),np.array([.9,.25,.55,1.],np.float32))
                mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.017,env.data.xanchor[jid]-.055*env.data.xaxis[jid],env.data.xanchor[jid]+.17*env.data.xaxis[jid]);sc.ngeom+=1
                img[83:309,left:left+390]=ren.render()[:,:,::-1]
                text("Online "+m,left,75,.57)
                cv2.line(img,(left+4,yp(BAND)),(left+384,yp(BAND)),(62,152,230),1)
                if step>N:
                    series=summaries[j]["excess_mm"][:step-N]
                    pts=np.array([[left+4+i*380//59,yp(val)] for i,val in enumerate(series)],np.int32)
                    cv2.polylines(img,[pts],False,(211,216,87),2,cv2.LINE_AA)
                    cv2.circle(img,tuple(pts[-1]),2,(211,216,87),-1)
                text("Excess vs unchanged tracking   |   3 mm band",left,404,.43)
                if step==2*N:
                    s=summaries[j]
                    outcome=s["outcome"]+(" at %.2f s"%s["seconds"] if s["outcome"]=="recovered" else "")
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
    return dict(file=path.name,episode=row["seed"],label=label,frames=frames,sha256=exp.digest(path))


def videos(rows):
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cases={c["seed"]:c for c in exp.read(ROOT/"cases.json")}
    selected=[]
    for a,b,label in (("recovered","recovered","both recover"),("recovered","unresolved","E120 recovers"),
                      ("unresolved","recovered","ridge recovers"),("unresolved","unresolved","both unresolved")):
        match=next((r for r in rows if (r["conditions"]["E120_60"]["outcome"],r["conditions"]["ridge_60"]["outcome"])==(a,b)),None)
        if match:selected.append((match,label))
    for m in ("E120","ridge"):
        for state in ("recovered","unresolved","undisturbed"):
            if not any(r["conditions"][m+"_60"]["outcome"]==state for r,_ in selected):
                match=next((r for r in rows if r["conditions"][m+"_60"]["outcome"]==state),None)
                if match:selected.append((match,f"{m} {state}"))
    clips=[render(r,cases[r["body"]],label,folder/f"case_{r['seed']}.webm") for r,label in selected]
    cards="".join(f'<section><h2>{v["label"].capitalize()}</h2><video controls preload="metadata" style="width:100%" src="{v["file"]}"></video></section>' for v in clips)
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>E225 recovery replays</title><main style="font:17px system-ui;max-width:880px;margin:40px auto"><h1>Recovery after joint reconfiguration</h1><p>At 2.40 seconds the pink hinge axis tilts by 60°. Amber marks the target and cyan the measured gripper. Each lower trace shows excess tracking error against the same estimator’s unchanged replay. Clips are the first available episodes in the listed outcome categories.</p>'+cards+'</main>',encoding="utf8")
    exp.save(folder/"manifest.json",dict(videos=clips))


if __name__=="__main__":
    rows,result=summarize()
    report(rows,result)
    if "report-only" not in sys.argv:videos(rows)
