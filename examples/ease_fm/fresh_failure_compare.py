"""E214 analysis from passive 2 ms contact logs and verified native controller trajectories."""
from functools import lru_cache
import json
from pathlib import Path

import mujoco
import numpy as np

from . import fresh_failure_audit as audit
from .grasp_divergence_analysis import from_trace,first_event
from .joint5_fresh_report import write_csv

ROOT=audit.ROOT
read,save=audit.read,audit.save
PHASES=("approach","descend","probe","close","lift","transport","lower","release","retreat","settle")


@lru_cache(None)
def track(group,mode,i):
    p=audit.folder(group,mode,i)
    assert read(p/"verified.json")["exact_state_and_trace"]
    name=audit.rule.prev.stem(i)
    t=read(p/"trials"/(name+".json"))
    task=read(audit.FRESH/"fresh_cases.json" if group=="fresh" else audit.OLD/"cases.json")[i]
    ctl=read(p/"controller.json")
    with np.load(p/"contacts.npz") as buf:
        mask,table,xyz=(buf[k] for k in ("pad_mask","table","object_xyz"))
    bad=[()] * len(mask)
    for e in read(p/"forbidden.json"):
        bad[e["tick"]-1]=tuple(tuple(x) for x in e["pairs"])
    geo=from_trace(t,task)
    spans={ph:np.flatnonzero(geo["phase"]==ph) for ph in PHASES}
    assert all(np.all(np.diff(v)==1) for v in spans.values())
    return dict(p=p,t=t,task=task,ctl=ctl,mask=mask,table=table,xyz=xyz,bad=bad,g=geo,spans=spans,name=name)


def split(f,c):
    pad=forbidden=None
    for ph in PHASES:
        a,b=f["spans"][ph],c["spans"][ph]
        i,j=a[0]*20,b[0]*20
        n=min(len(a),len(b))*20
        def event(k,fval,cval):
            return dict(phase=ph,command=int(k//20+1),phase_ms=int(2*(k+1)),
                        failure=fval,control=cval)
        if pad is None:
            v=np.flatnonzero(f["mask"][i:i+n]!=c["mask"][j:j+n])
            if len(v):
                k=v[0]
                pad=event(k,int(f["mask"][i+k]),int(c["mask"][j+k]))
        if forbidden is None:
            k=next((k for k in range(n) if f["bad"][i+k]!=c["bad"][j+k]),None)
            if k is not None:forbidden=event(k,f["bad"][i+k],c["bad"][j+k])
    return pad,forbidden


def handoff(tr):
    ids=tr["spans"]["close"]
    start=ids[0]
    l=tr["ctl"][start]
    goal=np.array(l["pick_goal"] if l["pick_goal"] is not None else [*tr["task"]["xy"],.24])
    before=tr["t"]["trace"][start-1]
    gap=np.asarray(before["position"])-goal
    metrics=dict(xy_mm=1000*np.linalg.norm(gap[:2]),height_mm=1000*abs(gap[2]),axis=before["rotation_error"],
                 drift_mm=1000*np.linalg.norm(np.asarray(before["object"][:2])-goal[:2]))
    failed=[k for k,test in zip(metrics,(metrics["xy_mm"]>8,metrics["height_mm"]>12,
                metrics["axis"]>=.08,metrics["drift_mm"]>8)) if test]
    close=tr["ctl"][start:ids[-1]+1]
    m=tr["mask"][start*20:(ids[-1]+1)*20]
    attempts=[]
    for k,cmd in enumerate(close):
        if k and not close[k-1]["aligning"]:break
        v=tr["t"]["trace"][start+k-1]
        err=np.asarray(v["position"])-goal
        checks=dict(xy_mm=1000*np.linalg.norm(err[:2]),height_mm=1000*abs(err[2]),
                    axis=v["rotation_error"],drift_mm=1000*np.linalg.norm(np.asarray(v["object"][:2])-goal[:2]))
        missed=[key for key,invalid in zip(checks,(checks["xy_mm"]>8,checks["height_mm"]>12,
                      checks["axis"]>=.08,checks["drift_mm"]>8)) if invalid]
        assert bool(not missed)==cmd["close_ready"]
        attempts.append(dict(close_command=k+1,failed=missed,metrics=checks))
    persistent=sorted(set.intersection(*(set(a["failed"]) for a in attempts)))
    return dict(entry_failed_checks=failed,entry_metrics=metrics,ready_at_entry=l["close_ready"],
                ever_ready=any(r["close_ready"] for r in close),ever_closed=any(r["aperture"]>.001 for r in close),
                close_aperture_steps=sum(r["aperture"]>.001 for r in close),bilateral_close_ticks=int(sum(m==3)),
                any_pad_close=bool(np.any(m)),aborted=any(r["aborted"] for r in tr["ctl"]),route_used=any(r["route_active"] for r in tr["ctl"]),
                readiness_attempts=attempts,persistent_checks=persistent)


def analyze():
    pairs=[];rows=[]
    for spec in read(ROOT/"pairs.json"):
        i=spec["case"];mode=spec["mode"];b=spec["branch"]
        cc=spec["control"]
        f=track("fresh",b,i)
        c=track("old",cc["branch"],cc["case"])
        e=first_event(f["g"],c["g"])
        p,bad=split(f,c)
        thresholds={str(x):first_event(f["g"],c["g"],x) for x in (.5,2.)}
        alternatives=[]
        for o in spec["controls"]:
            other=track("old",o["branch"],o["case"])
            alternatives.append(dict(control=o["case"],distance_mm=o["distance_mm"],event=first_event(f["g"],other["g"])))
        hand=handoff(f);ref=handoff(c)
        rec=dict(**spec,event=e,threshold_sensitivity=thresholds,alternative_controls=alternatives,
                 first_pad_difference=p,first_bad_difference=bad,handoff=hand,control_handoff=ref,
                 same_calibration=f["t"]["calibration"]==c["t"]["calibration"],
                 grasped=f["t"]["grasped"],lifted=f["t"]["lifted"],collision=f["t"]["collision"])
        pairs.append(rec)
        rows.append(dict(case=i,mode=mode,control=cc["case"],distance_mm=cc["distance_mm"],
                         motion_phase=e["phase"] if e else None,motion_command=e["phase_command"] if e else None,
                         motion_signals=",".join(e["signals"]) if e else "",alignment=e["alignment"] if e else "",
                         pad_phase=p["phase"] if p else None,pad_phase_ms=p["phase_ms"] if p else None,
                         pad_mask_failure=p["failure"] if p else None,pad_mask_control=p["control"] if p else None,
                         forbidden_phase=bad["phase"] if bad else None,forbidden_phase_ms=bad["phase_ms"] if bad else None,
                         entry_checks=",".join(hand["entry_failed_checks"]),ever_closed=hand["ever_closed"],
                         any_pad_during_close=hand["any_pad_close"],bilateral_close_ticks=hand["bilateral_close_ticks"],
                         entry_xy_mm=hand["entry_metrics"]["xy_mm"],entry_height_error_mm=hand["entry_metrics"]["height_mm"],
                         entry_axis=hand["entry_metrics"]["axis"],entry_cube_drift_mm=hand["entry_metrics"]["drift_mm"],
                         grasped=rec["grasped"],lifted=rec["lifted"],collision=rec["collision"]))
        if mode=="gate":
            name=f["name"]
            gate=audit.archive("fresh","gate",i)
            assert read(gate/"trials"/(name+".json"))["trace"]==f["t"]["trace"]
            with np.load(gate/"states"/(name+".npz")) as g,np.load(f["p"]/"states"/(name+".npz")) as x:
                np.testing.assert_array_equal(g["states"],x["states"])
    save(ROOT/"comparisons.json",pairs)
    write_csv(ROOT/"first_divergences.csv",rows)
    return pairs


def lifted(tr):
    t=tr["t"];p=tr["p"];name=tr["name"]
    target=tr["task"]["target"]
    geom=read(p/"geometry.json")
    m=mujoco.MjModel.from_xml_path(str(p/"states"/(name+".xml")))
    d=mujoco.MjData(m)
    with np.load(p/"states"/(name+".npz")) as buf:
        s=buf["states"][-1]
    d.qpos[:],d.qvel[:]=s[:m.nq],s[m.nq:]
    mujoco.mj_forward(m,d)
    obj=d.xpos[m.body("object").id]
    addr=m.jnt_dofadr[m.joint("object_free").id]
    speed=np.linalg.norm(d.qvel[addr:addr+6])
    xy=np.linalg.norm(obj[:2]-target)
    pads={m.geom("gripper_left_pad").id,m.geom("gripper_right_pad").id}
    cube=m.geom("cube").id
    touch=any(cube in {h.geom1,h.geom2} and bool({h.geom1,h.geom2}&pads) for h in d.contact[:d.ncon])
    tests=dict(grasp=t["grasped"],lift=t["lifted"],collision_free=not any(tr["bad"]),
               xy_under_25mm=bool(xy<.025),height_within_5mm=bool(abs(obj[2]-.215)<.005),
               speed_under_threshold=bool(speed<.02),released=not touch)
    assert all(tests.values())==t["success"]
    timeline=[]
    for phase,ids in tr["spans"].items():
        lo,hi=ids[0]*20,(ids[-1]+1)*20
        end=t["trace"][ids[-1]]
        timeline.append(dict(phase=phase,commands=len(ids),end_z_mm=1000*end["object"][2],
                             end_xy_error_mm=1000*np.linalg.norm(np.subtract(end["object"][:2],target)),
                             bilateral_ticks=int(sum(tr["mask"][lo:hi]==3)),table_ticks=int(sum(tr["table"][lo:hi])),
                             bad_ticks=sum(bool(event) for event in tr["bad"][lo:hi])))
    def mark(idx):
        ph=t["trace"][idx//20]["phase"]
        return dict(phase=ph,phase_command=int(idx//20-tr["spans"][ph][0]+1),phase_ms=int((idx+1-tr["spans"][ph][0]*20)*2),
                    elapsed_ms=int((idx+1)*2),z_mm=1000*tr["xyz"][idx,2],
                    xy_error_mm=1000*np.linalg.norm(tr["xyz"][idx,:2]-target))
    release=tr["spans"]["release"][0]*20
    last=np.flatnonzero(tr["mask"]>0)[-1]
    first_bad=next((i for i,e in enumerate(tr["bad"]) if e),None)
    bad_event=None
    if first_bad is not None:
        names={k:v["body"] for k,v in geom.items()}
        bad_event=dict(mark(first_bad),pairs=tr["bad"][first_bad],
                       body_or_geom_pairs=[[names.get(k,k) for k in pair] for pair in tr["bad"][first_bad]])
    return dict(tests=tests,success=t["success"],xy_error_mm=1000*xy,final_z_mm=1000*obj[2],final_speed_norm=speed,
                final_xy=obj[:2].tolist(),target_xy=target,first_bilateral=mark(np.flatnonzero(tr["mask"]==3)[0]),
                first_lift=mark(np.flatnonzero((tr["mask"]==3)&(tr["xyz"][:,2]>.275))[0]),
                last_pad=mark(last),first_table_after_release=mark(release+np.flatnonzero(tr["table"][release:])[0]),
                first_bad=bad_event,timeline=timeline)


if __name__=="__main__":
    pairs=analyze()
    cases={}
    for r in pairs:
        if r["case"]==3:
            c=r["control"]
            cases[r["mode"]]=dict(fresh=lifted(track("fresh",r["branch"],3)),control=lifted(track("old",c["branch"],c["case"])))
    save(ROOT/"lifted_cube.json",cases)
