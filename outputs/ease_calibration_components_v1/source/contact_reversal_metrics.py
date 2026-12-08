"""Event timing on the E188 native simulation clock and paired contrasts."""
import gzip
import json
import sys
import numpy as np

from .contact_reversal import CASES, ROOT, SOURCE, archives, scene_dir, read, save


def branch(xy,cal,method,diagnostic_root=None):
    root=scene_dir(xy,cal) if diagnostic_root is None else diagnostic_root
    folder,stem,logfile=archives(root,cal,method)
    tr=read(folder/"trials"/(stem+".json"))
    logs=read(logfile)
    with gzip.open(root/f"{method}_substeps.json.gz","rt") as f:steps=json.load(f)
    origin=read(SOURCE/"cases.json")[xy]["xy"]
    switch=read(root/f"case_{cal}/after_3/result.json")["switch"]
    first_close=next(i for i,z in enumerate(steps) if z["phase"]=="close")
    events={};peaks=[];ticks=[];total=0;max_preclose=0
    def mark(name,action,sub,**extra):
        if name not in events:
            events[name]=dict(action=action,substep=sub,ms_from_switch=(action-switch)*40+sub*2,**extra)
    for i,(step,l,t) in enumerate(zip(steps,logs,tr["trace"])):
        phase=step["phase"]
        for key in ("planning_attempted","route_active","close_ready","aborted"):
            if l[key]:mark(key,i,0,phase=phase,trigger=l["trigger_reason"])
        mark(phase,i,0)
        names=set(); force=0
        for j,z in enumerate(step["substeps"],1):
            delta=(np.array(z["cube"][:2])-origin)*1000
            drift=np.linalg.norm(delta)
            if i<first_close:max_preclose=max(max_preclose,float(drift))
            contacts=[c for c in z["contacts"] if c["normal_N"]>1e-8]
            active=sorted({c["geom"] for c in contacts})
            ticks.append(active);names.update(active)
            for c in contacts:force=max(force,c["normal_N"])
            if active:
                total+=1
                mark("first_contact",i,j,phase=phase,pads=active,contacts=contacts,drift_mm=drift)
                if len(active)>1:mark("bilateral",i,j,phase=phase,pads=active)
            for label,threshold in (("motion",1e-6),("one_mm",1.),("eight_mm",8.)):
                if drift>threshold:mark(label,i,j,phase=phase,xy_delta_mm=delta.tolist(),drift_mm=drift,pads=active)
        peaks.append(dict(phase=phase,pads=sorted(names),max_normal_N=force,drift_mm=float(drift)))
    ref=read(root/f"case_{cal}/after_3/result.json")
    out=ref["baseline" if method=="E120" else "switched"]
    planpath=folder/"planning/25.json"
    plan=read(planpath) if planpath.exists() else {}
    e=events.get("first_contact")
    # Use the last completed state strictly before this action to describe the
    # approach; the first contact's native solve precedes its integrated state.
    before=tr["trace"][e["action"]-1] if e and e["action"]>0 else None
    before_gap=(np.array(before["position"])-np.array([*origin,.24]))*1000 if before else None
    fields=dict(case=xy,cal=cal,method=method,switch=switch,outcome=out,events=events,preclose_peak_substep_mm=max_preclose,
                first_contact_approach_gap_mm=before_gap.tolist() if before else None,first_contact_start_axis_error=before["rotation_error"] if before else None,
                grasped=tr["grasped"],lifted=tr["lifted"],planner={k:plan.get(k) for k in ("available","kind","failure","initial_contacts") if k in plan},
                first_contact_control_aperture=logs[e["action"]]["aperture"] if e else None,contact_substeps=total)
    save(root/f"{method}_events.json",fields)
    save(root/f"{method}_steps.json",peaks)
    return fields,logs,tr,ticks


def contrast(left,right,starts):
    la,lb=left[1],right[1];ta,tb=left[2]["trace"],right[2]["trace"]
    ia,ib=starts
    records=[];first={}
    for n in range(min(len(la)-ia,len(lb)-ib)):
        a,b=ia+n,ib+n
        diff=lambda x,y:float(np.linalg.norm(np.subtract(x,y)))
        row=dict(a=a,b=b,delta_action_rad=diff(la[a]["final_action"],lb[b]["final_action"]),
                 delta_joint_pre_rad=diff(la[a]["q_before"],lb[b]["q_before"]),
                 delta_tool_post_mm=1000*diff(ta[a]["position"],tb[b]["position"]),
                 phases=[ta[a]["phase"],tb[b]["phase"]])
        for k,ok in (("distinct_command",row["delta_action_rad"]>1e-10),("distinct_pre_q",row["delta_joint_pre_rad"]>1e-10),
                     ("distinct_tool",row["delta_tool_post_mm"]>1e-7),("tool_1mm",row["delta_tool_post_mm"]>1),("tool_5mm",row["delta_tool_post_mm"]>5),
                     ("phase",row["phases"][0]!=row["phases"][1])):
            if ok:first.setdefault(k,row)
        if "contact" not in first:
            for j in range(20):
                ca=left[3][a*20+j];cb=right[3][b*20+j]
                if ca!=cb:
                    first["contact"]=dict(a=a,b=b,substep=j+1,left=ca,right=cb);break
        records.append(row)
    return dict(starts=starts,first=first,first_aligned=records[0],trajectory=records)


def run():
    branches={}; comparisons={}
    for xy in CASES:
        for cal in CASES:
            assert read(scene_dir(xy,cal)/"verified.json")["original"]==(xy==cal)
            for method in ("E120","switch"):
                branches[xy,cal,method]=branch(xy,cal,method)
            pair=[branches[xy,cal,m] for m in ("E120","switch")]
            comparisons[f"xy{xy}_cal{cal}_within"]=contrast(*pair,(0,0))
            w=pair[0][0]["switch"]
            assert comparisons[f"xy{xy}_cal{cal}_within"]["first"]["distinct_command"]["a"]==w
    for m in ("E120","switch"):
        pair=[branches[i,i,m] for i in CASES]
        comparisons[f"originals_{m}_clock"]=contrast(*pair,(0,0))
        comparisons[f"originals_{m}_switch_aligned"]=contrast(*pair,tuple(b[0]["switch"] for b in pair))
    calinfo={}
    for cal in CASES:
        pa,pb=[branches[xy,cal,"E120"] for xy in CASES]
        # XY changes over the static cube, but the histories of arm motion and
        # the complete fitted initial estimator must match for a common seed.
        assert pa[2]["calibration"]==pb[2]["calibration"]
        assert pa[2]["initial_estimator"]==pb[2]["initial_estimator"]
        np.testing.assert_array_equal(pa[1][0]["q_before"],pb[1][0]["q_before"])
    a,b=[branches[i,i,"E120"] for i in CASES]
    ca,cb=a[2]["calibration"],b[2]["calibration"]
    calinfo=dict(first_probe_command_gap_rad=float(np.linalg.norm(np.subtract(ca[0]["command"],cb[0]["command"]))),
                 first_probe_post_tool_gap_mm=float(1000*np.linalg.norm(np.subtract(ca[0]["position"],cb[0]["position"]))),
                 end_probe_tool_gap_mm=float(1000*np.linalg.norm(np.subtract(ca[-1]["position"],cb[-1]["position"]))),
                 initial_joint_gap_rad=float(np.linalg.norm(np.subtract(a[1][0]["q_before"],b[1][0]["q_before"]))),
                 same_seed_calibration_and_estimator_identical_across_xy=True)
    save(ROOT/"contrasts.json",comparisons);save(ROOT/"calibration_comparison.json",calinfo)
    save(ROOT/"results.json",[b[0] for b in branches.values()])


if __name__=="__main__":run()
