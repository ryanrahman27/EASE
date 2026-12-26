"""Phase-aligned measurements for the E202 nearest successful grasps."""
from collections import Counter
from functools import lru_cache
import csv
import numpy as np
from .grasp_divergence_replay import ROOT,PANELS,read,save,stem,jobpath

PHASES=("approach","descend","probe","close")
signals=("xy","height","axis","push")


@lru_cache(None)
def record(p,i):
    b=PANELS[p];t=read(b/"online/trials"/(stem(i)+".json"))
    task=read(b/"cases.json")[i]
    return from_trace(t,task)


def from_trace(t,task):
    xy=np.array(task["xy"])
    tr=t["trace"];pos=np.array([v["position"] for v in tr]);obj=np.array([v["object"] for v in tr])
    phase=np.array([v["phase"] for v in tr])
    gap=np.linalg.norm(pos[:,:2]-xy,axis=1)*1000
    scale=max(np.linalg.norm(t["calibration"][-1]["position"][:2]-xy)*1000,1)
    return dict(trial=t,xy=gap,remaining=gap/scale,initial_gap_mm=float(scale),
                height=np.abs(pos[:,2]-np.where(phase=="approach",.33,.24))*1000,
                axis=np.array([v["rotation_error"] for v in tr]),push=np.linalg.norm(obj[:,:2]-xy,axis=1)*1000,
                cube_gap=np.linalg.norm(pos[:,:2]-obj[:,:2],axis=1)*1000,
                pads=np.array([v["pads"] for v in tr]),phase=phase,xyz=pos,obj=obj)


def first_event(f,c,mult=1.):
    for phase in PHASES:
        fi=np.flatnonzero(f["phase"]==phase);ci=np.flatnonzero(c["phase"]==phase)
        n=min(len(fi),len(ci))
        if not n:continue
        def criteria(a,b):
            tests={k:(f[k][a]-c[k][b])>=v*mult for k,v in zip(signals,(8,12,.08,8))}
            if phase=="approach":
                del tests["height"]
                tests["xy"] &= f["remaining"][a]-c["remaining"][b]>=.2*mult
            return tests
        def event(j,a,b,names,mode):
            return dict(phase=phase,phase_command=j,fail_command=int(a)+1,control_command=int(b)+1,
                       alignment=mode,signals=names,failure={k:float(f[k][a]) for k in signals},
                       control={k:float(c[k][b]) for k in signals})
        a,b=fi[:n],ci[:n]
        tests=criteria(a,b)
        for j in range(n-2):
            match=[k for k,v in tests.items() if v[j:j+3].all()]
            if match:return event(j+1,a[j],b[j],match,"three consecutive phase-matched commands")
        match=[k for k,v in criteria(fi[-1],ci[-1]).items() if v]
        if match and len(fi)!=len(ci):return event(len(fi),fi[-1],ci[-1],match,"phase endpoints")
    return None


def contacts(folder,i):
    t=read(folder/"trials"/(stem(i)+".json"));logs=read(folder/"controller.json")
    tr=t["trace"];events=read(folder/"contacts.json")
    k=next(i for i,r in enumerate(tr) if r["phase"]=="close")
    v=tr[k-1];l=logs[k]
    goal=l["pick_goal"] if l["route_active"] else None
    task=read(PANELS[read(folder/"result.json")["panel"]]/"cases.json")[i]
    goal=np.r_[goal[:2] if goal is not None else task["xy"],.24]
    gap=np.array(v["position"])-goal
    metrics=dict(xy_mm=float(1000*np.linalg.norm(gap[:2])),height_mm=float(1000*abs(gap[2])),axis=v["rotation_error"],
                 object_drift_mm=float(1000*np.linalg.norm(v["object"][:2]-goal[:2])))
    checks={k:metrics[k]<=val if k!="axis" else metrics[k]<val for k,val in
            dict(xy_mm=8,height_mm=12,axis=.08,object_drift_mm=8).items()}
    def first(n):
        e=next((e for e in events if len(e["pads"])>=n),None)
        if e is None:return None
        # The 2 ms timestamp is relative to the end of calibration.
        ph=e["phase"]
        start=next((k for k,v in enumerate(tr) if v["phase"]==ph),0)
        return dict(phase=ph,tick=e["tick"],ms=2*e["tick"],phase_ms=2*e["tick"]-40*start,pads=e["pads"])
    close=[r for r in logs if r["phase"]=="close"]
    return dict(grasped=t["grasped"],completed=t["success"],close_start_command=k+1,
                metrics=metrics,failed_checks=[k for k,v in checks.items() if not v],route=l["route_active"],
                ready_at_entry=l["close_ready"],ever_ready=any(r["close_ready"] for r in close),
                ever_commanded_close=any(r["aperture"]>.001 for r in close),
                max_aperture_command=max(r["aperture"] for r in close),
                first_pad=first(1),first_bilateral=first(2),peak_pads=max([len(e["pads"]) for e in events] or [0]),
                preclose_cube_push_mm=max(np.linalg.norm(np.subtract(v["object"][:2],task["xy"])) for v in tr[:k])*1000)


def contact_split(panel,i,j):
    indexes=[]
    for case in (i,j):
        rec=record(panel,case)
        starts={p:int(np.flatnonzero(rec["phase"]==p)[0])*20 for p in PHASES}
        lengths={p:int(np.sum(rec["phase"]==p))*20 for p in PHASES}
        series={p:{} for p in PHASES}
        for e in read(jobpath(panel,case,case)/"contacts.json"):
            ph=e["phase"]
            if ph in series and e["pads"]:
                series[ph][e["tick"]-starts[ph]]=tuple(e["pads"])
        indexes.append((starts,lengths,series))
    for ph in PHASES:
        a,b=indexes
        for k in sorted(set(a[2][ph])|set(b[2][ph])):
            if not 0<k<=min(a[1][ph],b[1][ph]):continue
            left=a[2][ph].get(k,());right=b[2][ph].get(k,())
            if left!=right:return dict(phase=ph,phase_ms=2*k,failure_task_ms=2*(a[0][ph]+k),
                control_task_ms=2*(b[0][ph]+k),failure_pads=left,control_pads=right)
    return None


def main():
    pairs=[]; counts=Counter(); gates=Counter()
    for m in read(ROOT/"pairs.json"):
        p=m["panel"];i=m["failure"];j=m["control"];a=record(p,i);b=record(p,j)
        first=first_event(a,b)
        phase=first["phase"] if first else "none"
        counts[phase]+=1
        cf=contacts(jobpath(p,i,i),i);cc=contacts(jobpath(p,j,j),j)
        assert not cf["grasped"] and cc["grasped"] and cc["first_bilateral"]
        cells={}
        for key,xy,seed in [("ff",i,i),("fs",i,j),("sf",j,i),("ss",j,j)]:
            cells[key]=read(jobpath(p,xy,seed)/"result.json")
        flips={}
        tasks=read(PANELS[p]/"cases.json")
        for label,xy,left,right in (("failure_xy",i,i,j),("control_xy",j,j,i)):
            natives=read(jobpath(p,xy,left)/"trials"/(stem(xy)+".json"))
            crossed=read(jobpath(p,xy,right)/"trials"/(stem(xy)+".json"))
            if natives["grasped"]!=crossed["grasped"]:
                bad,good=(crossed,natives) if natives["grasped"] else (natives,crossed)
                flips[label]=first_event(from_trace(bad,tasks[xy]),from_trace(good,tasks[xy]))
        def fp(z):
            v=first_event(a,z)
            return v["phase"] if v else "none"
        alt=[fp(record(p,k)) for k in m["controls"]]
        for k in cf["failed_checks"]:gates[k]+=1
        pairs.append(dict(m,first=first,first_phase=phase,
            first_pad_separation=contact_split(p,i,j),initial_gap_mm=[a["initial_gap_mm"],b["initial_gap_mm"]],
            approach_reached=[x["trial"]["phases"][0]["reached"] for x in (a,b)],
            xy_at_descent_mm=[float(x["cube_gap"][np.flatnonzero(x["phase"]=="descend")[0]-1]) for x in (a,b)],
            half_margin=first_event(a,b,.5),double_margin=first_event(a,b,2),
            alternative_control_phase_counts=dict(Counter(alt)),native_failure=cf,native_control=cc,crossed=cells,same_xy_flip_first_geometry=flips))
    save(ROOT/"paired_results.json",pairs)
    fields=["panel","arm","failure","control","distance_mm","control_completed","first_phase","first_signals","failure_command",
            "control_command","alignment","failure_xy_mm","control_xy_mm","failure_height_mm","control_height_mm",
            "failure_axis","control_axis","failed_entry_checks","failure_ever_closed","control_ever_closed","failure_peak_pads",
            "control_first_bilateral_ms","grasp_failure_xy_control_seed","grasp_control_xy_failure_seed",
            "placed_failure_xy_control_seed","placed_control_xy_failure_seed"]
    with (ROOT/"per_case.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in pairs:
            e=r["first"] or {}; a=r["native_failure"];b=r["native_control"];cells=r["crossed"]
            row={k:r[k] for k in fields if k in r}
            row.update(first_signals=" ".join(e.get("signals",[])),failure_command=e.get("fail_command"),control_command=e.get("control_command"),
                alignment=e.get("alignment"),failed_entry_checks=" ".join(a["failed_checks"]),failure_ever_closed=a["ever_commanded_close"],
                control_ever_closed=b["ever_commanded_close"],failure_peak_pads=a["peak_pads"],control_first_bilateral_ms=b["first_bilateral"]["ms"],
                grasp_failure_xy_control_seed=cells["fs"]["grasped"],grasp_control_xy_failure_seed=cells["sf"]["grasped"],
                placed_failure_xy_control_seed=cells["fs"]["success"],placed_control_xy_failure_seed=cells["sf"]["success"])
            for k in ("xy_mm","height_mm","axis"):
                row["failure_"+k]=a["metrics"][k];row["control_"+k]=b["metrics"][k]
            w.writerow(row)
    negative=[]
    for panel,arm in sorted({(r["panel"],r["arm"]) for r in pairs}):
        group=next(r for r in pairs if (r["panel"],r["arm"])==(panel,arm))["controls"]
        tasks=read(PANELS[panel]/"cases.json")
        for x in group:
            other=[u for u in group if u!=x]
            if not other:continue
            y=min(other,key=lambda u:(np.linalg.norm(np.subtract(tasks[x]["xy"],tasks[u]["xy"])),u))
            negative.append(dict(panel=panel,arm=arm,case=x,nearest=y,first=first_event(record(panel,x),record(panel,y))))
    save(ROOT/"success_pair_check.json",negative)
    print("First phase",counts,"entry checks",gates,flush=True)


if __name__=="__main__":main()

