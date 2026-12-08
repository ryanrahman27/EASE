"""Matched action, tool and native contact comparisons for E191."""
import gzip
import json
from itertools import combinations
import numpy as np

from . import contact_reversal_metrics as metrics
from .placement208_replay import ROOT, CASE, SEEDS, CELLS, METHODS, folder, sources, archives, read, save, panel


def distance(a,b):
    return float(np.linalg.norm(np.subtract(a,b)))


def load(seed,swap,method,origin):
    root=folder(seed,swap)
    f,stem,log=archives(root,CASE,method)
    logs=read(log)
    tr=read(f/"trials"/f"{stem}.json")
    ev=read(root/f"{method}_events.json")
    peaks=read(root/f"{method}_steps.json")
    with gzip.open(root/f"{method}_substeps.json.gz","rt") as stream:
        raw=json.load(stream)
    ticks=[]
    names={}
    preclose_loaded=[]
    preclose_normal_impulse=0.
    close=ev["events"]["close"]["action"]
    for i,step in enumerate(raw):
        for j,tick in enumerate(step["substeps"],1):
            forces={}
            for point in tick["contacts"]:
                if point["normal_N"]>1e-8:
                    geom=point["geom"]
                    forces[geom]=forces.get(geom,0.)+point["normal_N"]
                    names.setdefault(geom,dict(action=i,substep=j,phase=step["phase"]))
            ticks.append(sorted(forces))
            if i<close and forces:
                preclose_loaded.append(20*i+j)
                preclose_normal_impulse+=.002*sum(forces.values())
    events=ev["events"]
    sw=ev["switch"]
    close_pre=tr["trace"][close-1]
    before_switch=tr["trace"][sw-1]
    first=events["first_contact"]
    pc=np.array(first["contacts"][0]["pos_m"])
    prior=tr["trace"][first["action"]-1]
    drift=lambda state: (1000*(np.array(state["object"][:2])-origin)).tolist()
    rec=dict(start=seed,swap=swap,method=method,components=sources(seed,swap),outcome=ev["outcome"],
             descent=events["descend"]["action"],switch=sw,first_contact=first,
             contact_point_offset_from_initial_cube_xy_mm=(1000*(pc[:2]-origin)).tolist(),
             precontact_command_start_tool_offset_xy_mm=(1000*(np.array(prior["position"][:2])-origin)).tolist(),
             first_each_geom=names,first_bilateral=events.get("bilateral"),one_mm=events.get("one_mm"),eight_mm=events.get("eight_mm"),
             peak_preclose_mm=ev["preclose_peak_substep_mm"],close=close,entry_drift_xy_mm=drift(close_pre),
             preclose_loaded_ms=2*len(preclose_loaded),preclose_normal_impulse_Ns=preclose_normal_impulse,
             preclose_contact_span_ms=2*(preclose_loaded[-1]-preclose_loaded[0]+1) if preclose_loaded else 0,
             switch_entry_offset_xyz_mm=(1000*(np.array(before_switch["position"])-[*origin,.24])).tolist(),
             entry_tool_minus_cube_xy_mm=(1000*(np.array(close_pre["position"][:2])-close_pre["object"][:2])).tolist(),
             entry_axis_error=close_pre["rotation_error"],ready=events.get("close_ready"),aborted=events.get("aborted"),
             route=events.get("route_active"),planned=events.get("planning_attempted"),
             last_close_good=next(l["close_good"] for l in reversed(logs) if l["phase"]=="close"),
             grasped=tr["grasped"],lifted=tr["lifted"],rebuild=read(root/"replication.json")["first_history_rebuild"][method])
    # Keep a compact command-clock trace, including the full pre-state for start comparisons.
    compact=[{k:l[k] for k in ("final_action","executed_command","q_before")} for l in logs]
    return rec,(ev,compact,tr,ticks),peaks


def compare(a,b,starts):
    out=metrics.contrast(a,b,starts)
    first=out["first"]
    for row in out["trajectory"]:
        i,j=row["a"],row["b"]
        ex=distance(a[1][i]["executed_command"],b[1][j]["executed_command"])
        cd=distance(a[2]["trace"][i]["object"][:2],b[2]["trace"][j]["object"][:2])*1000
        if ex>1e-10:
            first.setdefault("distinct_executed",dict(a=i,b=j,difference_rad=ex))
        if cd>1:
            first.setdefault("cube_1mm",dict(a=i,b=j,difference_mm=cd))
    return dict(starts=starts,first=first)


def main():
    origin=np.array(read(panel.BASE/"cases.json")[CASE]["xy"])
    rows=[]; tracks={}; curves={}
    for seed,swap in CELLS:
        for method in METHODS:
            key=(seed,swap,method)
            rec,tracks[key],peaks=load(*key,origin)
            rows.append(rec)
            curves[key]=[r["drift_mm"] for r in peaks[:rec["close"]]]
    contrasts=[]
    def pair(left,right,align="command"):
        a,b=tracks[left],tracks[right]
        starts=(0,0) if align=="command" else (a[0]["switch"],b[0]["switch"])
        contrasts.append(dict(left=left,right=right,alignment=align,**compare(a,b,starts)))
    for seed,swap in CELLS:
        pair((seed,swap,"E120"),(seed,swap,"switch"))
        assert contrasts[-1]["first"]["distinct_executed"]["a"]==tracks[seed,swap,"E120"][0]["switch"]
    for method in METHODS:
        for seed in SEEDS:
            for s,t in combinations(panel.SWAPS,2):
                pair((seed,s,method),(seed,t,method))
        for s,t in (("native","both"),("motion","bias"),("bias","motion"),("both","native")):
            for align in ("command","switch"):
                pair((208,s,method),(1902,t,method),align)
    base=[tracks[s,"native","E120"] for s in SEEDS]
    lo=[]
    for s in SEEDS:
        lo.append(read(archives(folder(s,"native"),CASE,"E120")[2])[0])
    state=dict(tool_gap_mm=1000*distance(*[b[2]["calibration"][-1]["position"] for b in base]),
               joint_gap_rad=distance(*[l["q_before"] for l in lo]),
               joint_velocity_gap_rad_s=distance(*[l["full_qvel_before"][:6] for l in lo]))
    save(ROOT/"results.json",rows);save(ROOT/"contrasts.json",contrasts);save(ROOT/"start_states.json",state)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(12,5.9),sharex=True,sharey=True,layout="constrained")
    for row,seed in enumerate(SEEDS):
        for col,swap in enumerate(panel.SWAPS):
            ax=axes[row,col]
            for method,color in zip(METHODS,("#2265a5","#b84d27")):
                key=seed,swap,method; curve=curves[key];sw=tracks[key][0]["switch"]
                ax.plot((np.arange(len(curve))+1-sw)*.04,curve,color=color,lw=1.7,label=method)
            ax.axhline(8,color=".5",ls=":",lw=1);ax.axvline(0,color=".7",lw=1)
            ax.set_title(f"Start {seed} · {swap}");ax.grid(alpha=.12)
    axes[0,0].legend();fig.supxlabel("Seconds from the analytical switch (each line ends at close entry)")
    fig.supylabel("Cube displacement in XY (mm)")
    fig.savefig(ROOT/"contact_drift.png",dpi=165);plt.close(fig)


if __name__=="__main__":
    main()
