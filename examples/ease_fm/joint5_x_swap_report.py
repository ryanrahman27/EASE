"""Verify E210's closed-loop branches and render same-placement comparisons."""
import csv
from pathlib import Path
import shutil

import numpy as np

from .grasp_comparison_videos import gallery,render
from .joint5_x_swap import ROOT,SOURCE,ENDPOINTS,FIRST,prev


def write_rows(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline(side):
    return SOURCE/"baseline"/side


def inspect(folder,side,condition,donor,expected):
    name=prev.stem(prev.PAIR[side]["case"])
    trial=prev.read(folder/"trials"/(name+".json"))
    tr=trial["trace"]
    desc=[i for i,r in enumerate(tr) if r["phase"]=="descend"]
    k0=desc[FIRST-1]
    close=next(i for i,r in enumerate(tr) if r["phase"]=="close")
    obj0=np.asarray(tr[0]["object"])
    def distances(i):
        pos=np.asarray(tr[i]["position"])
        cube=np.asarray(tr[i]["object"])
        return dict(height_mm=1000*pos[2],xy_to_start_mm=1000*np.linalg.norm(pos[:2]-obj0[:2]),
                    xy_to_cube_mm=1000*np.linalg.norm(pos[:2]-cube[:2]),cube_drift_mm=1000*np.linalg.norm(cube[:2]-obj0[:2]))
    summary=dict(condition=condition,side=side,**{k:trial[k] for k in ("grasped","lifted","success","collision")},
                 descent_steps=len(desc),close_max_pads=max(r["pads"] for r in tr if r["phase"]=="close"),
                 **{"preclose_"+k:v for k,v in distances(close-1).items()})
    actions=prev.read(folder/"actions"/(name+".json"))
    if condition=="native":
        audit=prev.read(folder/"descent.json")
        prefix=True
    else:
        audit=prev.read(folder/"swap_trace.json")
        ref=baseline(side)
        with np.load(ref/"states"/(name+".npz")) as old,np.load(folder/"states"/(name+".npz")) as new:
            np.testing.assert_array_equal(old["states"][:k0],new["states"][:k0])
            if condition=="hold_last":
                cutoff=desc[len(donor)]
                with np.load(ROOT/"matched"/side/"states"/(name+".npz")) as primary:
                    np.testing.assert_array_equal(primary["states"][:cutoff],new["states"][:cutoff])
        rt=prev.read(ref/"trials"/(name+".json"))
        ra=prev.read(ref/"actions"/(name+".json"))
        assert actions[:k0]==ra[:k0] and tr[:k0]==rt["trace"][:k0]
        assert trial["calibration"]==rt["calibration"] and trial["initial_estimator"]==rt["initial_estimator"]
        assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
        np.testing.assert_allclose(audit[FIRST-1]["delta_j4_mrad"],expected,atol=1e-7)
        np.testing.assert_array_equal(actions[k0]["nominal_action"],ra[k0]["nominal_action"])
        prefix=True
    assert len(audit)==len(desc)
    rows=[]
    for n,(i,r) in enumerate(zip(desc,audit),1):
        assert r["global_command"]==i+1
        a=actions[i]
        assert a["phase"]=="descend"
        actual=1000*a["executed_command"][3]
        if condition=="native":
            native=actual
            applied=False
            entry=r["estimator_jacobian"][0][4]
            used=entry
            d=None
            route=r["route_active"]
            delta=0.
            fallback=r["solve"]["fallback"]
        else:
            applied=r["applied"]
            assert applied==(r["eligible"] and n>=FIRST and (n<=len(donor) or condition=="hold_last"))
            d=r["donor_command"]
            entry,used=r["native_x_j5"],r["used_x_j5"]
            if applied:
                assert d==min(n,len(donor)) and used==donor[d-1]["estimator_jacobian"][0][4]
            else:
                assert used==entry
            native=1000*r["native_projected"][3] if r["eligible"] else actual
            route=r["route"]
            delta=r["max_delta_mrad"]
            fallback=r.get("used_fallback",False)
        rows.append(dict(condition=condition,side=side,command=n,global_command=i+1,applied=applied,
                         donor_command=d,native_x_j5=entry,used_x_j5=used,route=route,fallback=fallback,
                         native_j4_mrad=native,issued_j4_mrad=actual,max_change_mrad=delta,**distances(i)))
    summary.update(verified_prefix=prefix,first_route=next((r["command"] for r in rows if r["route"]),None),
                   swaps=sum(r["applied"] for r in rows),changed_commands=sum(r["max_change_mrad"]>1e-5 for r in rows),
                   solver_fallbacks=sum(r["fallback"] for r in rows),
                   j4_at_9_mrad=rows[8]["issued_j4_mrad"],height17_mm=rows[16]["height_mm"],
                   xy17_mm=rows[16]["xy_to_start_mm"],peak_preclose_cube_drift_mm=max(distances(i)["cube_drift_mm"] for i in range(close)))
    return summary,rows


def figure(steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(10,6),sharex="col",layout="constrained")
    for col,(side,title) in enumerate(zip(ENDPOINTS,("Originally missed placement","Originally successful placement"))):
        for condition,color,label in (("native","#374757","Frozen E120"),("matched","#008678","Matched swap"),
                                      ("hold_last","#ab5629","Hold last donor")):
            rs=[r for r in steps if r["side"]==side and r["condition"]==condition]
            if not rs:
                continue
            for i,key in enumerate(("height_mm","xy_to_cube_mm")):
                ax=axs[i,col]
                ax.plot([r["command"] for r in rs],[r[key] for r in rs],color=color,label=label,
                        linestyle="--" if condition=="hold_last" else "-",linewidth=1.5)
                route=next((r for r in rs if r["route"]),None)
                if route:
                    ax.scatter(route["command"],route[key],color=color,s=30,zorder=4)
        axs[0,col].set_title(title)
        axs[0,col].axhline(240,color="#777",ls=":",lw=1)
        axs[1,col].set_xlabel("Descent command")
        for ax in axs[:,col]:
            ax.axvline(9,color="#666",lw=.7)
            ax.spines[["top","right"]].set_visible(False)
        axs[0,col].legend(frameon=False,fontsize=8)
    axs[0,0].set_ylabel("Gripper height (mm)")
    axs[1,0].set_ylabel("Horizontal gripper-to-cube gap (mm)")
    fig.suptitle("Case 100 · Dots mark the start of the frozen recovery route")
    fig.savefig(ROOT/"descent_trajectories.png",dpi=160)
    plt.close(fig)


def main():
    with (SOURCE/"single_entry_swaps.csv").open() as f:
        first=next(r for r in csv.DictReader(f) if r["command"]=="9" and r["channel"]=="x" and r["joint"]=="j5")
    output=[]
    steps=[]
    clips=[]
    videos=ROOT/"videos"
    videos.mkdir(exist_ok=True)
    for side,other,field in zip(ENDPOINTS,reversed(ENDPOINTS),("miss","success")):
        donor=prev.read(baseline(other)/"descent.json")
        name=prev.stem(prev.PAIR[side]["case"])
        for cond in ("native","matched","hold_last"):
            folder=baseline(side) if cond=="native" else ROOT/cond/side
            if cond=="hold_last" and output[-1]["descent_steps"]<=len(donor):
                continue
            s,rs=inspect(folder,side,cond,donor,float(first[field+"_donor_minus_native_mrad"]))
            output.append(s)
            steps.extend(rs)
            if cond=="native":
                continue
            title=("Original miss" if side==ENDPOINTS[0] else "Original success")+"  /  "+cond.replace("_"," ")
            markers=[("descend",8,"J5-to-X swap begins")]
            if len(donor)<s["descent_steps"]:
                markers.append(("descend",len(donor),"hold last donor value" if cond=="hold_last" else "return to native estimate"))
            specs=[("Frozen E120",baseline(side),name),("E120 with estimate swap",folder,name)]
            clips.append(dict(render(videos/(side+"_"+cond+".mp4"),title,specs,markers,True),caption=title))
    write_rows(ROOT/"descent_steps.csv",steps)
    prev.save(ROOT/"outcomes.json",output)
    figure(steps)
    gallery(videos,"E210 · One motion estimate swapped","Each clip compares identical placement and calibration. Left is native E120. Right changes only the joint 5 to world X estimate in the clearance solver during descent. The overlay shows issued and measured joint motion and actual gripper travel.",clips)
    sources=ROOT/"source"
    sources.mkdir(exist_ok=True)
    for name in ("joint5_x_swap.py","joint5_x_swap_report.py"):
        shutil.copyfile(Path(__file__).with_name(name),sources/name)
    inputs=[SOURCE/"single_entry_swaps.csv",SOURCE/"hashes.json",prev.frozen.ROOT/"lock.json",prev.PAIR_FILE]
    for side in ENDPOINTS:
        inputs.extend(p for p in baseline(side).rglob("*") if p.is_file())
    sources_hash=prev.read(SOURCE/"hashes.json")
    for p in inputs:
        if p.is_relative_to(SOURCE) and p!=SOURCE/"hashes.json":
            assert prev.frozen.digest(p)==sources_hash[p.relative_to(SOURCE).as_posix()]
    prev.save(ROOT/"inputs.json",{p.as_posix():prev.frozen.digest(p) for p in inputs})


if __name__=="__main__":
    main()
