"""E213 branch identity, first gripper-motion differences and full-episode comparisons."""
from itertools import combinations
from pathlib import Path
import shutil

import numpy as np

from . import descent_drift_gate as study
from .grasp_comparison_videos import gallery,render
from .joint5_fresh_report import write_csv

ROOT,OLD=study.ROOT,study.panel.ROOT
read,save,digest=study.base.read,study.base.save,study.base.digest
LABELS={"native":"Native E120","excitation":"Always scale from command 9","half":"Fixed half scale","gate":"History gate"}


def folder(group,mode,i):
    root=OLD if group=="E212" and mode!="gate" else ROOT/("focus" if group=="E212" else "fresh")
    return root/mode/f"case_{i:02d}"


def track(group,mode,i):
    p=folder(group,mode,i)
    name=study.rule.prev.stem(i)
    trial=read(p/"trials"/(name+".json"))
    a=read(p/"actions"/(name+".json"))
    with np.load(p/"states"/(name+".npz")) as f:
        states=f["states"]
    tr=trial["trace"]
    assert len(a)==len(states)==len(tr) and trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
    desc=[j for j,v in enumerate(tr) if v["phase"]=="descend"]
    return dict(trial=trial,actions=a,states=states,desc=desc)


def prefix(native,alt,n):
    assert native["trial"]["calibration"]==alt["trial"]["calibration"]
    assert native["trial"]["initial_estimator"]==alt["trial"]["initial_estimator"]
    np.testing.assert_array_equal(native["states"][:n],alt["states"][:n])
    assert native["trial"]["trace"][:n]==alt["trial"]["trace"][:n] and native["actions"][:n]==alt["actions"][:n]


def motion(i,mode,native,other):
    rows=[]
    for k,(j,jj) in enumerate(zip(native["desc"],other["desc"]),1):
        data={}
        for tag,var,index in (("native",native,j),("scaled",other,jj)):
            a=var["actions"][index]
            r=var["trial"]["trace"][index]
            pos=np.asarray(r["position"])
            data[tag]=dict(pos=1000*pos,dp=1000*(pos-a["position_before"]),
                           cmd=1000*np.array(a["executed_command"]),
                           dq=1000*(var["states"][index,:6]-a["q_before"]),
                           xy=1000*np.linalg.norm(pos[:2]-np.array(r["object"][:2])),pads=r["pads"])
        n,s=data["native"],data["scaled"]
        row=dict(case=i,mode=mode,command=k,native_global=j+1,scaled_global=jj+1,native_gap_mm=n["xy"],
                 scaled_gap_mm=s["xy"],pose_sep_mm=np.linalg.norm(s["pos"]-n["pos"]),
                 displacement_diff_mm=np.linalg.norm(s["dp"]-n["dp"]),cmd_diff_mrad=np.linalg.norm(s["cmd"]-n["cmd"]),
                 measured_joint_diff_mrad=np.linalg.norm(s["dq"]-n["dq"]),native_pads=n["pads"],scaled_pads=s["pads"])
        for field,axes in (("dp","xyz"),("pos","xyz"),("cmd","123456"),("dq","123456")):
            for idx,axis in enumerate(axes):
                row["delta_"+field+"_"+axis]=s[field][idx]-n[field][idx]
                row["native_"+field+"_"+axis]=n[field][idx]
                row["scaled_"+field+"_"+axis]=s[field][idx]
        rows.append(row)
    def first(key,th):
        return next((r["command"] for r in rows if r[key]>=th),None)
    return rows,dict(case=i,mode=mode,first_command=first("cmd_diff_mrad",1e-6),
                     first_motion=first("displacement_diff_mm",1e-6),first_1mm=first("pose_sep_mm",1.),
                     first_5mm=first("pose_sep_mm",5.),onset=next(r for r in rows if r["displacement_diff_mm"]>=1e-6))


def decision(native):
    d=native["desc"]
    if len(d)<9:
        return dict(scale=False,lateral_mm=None,down_mm=None)
    a=native["actions"]
    return study.measurements(np.array(a[d[0]]["position_before"]),a[d[8]]["position_before"])


def evaluate(group,tasks):
    cases,episodes=[],[]
    for task in tasks:
        i=task["case"]
        native=track(group,"native",i)
        scaled=track(group,"excitation",i)
        d=native["desc"]
        prefix(native,scaled,d[8] if len(d)>=9 else len(native["states"]))
        dec=decision(native)
        chosen=scaled if dec["scale"] else native
        live=group=="fresh" or i in (4,6)
        if live:
            run=track(group,"gate",i)
            assert len(run["states"])==len(chosen["states"])
            prefix(chosen,run,len(run["states"]))
            path=folder(group,"gate",i)/"gate.json"
            if len(d)>=9:
                assert read(path)==dec
            for key in ("grasped","lifted","success","collision","final_estimator"):
                assert run["trial"][key]==chosen["trial"][key]
        else:
            run=chosen
        row=dict(group=group,case=i,arm=task["arm"]["seed"],**dec,live=live)
        for mode,tr in (("native",native),("excitation",scaled),("gate",run)):
            t=tr["trial"]
            row[mode]=t["success"]
            c=next(k for k,v in enumerate(t["trace"]) if v["phase"]=="close")
            before=t["trace"][c-1]
            episodes.append(dict(group=group,case=i,mode=mode,live=(mode!="gate" or live),
                                 **{k:t[k] for k in ("success","grasped","lifted","collision")},
                                 descent_steps=len(tr["desc"]),preclose_z_mm=1000*before["position"][2],
                                 max_close_pads=max(v["pads"] for v in t["trace"] if v["phase"]=="close"),
                                 preclose_xy_mm=1000*np.linalg.norm(np.subtract(before["position"][:2],before["object"][:2]))))
        cases.append(row)
    return cases,episodes


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(9,6),layout="constrained",sharex=True)
    for col,i in enumerate((4,6)):
        part=[r for r in rows if r["case"]==i and r["mode"]=="excitation" and r["command"]<=40]
        x=[r["command"] for r in part]
        for tag,c,label in (("native","#344956","Native E120"),("scaled","#007d76","Own-history scaling")):
            axs[0,col].plot(x,[r[tag+"_pos_z"] for r in part],label=label,color=c)
            axs[1,col].plot(x,[r[tag+"_gap_mm"] for r in part],label=label,color=c)
        for ax in axs[:,col]:
            ax.axvline(9,color=".45",ls=":",lw=1)
            ax.spines[["top","right"]].set_visible(False)
        axs[0,col].set_title(f"Placement {i}")
        axs[1,col].set_xlabel("Descent command")
    axs[0,0].set_ylabel("Gripper height (mm)")
    axs[1,0].set_ylabel("Horizontal cube gap (mm)")
    axs[0,0].legend(frameon=False)
    fig.savefig(ROOT/"first_motion.png",dpi=160)
    plt.close(fig)


def report(cases,episodes,contrasts,events,clips):
    dev=[r for r in cases if r["group"]=="E212"]
    fresh=[r for r in cases if r["group"]=="fresh"]
    def placed(panel,mode):
        return sum(r[mode] for r in panel)
    text=["# E213 · Gripper motion before scaling on placements 4 and 6","",
          "A live history gate preserved the successful native grasp on E212 placement 4 and the scaling rescue on placement 6. Both full gate episodes placed the cube without a collision. The gate was designed after inspecting this pair.","",
          "## First divergence","","Native, own-history scaling and fixed half scaling had identical state and action prefixes through descent command 8. We aligned shared descent commands by phase index and measured actual world-frame grasp-center displacement over each 40 ms interval. The first changed action and the first changed gripper motion were command 9 for both scaling variants and placements.","",
          "| Placement | Scaling rule | Step difference at command 9 (mm) | Scaled minus native world X, Y, Z displacement (mm) | First 1 mm pose separation | First 5 mm |",
          "|---|---|---:|---|---:|---:|"]
    for e in events:
        o=e["onset"]
        xyz=", ".join(f"{o['delta_dp_'+k]:+.3f}" for k in "xyz")
        text.append(f"| {e['case']} | {LABELS[e['mode']]} | {o['displacement_diff_mm']:.3f} | {xyz} | {e['first_1mm']} | {e['first_5mm']} |")
    text+=["","Positive Z means less downward travel. On placement 4 the first own-history correction reduced descent by 0.112 mm. The largest issued-joint changes were J5 (−2.84 mrad) and J4 (+1.29 mrad). On placement 6 the first correction was almost entirely horizontal and changed J5 by +4.15 mrad. It initially increased the horizontal cube gap by roughly 0.06 mm. The useful effect emerged later in the closed-loop trajectory.","",
          "Before closing on placement 4, scaling left the gripper at 260.18 mm height versus 254.71 mm for native E120, with similar horizontal gaps (8.63 and 8.98 mm). Neither pad touched during scaled closing. Native reached both pads. On placement 6, scaling reduced the pre-close horizontal cube gap from 23.18 to 3.66 mm, and the maximum pad count during closing rose from one to two.","",
          "![Descent trajectories on the two diagnostic placements](first_motion.png)","",
          "## Decision available before command 9","",
          "Measure the net world-frame displacement of the gripper over descent commands 1–8. Enable the frozen E211 scaling rule for the rest of descent when three times the horizontal travel exceeds the downward travel (with a 1 mm floor on the downward denominator). Otherwise use native E120. No cube pose, placement identifier, donor trace, or observation after command 8 enters this choice. The rule uses a single decision for the episode.","",
          "| Placement | Horizontal travel | Downward travel | Ratio | Decision | Full task |","|---|---:|---:|---:|---|---|"]
    for r in dev:
        if r["case"] in (4,6):
            text.append(f"| {r['case']} | {r['lateral_mm']:.2f} mm | {r['down_mm']:.2f} mm | {r['lateral_mm']/r['down_mm']:.3f} | {'Scale' if r['scale'] else 'Keep native'} | {'Placed' if r['gate'] else 'Failed'} |")
    text+=["","The earlier 4.51 mm and 18.13 mm horizontal cube gaps at command 8 describe target alignment. The gate uses horizontal travel since descent entry, which can be measured without the cube's position.","",
          "## Task-level comparison","","| Cohort | Native E120 | Unconditional scaling | History gate | Gate selected scaling |","|---|---:|---:|---:|---:|"]
    for name,group in (("E212 development placements",dev),("E213 fresh same-arm placements",fresh)):
        text.append("| "+name+" | "+" | ".join(f"{placed(group,m)}/{len(group)}" for m in study.MODES)+f" | {sum(r['scale'] for r in group)}/{len(group)} |")
    text+=["","On the 16 E212 development placements, the retrospective gate selects between two exact archived continuations. We additionally executed it live on placements 4 and 6. On the 12 fresh placements, all three conditions ran to completion with identical calibration seeds within each placement. We locked the fresh coordinates, seeds, gate and scoring before running any fresh episode and retained every start.","",
           "| Fresh comparison | Rescued case IDs | Lost case IDs |","|---|---|---|"]
    def ids(group):
        return ", ".join(map(str,group)) or "None"
    for c in contrasts:
        if c["group"]=="fresh":
            text.append(f"| {LABELS[c['first']]} → {LABELS[c['second']]} | {ids(c['gains'])} | {ids(c['losses'])} |")
    discordant=sum(r["native"]!=r["excitation"] for r in fresh)
    attainable=sum(r["native"] or r["excitation"] for r in fresh)
    text+=["",f"Native and unconditional scaling differed in placement outcome on {discordant} of the 12 fresh cases. Even choosing the better branch after seeing its outcome could place only {attainable}/12. This puts a ceiling on what this particular gate could achieve on this panel."]
    for mode in study.MODES:
        grp=[r for r in episodes if r["group"]=="fresh" and r["mode"]==mode]
        text.append(f"\nFresh {LABELS[mode]} episodes recorded {sum(r['grasped'] for r in grp)} grasps, {sum(r['lifted'] for r in grp)} lifts and {sum(r['collision'] for r in grp)} forbidden collisions.")
    text+=["","We verified calibration and pre-intervention states for each pair and checked every state, action, task trace and terminal estimator of all 14 live gated episodes against the branch selected by the history rule. E120, recovery, clearance protections, probes, task budgets and scoring stayed frozen; online estimates continued to update on each recipient's own history.","",
           "[Paired videos](videos/index.html) · [Command-by-command motion](motion.csv) · [First events](first_events.json) · [Decisions by placement](decisions.csv) · [Episode outcomes](episodes.csv) · [Paired contrasts](contrasts.json) · [Locked protocol](protocol.json) · [Fresh placements](fresh_cases.json)",
           "",f"The {len(clips)} videos include both original divergence replays, both live focal decisions, and the first fresh episode in each observed combination of native outcome, scaled outcome and gate choice. Complete simulator states are saved for every new episode."]
    (ROOT/"report.md").write_text("\n".join(text)+"\n",encoding="utf8")


def main():
    study.confirm()
    motions,events=[],[]
    for i in (4,6):
        native=track("E212","native",i)
        for mode in ("excitation","half"):
            other=track("E212",mode,i)
            prefix(native,other,native["desc"][8])
            rows,event=motion(i,mode,native,other)
            motions.extend(rows)
            events.append(event)
    write_csv(ROOT/"motion.csv",motions)
    save(ROOT/"first_events.json",events)
    figure(motions)
    cases,episodes=[],[]
    contrasts=[]
    for group,p in (("E212",OLD/"cases.json"),("fresh",ROOT/"fresh_cases.json")):
        panel,metrics=evaluate(group,read(p))
        cases.extend(panel)
        episodes.extend(metrics)
        for a,b in combinations(study.MODES,2):
            contrasts.append(dict(group=group,first=a,second=b,first_placed=sum(v[a] for v in panel),
                       second_placed=sum(v[b] for v in panel),gains=[v["case"] for v in panel if v[b] and not v[a]],
                       losses=[v["case"] for v in panel if v[a] and not v[b]]))
    write_csv(ROOT/"decisions.csv",cases)
    write_csv(ROOT/"episodes.csv",episodes)
    save(ROOT/"contrasts.json",contrasts)
    vids=ROOT/"videos"
    vids.mkdir(exist_ok=True)
    clips=[]
    def clip(group,i,a,b,title,marks):
        name=study.rule.prev.stem(i)
        specs=[(LABELS[m],folder(group,m,i),name) for m in (a,b)]
        path=vids/f"{group}_{i:02d}_{a}_{b}.mp4"
        c=render(path,title,specs,marks,True)
        clips.append(dict(c,caption=title))
    for i in (4,6):
        ev=next(e for e in events if e["case"]==i and e["mode"]=="excitation")
        marks=[("descend",8,"first change in measured motion")]
        if ev["first_1mm"] and ev["first_1mm"]!=9:
            marks.append(("descend",ev["first_1mm"]-1,"gripper positions 1 mm apart"))
        clip("E212",i,"native","excitation",f"Placement {i}  /  first motion divergence",marks)
        clip("E212",i,"excitation" if i==4 else "native","gate",f"Placement {i}  /  live history decision",
             [("descend",8,"gate chooses native" if i==4 else "gate chooses scaling")])
    fresh=[r for r in cases if r["group"]=="fresh"]
    # Cover every observed fresh outcome pattern and both gate decisions.
    seen=set()
    for r in fresh:
        pattern=(r["native"],r["excitation"],r["scale"])
        if pattern in seen:continue
        seen.add(pattern)
        other="native" if r["scale"] else "excitation"
        clip("fresh",r["case"],other,"gate",f"Fresh placement {r['case']}  /  {'scale' if r['scale'] else 'keep native'}",
             [("descend",8,"history decision")])
    gallery(vids,"E213 · First divergence and history-gated descent","Left and right use identical placements and calibration. Phases are aligned and shorter phases hold their final state. Fresh placement IDs are local to E213.",clips)
    report(cases,episodes,contrasts,events,clips)
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for f in (study.__file__,__file__):
        shutil.copyfile(f,src/Path(f).name)
    old_hashes=read(OLD/"result_hashes.json")
    for groupdir in ("native","excitation","half"):
        for f in (OLD/groupdir).rglob("*"):
            if f.is_file():
                assert digest(f)==old_hashes[f.relative_to(OLD).as_posix()]
    print("Verified",len(episodes),"outcome records and",len(clips),"paired videos",flush=True)
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(ROOT.rglob("*"))
                                  if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    main()
