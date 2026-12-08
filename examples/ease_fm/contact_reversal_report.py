"""E188 report, contact timeline, video index and provenance."""
from pathlib import Path
import shutil

import numpy as np

from .contact_reversal import ROOT,SOURCE,CASES,archives,scene_dir,read,save,digest


def timeline():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,5.8),layout="constrained",sharex="col")
    for j,case in enumerate(CASES):
        root=scene_dir(case,case); origin=read(SOURCE/"cases.json")[case]["xy"]
        for m,label,color in [("E120","Online E120","#346797"),("switch","Switch to analytical","#ba5f31")]:
            folder,stem,_=archives(root,case,m)
            trace=read(folder/"trials"/f"{stem}.json")["trace"];event=read(root/f"{m}_events.json")
            sw=event["switch"];end=event["events"]["close"]["action"]
            t=(np.arange(end)-sw+1)*.04
            lateral=1000*np.linalg.norm(np.array([r["position"][:2] for r in trace[:end]])-origin,axis=1)
            drift=1000*np.linalg.norm(np.array([r["object"][:2] for r in trace[:end]])-origin,axis=1)
            axes[0,j].plot(t,lateral,color=color,label=label)
            axes[1,j].plot(t,drift,color=color)
            e=event["events"]; contact=e["first_contact"]
            if contact["phase"]=="descend":
                axes[1,j].axvline(contact["ms_from_switch"]/1000,color=color,ls=":",alpha=.8)
                axes[1,j].annotate("First pad contact",(contact["ms_from_switch"]/1000,.95),xycoords=("data","axes fraction"),xytext=(5,0),textcoords="offset points",va="top",fontsize=8)
            if "planning_attempted" in e:
                k=e["planning_attempted"]["action"];axes[0,j].scatter((k-sw)*.04,lateral[k-1],color=color,marker="o" if "route_active" in e else "x")
        axes[0,j].set_title(f"Original placement {case}")
        for ax in axes[:,j]:ax.axvline(0,ls="--",color="#485056",lw=.9);ax.grid(axis="y",alpha=.18)
        axes[1,j].set_xlabel("Seconds from analytical switch decision")
    axes[0,0].legend(frameon=False);axes[0,0].set_ylabel("Tool-to-pick XY error (mm)");axes[1,0].set_ylabel("Cube XY drift (mm)")
    fig.savefig(ROOT/"motion_and_contact.png",dpi=155);plt.close(fig)


def main():
    summary=read(ROOT/"results.json"); cs=read(ROOT/"contrasts.json");calinfo=read(ROOT/"calibration_comparison.json")
    tasks=read(SOURCE/"cases.json")
    views=[];rows=[];details=[]
    for xy,state,memory in [(47,47,47),(142,142,142),(47,142,142),(142,47,47),(142,47,142),(142,142,47)]:
        folder=scene_dir(xy,state) if state==memory else ROOT/f"xy_{xy}_state_{state}_memory_{memory}"
        verify=read(folder/"verified.json")
        if state!=memory:assert read(folder/"memory_audit.json")["donor_estimator_verified"]
        clip=read(ROOT/"videos"/f"{folder.name}.json"); movie=ROOT/"videos"/clip["file"]
        assert digest(movie)==clip["sha256"] and clip["verified_rendered_states"]
        views.append(clip)
        for method in ("E120","switch"):
            r=read(folder/f"{method}_events.json"); assert r["outcome"]==clip[method]
            e=r["events"];first=e["first_contact"];k=first["action"]
            track,stem,log=archives(folder,state,method);trial=read(track/"trials"/f"{stem}.json")
            trace=trial["trace"];close=e["close"]["action"]
            relative=1000*(np.array(first["contacts"][0]["pos_m"])-trace[k-1]["object"])
            close_error=1000*np.linalg.norm(np.array(trace[close-1]["position"][:2])-tasks[xy]["xy"])
            details.append(dict(xy=xy,physical_state=state,estimator_memory=memory,method=method,events=r,
                                first_contact_offset_world_axes_mm=relative.tolist(),close_entry_lateral_error_mm=close_error,
                                close_entry_drift_mm=1000*np.linalg.norm(np.array(trace[close-1]["object"][:2])-tasks[xy]["xy"])))
        rows.append(dict(xy=xy,state=state,memory=memory,baseline=clip["E120"],switched=clip["switch"],verified=verify))
    assert sum(v["verified"]["original"] for v in rows)==2
    assert all(v["baseline"]["success"]!=v["switched"]["success"] for v in rows)
    for p,h in read(ROOT/"design.json")["frozen"].items():assert digest(Path(p))==h
    timeline()
    lines=["# E188 | Why the analytical switch rescues placement 47 and pushes the cube on 142","",
           "**The original cases differed in calibration as well as cube position.** On the same six-joint arm, switching won at both locations with calibration 47 and lost at both with calibration 142. At a fixed cube location, exchanging just the estimator memory reversed the winner even when the arm's post-calibration physical state stayed identical. In the original successful branches the frozen recovery found a route before robot–cube contact. On the failed analytical branch the left pad pushed the cube before planning began.","",
           "## Four original trajectories","",
           "The E187 baseline was online E120. The alternative switched permanently to the online analytical estimator after three completed descent commands. All four original trajectories matched the archived trial, calibration, controller log and every saved joint position and velocity exactly. Contact instrumentation read the native MuJoCo solve for every 2 ms substep, 20 per command. Action numbers are zero-based after calibration; substeps run from 1 to 20. Contact means a robot geom loading the cube above 0.00000001 N normal force, excluding table support. Cube movement means horizontal drift above 0.000001 mm. Pre-close peak drift below uses the E187 40 ms endpoint convention.","",
           "| Original placement and controller | First loaded pad contact | First contact time after switch point | Planner | Peak pre-close drift | Outcome |","|---|---|---:|---|---:|---|"]
    for v in summary:
        if v["case"]!=v["cal"]:continue
        e=v["events"];c=e["first_contact"];name=c["pads"][0].replace("gripper_","").replace("_"," ")
        planner=("No request" if "planning_attempted" not in e else f"Action {e['planning_attempted']['action']}, "+("route found" if "route_active" in e else "cube already touching pad"))
        lines.append(f"| {v['case']}, {v['method']} | {name}, {c['phase']}, action {c['action']}, substep {c['substep']} | {c['ms_from_switch']/1000:.3f} s | {planner} | {v['outcome']['peak_mm']:.2f} mm | {'Success' if v['outcome']['success'] else 'Failure'} |")
    lines+=["","**Placement 47.** The two runs shared every state through the start of action 17. The protected commands first differed by 0.05594 rad in Euclidean norm, opening a 0.99 mm tool-position gap after one command and exceeding 5 mm by action 27. On the switched descent, a late stall triggered the object-clear route at action 73. At close entry the tool was 1.85 mm off target laterally. The right pad first loaded the cube during closing and both pads were loaded 6 ms later. E120 approached the cube with the open left pad instead. It first contacted the cube and moved it at action 88, substep 5. E120 reached close 20.44 mm off target, the readiness check never accepted a grasp, and lift was aborted.","",
            "**Placement 142.** Action 18 first separated the commands by 0.01573 rad, producing a 1.32 mm tool gap after one command and more than 5 mm by action 21. The switched trajectory's open left pad caught the upper edge at action 66, substep 6. The contact point was approximately (−10.37, −15.00, +15.00) mm from the center of the 30 mm cube. The cube moved in that same substep and crossed 1 mm by action 67, substep 20. At action 74, 308 ms after first contact, the frozen late-stall planner returned `initial_robot_object_contact`. The readiness check never accepted closing. E120 reached the planner at action 82 with the cube clear, followed the route, and reached close with 0.23 mm of lateral error. Bilateral contact followed its first closing contact by 2 ms.","",
            "![Lateral approach and pre-close cube motion on the two original placements](motion_and_contact.png)","",
            "The curves stop at close entry for each branch. A dot on the upper panel marks a successful route request. A cross marks a rejected request. The vertical dotted line below marks first loaded pad contact on the failing descent.","",
            "## Where the two placements already differed","",
            f"The home configuration and physical arm parameters matched. Cube starts differed by {1000*np.linalg.norm(np.subtract(tasks[47]['xy'],tasks[142]['xy'])):.3f} mm. Case-indexed calibration selected different 32-command sequences. The first probe commands differed by {calinfo['first_probe_command_gap_rad']:.5f} rad and their first resulting tool positions differed by {calinfo['first_probe_post_tool_gap_mm']:.3f} mm. By the end of calibration the tools were {calinfo['end_probe_tool_gap_mm']:.3f} mm apart. The first post-calibration approach commands already differed. Placement 47 entered descent at action 14; placement 142 at action 15. Aligning by the decision, the two switched runs first differed in contact at action 65 on 47 versus 66 on 142, substep 6: only 142 had left-pad contact. Full same-clock and decision-aligned comparisons are in [the motion contrasts](contrasts.json).","",
            "## Crossed placement and calibration","",
            "Changing the physical cube location also changed its intended pick/placement coordinates, preserving the same 60 mm transport offset. For each common calibration ID, both XY conditions produced exactly the same calibration record, initial estimator and post-calibration joint position. The last two rows below are a separate, post hoc diagnostic at XY 142. In those rows the receiving arm performs its ordinary 32 probes; immediately afterward its measured Gram/cross matrices, joint bias and 32-transition history are replaced by the donor's verified calibration memory. A separate scratch simulation reconstructed the donor history. These mixed states are diagnostic interventions. All main-task controller weights, route/recovery logic, protections and interaction budgets stayed fixed.","",
            "| Placement | Calibration-end physical state | Estimator memory | Online E120 outcome / drift | Analytical switch outcome / drift |","|---:|---:|---:|---|---|"]
    for v in rows:
        def result(k):
            o=v[k];return f"{'Success' if o['success'] else 'Failure'} / {o['peak_mm']:.2f} mm"
        lines.append(f"| {v['xy']} | {v['state']} | {v['memory']} | {result('baseline')} | {result('switched')} |")
    lines+=["","The winner followed estimator memory in all four physical-state/memory combinations at XY 142. Physical state and location also affected push magnitude. The intervention changed the initial history, estimated motion and bias together. Which component drives the effect remains open. Both alternatives still use online E120 through approach and the first three descent commands, so these replays attribute the effect to the closed-loop trajectory rather than to one isolated joint command. These are two selected fitting cases from one simulated arm.","",
            "An initial implementation of the memory transplant targeted an inactive evaluator. Its initial-estimator check failed. Those runs are marked `excluded_noop_*` and excluded from all results and videos. The corrected runs passed exact donor-estimator, calibration-record and recipient physical-state checks.","",
            "[Synchronized success and failure videos](videos/index.html) · [Substep event summaries](all_events.json) · [Calibration comparisons](calibration_comparison.json) · [Paired and crossed outcomes](summary.json)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    save(ROOT/"all_events.json",details);save(ROOT/"summary.json",rows);save(ROOT/"videos/manifest.json",views)
    html=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E188 contact replays</title>',
          '<style>body{font:16px/1.45 system-ui;max-width:1080px;margin:2rem auto;background:#142027;color:#e8efef;padding:0 1rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(430px,100%),1fr));gap:1rem}video{width:100%}a{color:#abdcd9}figure{margin:0}</style><h1>First contact on placements 47 and 142</h1><p>Online E120 is on the left. The right branch switches after three descent commands. Substep contacts are labeled on the 40 ms frame that contains them. Finished branches hold their last frame.</p><a href="../report.md">Technical report</a>']
    for title,subset in zip(["Original replays","Cube placement crossed with calibration","Fixed placement 142 with swapped estimator memory"],[views[:2],views[2:4],views[4:]]):
        html.append(f"<h2>{title}</h2><section>")
        for v in subset:
            file=v["file"];poster=Path(file).with_suffix(".jpg").name
            assert (ROOT/"videos"/poster).exists()
            html.append(f'<figure><figcaption>XY {v["placement"]} · physical calibration {v["physical_cal"]} · estimator memory {v["memory"]}</figcaption><video controls preload="none" poster="{poster}" src="{file}"></video></figure>')
        html.append("</section>")
    (ROOT/"videos/index.html").write_text("\n".join(html),encoding="utf8")
    for name in ("contact_reversal","contact_reversal_memory","contact_reversal_metrics","contact_reversal_report","contact_reversal_videos"):
        shutil.copy2(Path(__file__).with_name(name+".py"),ROOT/"source"/(name+".py"))
    ledger=Path("outputs/ease_iteration_review_v1");title="## E188 contact divergence and crossed calibrations"
    section=title+"\n\nAll four original E187 trajectories for 47 and 142 replayed exactly. The frozen analytical switch succeeded at both cube locations with calibration 47 and failed at both with calibration 142. On placement 142 the switched left pad contacted the cube at action 66, substep 6. Recovery planning was rejected 308 ms later because that contact was already active. Swapping only initial estimator memory at a fixed cube location and physical state reversed which controller succeeded. Six synchronized success/failure videos and the native contact records are in `outputs/ease_contact_reversal_v1`.\n"
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md"):
        if title not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write("\n"+section)
    p=ledger/"WORKING_STATE.md";old=p.read_text(encoding="utf8")
    if title not in old:p.write_text("# Latest checkpoint: E188 complete\n\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(ledger/"studies.json")
    if not any(s["experiment"]=="E188" for s in studies):
        studies.append(dict(experiment="E188",folder=str(ROOT),report_exists=True,videos=len(views)));save(ledger/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,verified_original_trajectories=4,total_reported_trajectories=12,paired_videos=6))
    files=[p for p in ROOT.rglob("*") if p.is_file() and p.name!="hashes.json" and not any(part.startswith("excluded_noop") for part in p.parts)]
    save(ROOT/"hashes.json",{str(p.relative_to(ROOT)):digest(p) for p in files})


if __name__=="__main__":main()
