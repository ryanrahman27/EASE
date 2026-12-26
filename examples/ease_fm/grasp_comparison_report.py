"""Archive E202 matched diagnostics and E203 full-panel treatment results."""
from collections import Counter
import csv
from pathlib import Path
import shutil
import sys
import numpy as np
from .grasp_divergence_replay import ROOT,PANELS,read,save,digest,jobpath
from .lower_approach_panel import ROOT as LOWER
from .grasp_comparison_videos import treatment


def median(seq):return float(np.median(seq))


def register(root,study,title,brief,names):
    clips=read(root/"videos/manifest.json")
    for v in clips:assert digest(root/"videos"/v["file"])==v["sha256"]
    for f in ("report.md","summary.json","per_arm.csv"):assert (root/f).is_file()
    for f,h in read(root/"lock.json").items():assert digest(f)==h
    index=Path("outputs/ease_iteration_review_v1/studies.json");ledger=read(index)
    if study not in [r["experiment"] for r in ledger]:
        assert ledger[-1]["experiment"]=={"E202":"E201","E203":"E202","E204":"E203","E205":"E204","E206":"E205"}[study]
        ledger.append(dict(experiment=study,folder=root.as_posix(),report_exists=True,videos=len(clips)));save(index,ledger)
    source=Path(__file__).parent
    for f,pre in [(source/"TECHNICAL_REPORT.md","../../outputs/"),(index.parent/"WORKING_STATE.md","../")]:
        old=f.read_bytes();head=f"## {study} · {title}"
        if head.encode() in old:continue
        entry=(head+"\n\n"+brief+f" [Report]({pre}{root.name}/report.md) · [Videos]({pre}{root.name}/videos/index.html)\n").encode()
        if pre=="../":f.write_bytes(f"# Latest checkpoint: {study} complete\n\n".encode()+entry+b"\n---\n"+old)
        else:
            with f.open("ab") as out:out.write(b"\n"+entry)
    (root/"source").mkdir(exist_ok=True)
    for name in names:shutil.copyfile(source/name,root/"source"/name)
    save(root/"result_hashes.json",{p.relative_to(root).as_posix():digest(p) for p in [*root.glob("*.json"),*root.glob("*.md"),*root.glob("*.csv"),root/"videos/manifest.json",*(root/"source").glob("*.py")] if p.name!="result_hashes.json"})
    print(study,brief,flush=True)


def stats(rr):
    return dict(pairs=len(rr),controls=len({(r["panel"],r["control"]) for r in rr}),arms=len({r["arm"] for r in rr}),
        control_full_success=sum(r["control_completed"] for r in rr),
        phase=dict(Counter(r["first_phase"] for r in rr)),
        phase_half=dict(Counter((r["half_margin"] or {}).get("phase","none") for r in rr)),
        phase_double=dict(Counter((r["double_margin"] or {}).get("phase","none") for r in rr)),
        pad_phase=dict(Counter((r["first_pad_separation"] or {}).get("phase","none") for r in rr)),
        sustained=sum((r["first"] or {}).get("alignment","").startswith("three") for r in rr),
        approach_reached_failure=sum(r["approach_reached"][0] for r in rr),approach_reached_control=sum(r["approach_reached"][1] for r in rr),
        ever_closed=sum(r["native_failure"]["ever_commanded_close"] for r in rr),
        pad_count=dict(Counter(r["native_failure"]["peak_pads"] for r in rr)),
        failed_checks=dict(Counter(s for r in rr for s in r["native_failure"]["failed_checks"])),
        close_failure_xy_mm=median([r["native_failure"]["metrics"]["xy_mm"] for r in rr]),
        close_control_xy_mm=median([r["native_control"]["metrics"]["xy_mm"] for r in rr]),
        close_failure_height_mm=median([r["native_failure"]["metrics"]["height_mm"] for r in rr]),
        close_control_height_mm=median([r["native_control"]["metrics"]["height_mm"] for r in rr]),
        first_geometry_before_native_contact=sum(r["first"] is not None and all(
            x["first_pad"] is None or r["first"][k]*40<x["first_pad"]["ms"] for x,k in
            ((r["native_failure"],"fail_command"),(r["native_control"],"control_command"))) for r in rr),
        distance_mm=[min(r["distance_mm"] for r in rr),median([r["distance_mm"] for r in rr]),max(r["distance_mm"] for r in rr)],
        control_seed_rescued_grasp=sum(r["crossed"]["fs"]["grasped"] for r in rr),
        control_seed_rescued_task=sum(r["crossed"]["fs"]["success"] for r in rr),
        failure_seed_retained_control_grasp=sum(r["crossed"]["sf"]["grasped"] for r in rr),
        both_outcomes_stayed_with_xy=sum(not r["crossed"]["fs"]["grasped"] and r["crossed"]["sf"]["grasped"] for r in rr))


def paired_report():
    rr=read(ROOT/"paired_results.json");m=stats(rr)
    jobs=[read(jobpath(j["panel"],j["placement"],j["seed_case"])/"result.json") for j in read(ROOT/"jobs.json")]
    byarm={a:stats([r for r in rr if r["arm"]==a]) for a in sorted({r["arm"] for r in rr})}
    neg=read(ROOT/"success_pair_check.json")
    summary=dict(overall=m,by_arm=byarm,by_panel={p:stats([r for r in rr if r["panel"]==p]) for p in PANELS},
             native_replays=sum(j["exact_native_verified"] for j in jobs),unique_runs=len(jobs),
             matching_donor_calibrations=sum(j["same_donor_calibration"] for j in jobs),
             success_success_first=dict(Counter((r["first"] or {}).get("phase","none") for r in neg)))
    save(ROOT/"summary.json",summary)
    with (ROOT/"per_arm.csv").open("w",encoding="utf8",newline="") as f:
        fields="arm pairs controls ever_closed control_seed_rescued_grasp failure_seed_retained_control_grasp both_outcomes_stayed_with_xy".split()
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for a,s in byarm.items():w.writerow(dict(arm=a,**s))
    closed=m["ever_closed"]
    brief=(f"All {len(rr)} no-grasp E120 failures had same-arm grasp controls on {m['arms']} arms. "
           f"The first geometry separation preceded pad contact in both native trials for {m['first_geometry_before_native_contact']} pairs. "
           f"Only {closed} failures received a positive closing command during close. Swapping calibration rescued {m['control_seed_rescued_grasp']} failed placements.")
    phases=", ".join(f"{k} {v}" for k,v in m["phase"].items());negstr=", ".join(f"{k} {v}" for k,v in summary["success_success_first"].items())
    d=m["distance_mm"]
    doc=["# E202 · Where the failed grasps separate","",brief,"","## Matching and timing","",
         f"The 22 E198 and seven E199 placements never grasped under any of four tested estimator schedules. Each was paired with the nearest starting cube XY at which E120 grasped on the identical arm and panel. There were {m['controls']} distinct successful control episodes. {m['control_full_success']}/29 matched control assignments completed the entire placement. Start locations differed by median {d[1]:.1f} mm (range {d[0]:.1f}–{d[2]:.1f}); some distant or reused controls are weak local comparisons. All 29 failures are represented.",
         "",f"First detected geometry differences by phase: {phases}. Of these, {m['sustained']} met the three-consecutive-command criterion; other detections use the respective phase endpoints. Compare-task clocks start after calibration; each command lasts 40 ms. The per-case table gives the specific signal and both clocks. Absolute start-to-goal differences are controlled with a fractional progress requirement during approach. Approach completion was recorded on {m['approach_reached_failure']}/29 failure runs and {m['approach_reached_control']}/29 matched controls.",
         "",f"Threshold sensitivity (half and double the primary margins respectively): {m['phase_half']} and {m['phase_double']}. Applying the same detector to {len(neg)} nearest success–success comparisons on eligible arms also produced these first phases: {negstr}. An early geometry difference can be benign. Neither its first threshold crossing nor a different pad timestamp proves that the task became unrecoverable at that moment.",
         "","## Closing geometry and contact","",
         f"At entry to close, median horizontal errors from the active grasp goal were {m['close_failure_xy_mm']:.1f} mm on failures and {m['close_control_xy_mm']:.1f} mm on their controls. Median absolute height errors were {m['close_failure_height_mm']:.1f} and {m['close_control_height_mm']:.1f} mm. The frozen readiness tolerances are 8 mm horizontal, 12 mm vertical, tool axis error below 0.08, and 8 mm cube drift. Violations can overlap. Counts across failures: {m['failed_checks']}.",
         "",f"Across the whole task, maximum simultaneous pad counts among failures: {m['pad_count']}. First phase-aligned pad separation between the native trajectories: {m['pad_phase']}. The archives count a grasp only when both pads touch the cube in the same 2 ms physics step. The gallery shows saved states at command resolution; exact contact event times are in the detailed results.",
         "","## Same-placement calibration intervention","",
         f"Across {len(jobs)} distinct replays, {summary['native_replays']} native trials reproduced archived states and traces exactly. {summary['matching_donor_calibrations']}/{len(jobs)} reproduced the calibration donor's full measured history. Each pair crosses placement and calibration seed in both directions. On failure XY with the successful seed, {m['control_seed_rescued_grasp']}/29 grasped and {m['control_seed_rescued_task']}/29 completed pick-and-place. On control XY with the failure seed, {m['failure_seed_retained_control_grasp']}/29 still grasped. Both native grasp outcomes followed XY across seeds for {m['both_outcomes_stayed_with_xy']}/29 pairs. This tests two seeds per placement, including their effects on both physical state and estimator. It does not establish a seed-independent reachability boundary.",
         "", "The detailed file includes every crossed outcome, earliest relative geometry separation when identical-XY outcomes flip, failed readiness criteria, first and first bilateral pad events, sensitivity to geometry thresholds and alternative same-arm controls.",
         "", "[Per-case CSV](per_case.csv) · [Per-arm CSV](per_arm.csv) · [Detailed cases and contact times](paired_results.json) · [Success–success comparison](success_pair_check.json) · [All 29 matched replay videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    register(ROOT,"E202","Same-arm grasp divergence and crossed calibration",brief,["grasp_divergence_replay.py","grasp_divergence_analysis.py","grasp_comparison_videos.py","grasp_comparison_report.py"])


def effect(rr):
    def score(k):
        wins=sum(r["lower"][k] and not r["native"][k] for r in rr);losses=sum(r["native"][k] and not r["lower"][k] for r in rr)
        return dict(original=sum(r["native"][k] for r in rr),lower=sum(r["lower"][k] for r in rr),added=wins,removed=losses,net=wins-losses)
    return dict(n=len(rr),**{k:score(k) for k in ("success","grasped","lifted","collision")})


def lower_report():
    rr=[read(LOWER/p/f"case_{t['case']}/result.json") for p,src in PANELS.items() for t in read(src/"cases.json")]
    assert len(rr)==168
    failed={(r["panel"],r["failure"]) for r in read(ROOT/"pairs.json")}
    subset=[r for r in rr if (r["panel"],r["case"]) in failed];assert len(subset)==29
    summary=dict(by_panel={p:effect([r for r in rr if r["panel"]==p]) for p in PANELS},
        by_arm={a:effect([r for r in rr if r["body"]==a]) for a in sorted({r["body"] for r in rr})},
        target_failures=effect(subset),all=effect(rr))
    save(LOWER/"summary.json",summary);save(LOWER/"paired.json",rr)
    with (LOWER/"per_arm.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["arm","n","original_complete","lower_complete","rescues","losses","original_grasps","lower_grasps","original_collisions","lower_collisions"])
        for a,v in summary["by_arm"].items():
            s=v["success"];g=v["grasped"];c=v["collision"];w.writerow([a,v["n"],s["original"],s["lower"],s["added"],s["removed"],g["original"],g["lower"],c["original"],c["lower"]])
    treatment(rr)
    passed=all(v["success"]["net"]>0 and v["collision"]["net"]<=0 for v in summary["by_panel"].values())
    f=summary["target_failures"]
    s=summary["all"]["success"]
    brief=f"Lowering only the approach waypoint by 30 mm rescued {s['added']} complete tasks and lost {s['removed']} on 168 matched placements. Of the original 29 no-grasp failures, {f['grasped']['lower']} grasped and {f['success']['lower']} completed the full task."
    doc=["# E203 · Lower approach waypoint under frozen E120 recovery","",brief,"",
        "The candidate changes the Cartesian approach target from 330 mm to 300 mm. The descent and closing goals, all phase budgets, estimator weights, home configurations, calibration seeds, contact protections and recovery code are unchanged. Each new rollout matched the corresponding native initial estimator, full calibration history, frozen bias and model XML. The intervention was specified after diagnosing existing failures and before simulating any alternate outcomes. These are fitting-family results from previously studied placements.","",
        "| Panel | Starts | Original completions | Lower completions | Rescues / losses | Grasps original → lower | Collisions original → lower |","|---|---:|---:|---:|---:|---:|---:|"]
    for p,v in summary["by_panel"].items():
        a=v["success"];g=v["grasped"];c=v["collision"]
        doc.append(f"| {p} | {v['n']} | {a['original']} | {a['lower']} | {a['added']} / {a['removed']} | {g['original']} → {g['lower']} | {c['original']} → {c['lower']} |")
    doc+=["",("The candidate met the two-panel net-success and collision criteria. Independent prospective replication is needed before a generalization claim." if passed else "The candidate missed the predeclared promotion criterion of a positive completion gain on each panel without an increase in collisions on either. Retain the original approach as baseline."),"",
          "[All paired outcomes](paired.json) · [Per-arm CSV](per_arm.csv) · [Full summary](summary.json) · [Matched success and failure videos](videos/index.html)"]
    (LOWER/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    register(LOWER,"E203","Lowering the approach waypoint with recovery frozen",brief,["lower_approach_panel.py","grasp_comparison_videos.py","grasp_comparison_report.py"])


if __name__=="__main__":
    paired_report() if sys.argv[1]=="pairs" else lower_report()

