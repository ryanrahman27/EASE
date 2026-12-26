"""Verify and summarize E202 through E206 in their common research report."""
from pathlib import Path
import json
import re
import shutil
from .grasp_divergence_replay import ROOT,read,save,digest
from .lower_approach_panel import ROOT as LOWER
from .grasp_boundary_replay import ROOT as BOUNDARY
from .stall_pose_guidance import ROOT as LATE
from .descent_entry_guidance import ROOT as EARLY


def main():
    studies=[("E202",ROOT),("E203",LOWER),("E204",BOUNDARY),("E205",LATE),("E206",EARLY)]
    ledger=read(Path("outputs/ease_iteration_review_v1/studies.json"))
    assert [x["experiment"] for x in ledger[-5:]]==[s for s,_ in studies]
    counts={}
    for study,d in studies:
        for filename,h in read(d/"result_hashes.json").items():assert digest(d/filename)==h,(study,filename)
        clips=read(d/"videos/manifest.json")
        assert all(digest(d/"videos"/v["file"])==v["sha256"] for v in clips)
        assert len(clips)==next(r["videos"] for r in ledger if r["experiment"]==study)
        counts[study]=len(clips)
    pair=read(ROOT/"summary.json")["overall"];near=read(BOUNDARY/"summary.json")["overall"]
    lines=["# EASE grasp investigation · E202 through E206","",
      "These studies use frozen E120 and original bounded recovery as the reference. The 168 original development-panel placements are reused for the controller comparisons. Calibration crossovers and midpoint simulations are targeted diagnostics and should not be pooled into a task-success rate.","",
      "## Where the trajectories first separate","",
      f"Across all 29 original no-grasp failures, geometry separated before either native trial made pad contact. The matched success was a median {pair['distance_mm'][1]:.1f} mm away. At closing, E120 issued a positive aperture command for every matched successful grasp and none of the failures. Median horizontal grasp-goal error reached {pair['close_failure_xy_mm']:.1f} mm for failures and {pair['close_control_xy_mm']:.1f} mm for their controls. A calibration swap recovered {pair['control_seed_rescued_grasp']} of the 29 grasps.",
      "",f"The fixed-seed follow-up located {near['bracketed']} nearby opposite-outcome pairs, median {near['median_final_mm']:.1f} mm apart. The primary detector first separated them during descent in {near['phases'].get('descend',0)}, during approach in {near['phases'].get('approach',0)}, and found no threshold crossing in {near['phases'].get('none',0)}. This comparison gives stronger evidence about timing because starting geometry is nearby and the measured calibration is identical. The detector localizes measured differences and does not identify a unique irreversible step.",
      "","[Original pair measurements](per_case.csv) · [Calibrations and 2 ms contact events](paired_results.json) · [Reachability witnesses](pose_feasibility/report.md) · [Fixed-seed descent example](../ease_grasp_boundary_v1/pair_100_descent.png)",
      "","## What changed full-task success?","",
      "| Frozen recovery in every condition | E198 (104 starts) | E199 (64 starts) | Rescues / losses vs E120 | Original 29 regained grasp / task |",
      "|---|---:|---:|---:|---:|","| E120 reference | 72 | 49 | — | 0 / 0 |"]
    models={}
    for name,d in (("30 mm lower approach",LOWER),("Privileged posture at command 49",LATE),("Privileged posture at command 1",EARLY)):
        s=read(d/"summary.json");p=s["by_panel"];b=s.get("overall",s.get("all"));target=s["target_failures"]
        wins=b["success"]["added"];losses=b["success"]["removed"]
        lines.append(f"| {name} | {p['E198']['success']['lower']} | {p['E199']['success']['lower']} | {wins} / {losses} | {target['grasped']['lower']} / {target['success']['lower']} |")
        models[name]=dict(completions=[p[t]["success"]["lower"] for t in ("E198","E199")],wins=wins,losses=losses,
            collision_counts=[p[t]["collision"]["lower"] for t in ("E198","E199")],target_grasps=target["grasped"]["lower"],target_placed=target["success"]["lower"],
            passes=all(p[t]["success"]["net"]>0 and p[t]["collision"]["net"]<=0 for t in ("E198","E199")))
    early=read(EARLY/"summary.json");late=read(LATE/"summary.json")
    lines+=["",f"Original collision episode counts were 17 and 5. The earlier posture-guidance condition issued commands on {early['overall']['issued']}/168 placements compared with {late['overall']['issued']} for the late condition. This intervention uses exact simulator geometry and the pre-intervention state to supply a joint waypoint outside the learned estimator. All frozen protection, recovery, command cap and time budget checks still apply. No E120 weights were trained or replaced.",
      "", "Passing the predeclared test requires increased completion on both panels with no collision increase on either. "
      +("The following conditions met it: "+", ".join(n for n,m in models.items() if m["passes"])+". Any such result remains a fitting diagnostic." if any(m["passes"] for m in models.values()) else "None of the options met that criterion. The original E120 remains the task baseline."),
      "","## Reports and replays","", "| Study | Technical record | Saved replays |","|---|---|---:|"]
    for study,d in studies:
        rel="." if d==ROOT else "../"+d.name
        lines.append(f"| {study} | [Report]({rel}/report.md) · [Per-arm results]({rel}/per_arm.csv) | [{counts[study]} videos]({rel}/videos/index.html) |")
    out=ROOT/"investigation.md";out.write_text("\n".join(lines)+"\n",encoding="utf8")
    for link in re.findall(r'\]\(([^)]+)\)',out.read_text(encoding="utf8")):assert (ROOT/link).is_file(),link
    save(ROOT/"series_results.json",dict(conditions=models,videos=counts))
    shutil.copyfile(__file__,ROOT/"source"/Path(__file__).name)
    hashes=read(ROOT/"result_hashes.json")
    for k in ("investigation.md","series_results.json","source/"+Path(__file__).name):hashes[k]=digest(ROOT/k)
    save(ROOT/"result_hashes.json",hashes)
    print(json.dumps(dict(conditions=models,videos=counts)),flush=True)


if __name__=="__main__":main()

