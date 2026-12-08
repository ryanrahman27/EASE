"""Finalize the E195 technical report, arm-level comparisons and replay gallery."""
from pathlib import Path
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import rescue_timing as study,rescue_timing_fresh,rescue_gap_analysis,rescue_timing_videos,delayed_grasp_videos
from .rescue_timing import ROOT,read,save,digest


def fmt(v):
    return "—" if v is None else f"{v:.3f}"


def finish():
    arc=read(ROOT/"summary.json"); gap=read(ROOT/"gap_comparison.json"); comp=read(ROOT/"comparison.json")
    fresh=read(ROOT/"fresh/analysis_rows.json");excluded=read(ROOT/"fresh/excluded.json")
    cases=read(ROOT/"fresh/cases.json");assert len(fresh)+len(excluded)==len(cases)==72
    events=read(ROOT/"exclusive_rescues.json")+read(ROOT/"fresh/exclusive_rescues.json")
    clips=read(ROOT/"videos/manifest.json")
    assert [(e["cohort"],e["case"]) for e in events]==[(v["cohort"],v["case"]) for v in clips]
    for v in clips:
        assert v["displayed_states_verified"] and not v["baseline"]["success"] and v["a3"]["success"]!=v["a6"]["success"]
        assert digest(ROOT/"videos"/v["file"])==v["sha256"]
    for f in read(ROOT/"folds.json"):assert f["excluded_arm"] not in f["train_arms"]
    folds=read(ROOT/"fresh/gap_folds.json")
    for p,h in read(ROOT/"fresh/locked.json").items():assert digest(Path(p))==h
    f=gap["Fresh"]["gap"];m=gap["Fresh"]["gripper"]
    head=(f"The gripper model chose the early switch for 20/21 later early-only rescues and waited for 1/13 late-only rescues. Its ranking AUROC was 0.484. On {f['n']} fresh eligible placements, the locked gap rule correctly chose early for {f['correct_early']}/{f['early_only']} and waited for {f['correct_late']}/{f['late_only']}.")
    lines=["# E195 · Predicting which placements need an early analytical switch","",head,"",
        "## What counts as a rescue","",
        "All three continuations use the same calibrated simulated arm and placement. E120 either controls the entire task or switches permanently to the analytical estimator immediately after three or six completed descent commands. The interval between switch opportunities is 120 ms. Recovery, protections, phase budgets and release behavior stayed frozen. An early-only rescue requires E120 and the six-command switch to fail, with the three-command switch completing the full pick-and-place. A late-only rescue reverses the two switch outcomes. The labels express necessity relative to these two tested times.","",
        "In the broader E185 cohort, six placements needed the early switch and five needed the late switch. Five more were rescued at either time. In the later E187 cohort those counts were 21, 13 and 21. The primary timing model learned only from the 11 exclusive E185 examples across four arms. The test arm was excluded from training, feature scaling and threshold fitting. The three later fitting arms were scored by their corresponding E185 folds. E187 itself supplied no training rows.","",
        "## How the two groups approached the cube","",
        "The first decision used observations through the end of the third command. Horizontal gap is measured from the gripper center to the commanded grasp center. Closing speed is positive toward that goal. The failing switch was checked for a two-pad lift independently of full-task completion.","",
        "| Cohort | Successful switch time | Cases | Median horizontal gap | Median horizontal closing speed | Failing branch never lifted | Failing branch failed after lift |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for c,d in comp.items():
        for tag in ("early_only","late_only"):
            r=d[tag];q=r["gripper_quartiles"]
            lines.append(f"| {c} | {tag.replace('_',' ')} | {r['n']} | {q['gap_xy'][1]:.1f} mm | {q['closing_speed_xy'][1]:.1f} mm/s | {r['losing_no_lift']} | {r['losing_after_lift']} |")
    lines+=["","## Direct held-arm classification","",
        "The primary model uses the established 20 gripper-pose and velocity measurements. A second fit adds the three actual six-joint command vectors and their three measured tool displacements. Both use the E193 logistic penalty, training-only standardization and a fixed early threshold of 0.5. Only observations already available to both branches enter the predictors. The classifier’s score is conditional on the two exclusive classes. The all-placement rule below chooses a switch time on every eligible placement without knowing whether it is rescuable.","",
        "| Cohort | Features | Early-only correctly routed | Late-only correctly routed | AUROC | Mean within-arm AUROC | Average precision |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for c,d in arc.items():
        for name,r in d.items():
            lines.append(f"| {c} | {name.replace('_',' ')} | {r['correct_early']}/{r['early_only']} | {r['correct_late']}/{r['late_only']} | {fmt(r['conditional']['auc'])} | {fmt(r['within_arm_auc'])} | {fmt(r['conditional']['ap'])} |")
    lines+=["","The retrospective E185 gripper AUROC of 0.600 has a 95% arm-bootstrap interval of 0.278 to 1.000. Only two source arms had examples of both timing classes. The E187 gripper rule chose the successful time on 21/34 exclusive placements, the same count as always switching early. Its average within-arm AUROC was 0.569 over those three arms. Full fold membership, class counts and held-arm scores are retained.","",
        "## Locked test of a simpler gap rule","",
        "The scalar gap was identified after inspecting both archived cohorts. Its archival results are exploratory. Before running any new outcome, we fixed the direction (larger gap selects early) and per-arm threshold (midpoint of early-only and late-only median gaps on other E185 arms). The three thresholds were "+", ".join(f"{folds[str(a)]['early_cut_mm']:.2f} mm on {a}" for a in sorted({r['body'] for r in fresh}))+". These estimates come from sparse folds.","",
        f"We then simulated 72 distinct placements on the three fitting arms, with fresh calibration seeds and matched E120, early-switch and late-switch continuations. Each arm received 12 jitters near historical early-only placements and 12 near late-only placements. Anchor families were enriched using historical outcomes; all fresh coordinates, cutoffs, fold parameters and calibration seeds were fixed before evaluation. {len(fresh)} placements met the original early eligibility and contact screen; {len(excluded)} were excluded. Six-command eligibility was {sum(r['eligible_six'] for r in fresh)}/{len(fresh)} among included cases. The fresh set tests new placements on previously studied arms. Models still exclude the evaluation arm from fitting.","",
        "| Cohort and predictor | Early-only correctly routed | Late-only correctly routed | Ranking AUROC | Mean within-arm AUROC |",
        "|---|---:|---:|---:|---:|"]
    for c,d in gap.items():
        for name in ("gap","gripper"):
            if name not in d:continue
            r=d[name];lines.append(f"| {c} · {name} | {r['correct_early']}/{r['early_only']} | {r['correct_late']}/{r['late_only']} | {fmt(r['auc'])} | {fmt(r['within_arm_auc'])} |")
    lines+=["","Gap AUROC uses the raw distance before thresholding. On fresh placements the gap rule got seven of nine exclusive timings right. Always switching early got eight. The sole late-only rescue was on arm 1850103. The gap rule waited for it but also waited for both early-only rescues on that same arm. Its pooled AUROC of 0.750 therefore rests on a single late case and does not establish within-arm discrimination. The fresh data use previously sampled neighborhoods, and repeated jitters around an anchor are dependent.","",
        "## What happens across complete episodes","",
        "| Cohort | Eligible | E120 throughout | Always switch at 3 | Always switch at 6 | Gripper timing rule | Gap timing rule |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for c,d in gap.items():
        r=d["gap"];total=arc[c]["gripper"]["timed_success"] if c in arc else m["completions"]
        lines.append(f"| {c} | {r['n']} | {r['E120']} | {r['fixed_early']} | {r['fixed_late']} | {total} | {r['completions']} |")
    lines+=["","Full-episode counts include placements E120 already completes and placements for which neither timing rescues the task. Prospective predictions do not get an E120-outcome or rescue-membership indicator. The full gripper model finished 33/71 fresh tasks and the gap rule finished 31/71, compared with 34/71 for the fixed early switch and 36/71 for E120. Neither timing predictor improved on the fixed early switch on fresh placements. E120 remains the baseline.","",
            "![Horizontal gap at the third command](gap_distribution.png)","",
            f"The {len(clips)} three-way videos cover the compared early-only and late-only rescues. In each video E120 fails, one analytical switch succeeds, and the other fails. The renderer checked state equality through the switch, each displayed gripper and cube position and the decoded frame count.","",
            "[Success and failure videos](videos/index.html) · [Held-arm predictions](predictions.json) · [Per-arm results](summary.json) · [Gap-rule results](gap_comparison.json) · [Fresh placements and predictions](fresh/analysis_rows.json) · [Protocol](protocol.json)",""]
    rr=read(ROOT/"rows.json")+fresh
    fig,axes=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout="constrained")
    rng=np.random.default_rng(195)
    for ax,c in zip(axes,("E185","E187","Fresh")):
        for j,g in enumerate(("early_only","late_only")):
            vals=[r["features"]["gap_xy"] for r in rr if r["cohort"]==c and r["timing"]==g]
            ax.scatter(j+rng.uniform(-.09,.09,len(vals)),vals,color=("#287295","#ab5433")[j],alpha=.8,s=22)
            if vals:ax.plot([j-.18,j+.18],[np.median(vals)]*2,c="black",lw=1.5)
        ax.set_title(c);ax.set_xticks([0,1],["Early only","Late only"]);ax.set_xlim(-.5,1.5);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Horizontal gap at command 3 (mm)");fig.savefig(ROOT/"gap_distribution.png",dpi=155);plt.close(fig)
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf8")
    title="## E195 · Rescue timing from the first three commands";ledger=Path("outputs/ease_iteration_review_v1")
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md",ledger/"WORKING_STATE.md"):
        old=p.read_text(encoding="utf8");rel=Path(os.path.relpath(ROOT,p.parent)).as_posix()
        if title not in old:
            note=title+"\n\n"+head+f" [Report]({rel}/report.md) · [Videos]({rel}/videos/index.html)\n"
            if p.name=="WORKING_STATE.md":p.write_text("# Latest checkpoint: E195 complete\n\n"+note+"\n---\n"+old,encoding="utf8")
            else:
                with p.open("a",encoding="utf8") as stream:stream.write("\n"+note)
    studies=read(ledger/"studies.json")
    if not any(s["experiment"]=="E195" for s in studies):
        save(ledger/"studies.json",studies+[dict(experiment="E195",folder=ROOT.as_posix(),report_exists=True,videos=len(clips))])
    for src in (__file__,study.__file__,rescue_timing_fresh.__file__,rescue_gap_analysis.__file__,rescue_timing_videos.__file__,delayed_grasp_videos.__file__):
        shutil.copy2(src,ROOT/"source"/Path(src).name)
    save(ROOT/"status.json",dict(complete=True,archived_eligible=657,fresh_scheduled=72,fresh_eligible=len(fresh),verified_replays=len(clips)))
    paths=[*ROOT.glob("*.*"),*(ROOT/"source").glob("*"),*(ROOT/"videos").glob("*"),*(ROOT/"fresh").glob("*.*"),*(ROOT/"fresh").glob("case_*/after_*/result.json")]
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in paths if p.name!="result_hashes.json"})


if __name__=="__main__":finish()
