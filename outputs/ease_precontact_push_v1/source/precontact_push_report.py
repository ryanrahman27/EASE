"""Arm-level uncertainty, placement-208 check, and E192 research ledger."""
import os
from pathlib import Path
import shutil
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import precontact_push as study,precontact_push_videos as videos
from .precontact_push import ROOT,ARCHIVES,read,save,digest,metrics


def interval(values):
    return np.quantile(values,[.025,.975]).tolist()


def boot(rows,pred):
    arms=np.array([r["body"] for r in rows]);unique=np.unique(arms)
    rng=np.random.default_rng(192)
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=4000)
    target="analytical_push"
    y=np.array([r[target] for r in rows]);labels=[arms==b for b in unique]
    pos=np.array([sum(y[m]) for m in labels]);neg=np.array([sum(~y[m]) for m in labels])
    denom=(counts@pos)*(counts@neg)
    order={}
    for name in ("position_motion","position","prior_actions","prior_history"):
        s=np.array([p["scores"][target][name] for p in pred])
        matrix=np.zeros((len(unique),len(unique)))
        for i,a in enumerate(labels):
            for j,b in enumerate(labels):
                gap=np.subtract.outer(s[a&y],s[b&~y])
                matrix[i,j]=np.sum((gap>0)+.5*(gap==0))
        order[name]=np.einsum("bi,ij,bj->b",counts,matrix,counts)[denom>0]/denom[denom>0]
    return {"auc":interval(order["position_motion"]),**{f"vs_{k}":interval(order["position_motion"]-v) for k,v in order.items() if k!="position_motion"}}


def check208():
    ref=Path("outputs/ease_placement208_divergence_v1")
    fold=next(f for f in read(ROOT/"folds.json") if f["excluded_body"]==1850110 and f["model"]=="position_motion" and f["target"]=="analytical_push")
    assert 1850110 not in fold["train_bodies"]
    rows=[]
    for d in sorted((ref/"runs").iterdir()):
        _,s,swap=d.name.split("_"); online=d/"online"; stem="208_e120_ensemble_frozen_bias"
        p=read(d/"case_208/after_3/result.json");k=p["switch"];tr=read(online/"trials"/f"{stem}.json")["trace"][:k]
        assert not any(r["pads"] or any("cube" in contact for contact in r["bad"]) for r in tr)
        x=study.gripper_features(online,stem,k,tr,np.r_[read(d/"cases.json")[208]["xy"],.24])
        z=(np.array([x[c] for c in fold["columns"]])-fold["mean"])/fold["scale"]
        score=float(expit(z@fold["coefficients"]+fold["intercept"]))
        rows.append(dict(start=int(s[1:]),swap=swap,score=score,threshold=fold["threshold"],
                         warning=score>=fold["threshold"],switched=p["switched"],baseline=p["baseline"]))
    return rows


def main():
    rows=read(ROOT/"rows.json");pred=read(ROOT/"predictions.json");summ=read(ROOT/"summary.json")
    clips=read(ROOT/"videos/manifest.json"); excluded=read(ROOT/"excluded.json")
    folds=read(ROOT/"folds.json");assert all(f["excluded_body"] not in f["train_bodies"] for f in folds)
    assert [(r["cohort"],r["case"]) for r in rows]==[(r["cohort"],r["case"]) for r in pred]
    intervals=boot([r for r in rows if r["cohort"]=="E185"],[p for p in pred if p["cohort"]=="E185"])
    rep208=check208()
    by_cohort={}
    for cohort in ARCHIVES:
        rs=[r for r in rows if r["cohort"]==cohort];ps=[p for p in pred if p["cohort"]==cohort]
        scores=np.array([p["scores"]["analytical_push"]["position_motion"] for p in ps])
        by_cohort[cohort]=metrics(np.array([r["switched"]["peak_mm"]>8 for r in rs]),scores)
    save(ROOT/"sensitivity.json",dict(E185_cluster_bootstrap=intervals,severe_push=by_cohort,placement208=rep208))
    lines=["# E192 · Can the gripper’s approach predict a cube push?","",
        "A pre-contact gripper score ranked later analytical pushes with AUROC near 0.65 in both fitting cohorts. It was less consistent at identifying pushes introduced by switching, particularly among placements on the same arm. E120 remains the baseline.","",
        "## Design","",
        "We retrospectively scored paired, complete pick-and-place trajectories from the existing frozen-controller archives. Both branches shared every recorded observation through three completed descent commands. One continued with E120 and one switched permanently to the analytical estimator. All protections, recovery, release and interaction budgets were identical. No controller was retrained.","",
        f"Of 672 placements, {len(rows)} had a contact-free task prefix and a stationary cube at the decision. The screen removed {sum(r['cohort']=='E185' for r in excluded)} E185 and {sum(r['cohort']=='E187' for r in excluded)} E187 placements. Each command records the union of pad contacts and other prohibited contacts over its twenty physics ticks. Stationarity uses a 1e-6 mm tolerance on the recorded pre-switch horizontal drift. These filters define the evaluation population.","",
        "The position model uses signed offsets from the commanded grasp center, horizontal distance, offsets in the gripper’s horizontal closing frame and tilt. The motion model adds average tool velocity over 120 ms, final 40 ms velocity, approach speed and a constant-velocity estimate of lateral offset near grasp height, capped at 160 ms. The gripper’s measured pose was reconstructed from saved joint state and the simulator’s kinematics. The pick goal was supplied. Object motion and contacts supplied eligibility and outcome labels only.","",
        "Each logistic classifier used the same fixed penalty, with feature standardization learned on other E185 arms. Historical features and candidate actions from E186 were refit on the new push targets using the same folds. Each of the 16 E185 bodies was excluded in its entirety from its own model. Each later E187 placement was scored by the corresponding E185 model excluding its arm. The three E187 arms were chosen in earlier work for difficult switch decisions and include neighborhoods of prior failures. These are reused fitting data.","",
        "## Prediction","",
        "A push means that horizontal cube displacement exceeded 1 mm at a 40 ms sample before closing. An added push means that only the analytical branch crossed that threshold. Those two targets have separately fitted classifiers. AUROC gives half credit for ties. Average precision (AP) is reported against the event frequency. The within-arm AUROC averages only arms with both outcomes, weighting each arm equally.","",
        "| Cohort | Endpoint | Input | Events / cases | AUROC | AP | Mean within-arm AUROC |",
        "|---|---|---|---:|---:|---:|---:|"]
    for c in ARCHIVES:
        for target in study.ENDPOINTS:
            for m,r in summ[c]["scores"][target].items():
                lines.append(f"| {c} | {target.replace('_',' ')} | {m.replace('_',' ')} | {r['events']} / {r['n']} | {r['auc']:.3f} | {r['ap']:.3f} | {r['within_arm_auc']:.3f} |")
    ci=lambda key:" to ".join(f"{v:.3f}" for v in intervals[key])
    lines+=["",f"The E185 95% arm-bootstrap interval for gripper position and motion AUROC was {ci('auc')}. Its paired AUROC difference from position alone had interval {ci('vs_position')}, and from the earlier candidate-action inputs {ci('vs_prior_actions')}. These intervals resample arms with predictions fixed. A training event-rate score is constant within each fold. Leaving a high-risk arm out lowers its training event rate, which can invert the pooled ordering for this comparator.","",
        "![Ranking within each fitting arm](within_arm.png)","",
        "## Can a warning improve pick and place?","",
        "For the primary score we flagged the highest-risk quarter of each training fold, using that fold’s numerical threshold at evaluation. The resulting rule kept E120 for a warning and switched otherwise. The table uses actual paired rollout outcomes on the same eligible placements. The number of test warnings varies with the test distribution.","",
        "| Cohort | Decision | Switches | Completions | Pushes | Pushes added over E120 | Task gains / losses vs E120 | Collision episodes |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in ARCHIVES:
        for m,r in summ[c]["policies"].items():
            lines.append(f"| {c} | {m.replace('_',' ')} | {r['switches']} | {r['success']} | {r['pushes']} | {r['added_pushes']} | {r['gained_success']} / {r['lost_success']} | {r['collisions']} |")
    for c in ARCHIVES:
        cc=summ[c]["confusion"]
        lines+=["",f"{c} produced {cc['correct warning']} correct warnings, {cc['false alarm']} false alarms and {cc['missed push']} missed pushes. The warning can avoid an analytical push while E120 itself can still push the cube."]
    lines+=["","## Sensitivity to larger pushes and the motivating placement","",
        "As a follow-up, we evaluated the same primary risk scores against an 8 mm pre-close peak. This is the drift magnitude used in grasp readiness. A peak can subside before the controller checks the gripper at close entry.",""]
    for c,r in by_cohort.items():
        lines.append(f"- {c} had {r['events']} larger pushes in {r['n']} eligible pairs. AUROC was {r['auc']:.3f} and AP was {r['ap']:.3f}.")
    lines+=["","The eight E191 conditions below are a descriptive check on the known placement that motivated this experiment. They share a single arm and placement. One native condition duplicates an E185 trajectory. They contribute no additional cases to the cohort totals. Scores come from the model that excluded that arm.","",
        "| Calibration start | Swapped | Risk score | Warning | Analytical peak drift | Analytical completion |",
        "|---:|---|---:|---|---:|---|"]
    for r in rep208:
        lines.append(f"| {r['start']} | {r['swap']} | {r['score']:.3f} | {'yes' if r['warning'] else 'no'} | {r['switched']['peak_mm']:.2f} mm | {'success' if r['switched']['success'] else 'failure'} |")
    lines+=["","On placement 208, the score warned only for the combined swap on start 1902, where the analytical branch pushed the cube 22.6 mm and failed. The motion-only swap also caused a push under the primary definition (4.0 mm), which the score missed. Both controllers nevertheless completed that task. This distinction matters when using a push warning to make a task decision.","",
        "Across the three later arms, within-arm AUROC for analytical pushes was 0.444, 0.559 and 0.814. For the separately fitted added-push model the mean within-arm AUROC was 0.440. The single favorable warning on placement 208 therefore provides insufficient evidence to promote a switching rule.","",
        "## Artifacts","",
        f"The {len(clips)} synchronized videos show correct warnings, missed pushes, false alarms, rescues and lost task successes. The renderer checked the complete shared state prefix, verified displayed gripper and cube positions against recorded trajectories and decoded each output to verify the frame count.","",
        "[Videos](videos/index.html) · [Fold predictions](predictions.json) · [Per-arm metrics and paired outcomes](summary.json) · [Sensitivity checks](sensitivity.json) · [Protocol](protocol.json)",""]
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.3),width_ratios=(2.3,1),layout="constrained")
    for ax,c in zip(axes,ARCHIVES):
        rr=summ[c]["scores"]["analytical_push"]
        selected=[a for a,v in rr["position_motion"]["per_arm"].items() if v["auc"] is not None]
        for name,mark,dy in [("position","o",-.13),("position_motion","s",.13)]:
            ax.scatter([rr[name]["per_arm"][a]["auc"] for a in selected],np.arange(len(selected))+dy,label=name.replace("_"," + "),marker=mark)
        ax.set_yticks(np.arange(len(selected)),selected);ax.axvline(.5,ls=":",c=".45")
        ax.set_xlim(-.02,1.02);ax.set_title(c);ax.set_xlabel("Within-arm AUROC");ax.grid(axis="x",alpha=.15)
    axes[0].legend();fig.savefig(ROOT/"within_arm.png",dpi=150);plt.close(fig)
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf8")
    ledger=Path("outputs/ease_iteration_review_v1")
    title="## E192 · Pre-contact gripper prediction of cube pushes"
    excerpt="The arm-excluded gripper score reached AUROC 0.649 on 374 fitting placements and 0.650 on 283 later placements. For pushes added by switching, AUROC was 0.747 and 0.587. The warning rule completed 233 versus E120’s 239 tasks in the first cohort and 165 versus 159 in the later cohort. Recovery stayed frozen."
    for f in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md",ledger/"WORKING_STATE.md"):
        old=f.read_text(encoding="utf8");link=Path(os.path.relpath(ROOT,f.parent)).as_posix()
        if title not in old:
            block=title+"\n\n"+excerpt+f" [Report]({link}/report.md) · [Videos]({link}/videos/index.html)\n"
            if f.name=="WORKING_STATE.md":f.write_text("# Latest checkpoint: E192 complete\n\n"+block+"\n---\n"+old,encoding="utf8")
            else:
                with f.open("a",encoding="utf8") as stream:stream.write("\n"+block)
    studies=read(ledger/"studies.json")
    if not any(r["experiment"]=="E192" for r in studies):
        save(ledger/"studies.json",studies+[dict(experiment="E192",folder=ROOT.as_posix(),report_exists=True,videos=len(clips))])
    for f in (__file__,study.__file__,videos.__file__,study.prior.__file__):shutil.copy2(f,ROOT/"source"/Path(f).name)
    save(ROOT/"status.json",dict(complete=True,pairs=len(rows),excluded=len(excluded),videos=len(clips)))
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in ROOT.rglob("*") if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    main()
