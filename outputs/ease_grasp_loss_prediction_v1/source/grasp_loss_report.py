"""E193 paired arm bootstrap, experiment report, and ledger."""
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import grasp_loss_prediction as study,grasp_loss_videos,candidate_action_videos
from .grasp_loss_prediction import ROOT,read,save,digest


def uncertainty(rows,pred):
    ids=np.array([r["body"] for r in rows])
    arms=np.unique(ids); masks=[ids==arm for arm in arms]
    y=np.array([r["grasp_loss"] for r in rows])
    counts=np.random.default_rng(193).multinomial(len(arms),np.ones(len(arms))/len(arms),4000)
    positive=counts@np.array([sum(y[m]) for m in masks]);negative=counts@np.array([sum(~y[m]) for m in masks])
    valid=positive*negative>0
    samples={}
    for name in study.MODELS:
        s=np.array([p["scores"][name] for p in pred])
        mass=np.zeros((len(arms),len(arms)))
        for i,a in enumerate(masks):
            for j,b in enumerate(masks):
                diff=np.subtract.outer(s[a&y],s[b&~y])
                mass[i,j]=np.sum((diff>0)+.5*(diff==0))
        samples[name]=np.einsum("bi,ij,bj->b",counts,mass,counts)[valid]/(positive*negative)[valid]
    ci=lambda a:np.quantile(a,[.025,.975]).tolist()
    return dict(draws=len(counts),valid_draws=int(valid.sum()),auc=ci(samples["combined"]),
                difference={k:ci(samples["combined"]-v) for k,v in samples.items() if k!="combined"})


def finish():
    summary=read(ROOT/"summary.json");rows=read(ROOT/"rows.json");pred=read(ROOT/"predictions.json")
    clips=read(ROOT/"videos/manifest.json");selection=read(ROOT/"video_selection.json")
    assert len(clips)==len(selection)
    for v,r in zip(clips,selection):
        assert all(v[k]==value for k,value in r.items()) and v["shown_states_verified"]
        assert digest(ROOT/"videos"/v["file"])==v["sha256"]
    for r,p in zip(rows,pred,strict=True):
        assert all(r[k]==p[k] for k in ("body","case","cohort","grasp_loss"))
        x=r["features"]
        np.testing.assert_allclose(np.linalg.norm(np.subtract([x[k] for k in study.ARM_COMMANDS[:6]],
                                                              [x[k] for k in study.ARM_COMMANDS[6:]])),x["joint_gap_rad"],atol=1e-12)
    folds=read(ROOT/"folds.json")
    for f in folds:
        train=[r for r in rows if r["cohort"]=="E185" and r["body"]!=f["excluded_body"]]
        assert set(f["training_bodies"])=={r["body"] for r in train} and len(train)==f["n_train"]
        assert sum(r["grasp_loss"] for r in train)==f["events"]
    e185=lambda data:[r for r in data if r["cohort"]=="E185"]
    ci=uncertainty(e185(rows),e185(pred));save(ROOT/"arm_bootstrap.json",ci)
    names={"gripper":"Gripper pose and motion","actions":"Candidate actions","combined":"Gripper and candidate actions",
           "earlier_action_model":"Earlier history and action summaries","gripper_action_summaries":"Gripper and action summaries",
           "gripper_history_action_summaries":"Gripper, history and action summaries","E120":"E120 throughout","always_switch":"Always switch"}
    lines=["# E193 · Predicting when switching loses an E120 grasp","",
        "Combining the measured gripper trajectory with both protected candidate joint commands reduced grasp-loss ranking accuracy relative to gripper measurements alone on both fitting cohorts. The combined warning preserved some grasps and also blocked some successful analytical rescues. E120 remains the baseline.","",
        "## Matched comparison","",
        "We reused 657 existing six-joint fitting placements with a contact-free approach. E120 was common to both branches for three completed descent commands. At the decision, one branch continued E120 and the other permanently switched to the analytical estimator. The recovery controller, protections, interaction budgets and release fix were frozen. The 15 placements already excluded by E192 stayed outside this evaluation.","",
        "The primary event required E120 to finish the entire pick-and-place while the switched arm never lifted the cube with both pads above 0.275 m. This definition includes failures to acquire a two-pad grasp and failures to convert two-pad contact into a lift. A switched branch that lifted the cube and failed later belongs to a separate category. We also scored the same predictions on the broader definition in which E120 only needs to lift.","",
        "| Cohort | Eligible placements | E120 completions | Lost grasp | Never had two-pad contact | Contact without lift | Lost task after lift |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for c,r in summary.items():
        lines.append(f"| {c} | {r['n']} | {r['E120_success']} | {r['primary']} | {r['no_bilateral']} | {r['primary']-r['no_bilateral']} | {r['later_loss']} |")
    lines+=["","## Held-arm prediction","",
        "The gripper model used pre-switch position, tilt and motion over the last 120 ms. The action model used the two proposed six-joint commands and eight descriptors of their differences, projection and predicted endpoint effects. The combined model concatenated these inputs. The earlier history/action comparator uses the E186 representation. Candidate commands include the existing geometry-based protections. Post-switch contact, cube motion and task success were used only for labeling or evaluation.","",
        "Each logistic fit used the same fixed L2 penalty and standardized features on E185 training arms only. Each of the 16 fitting arms was held out in turn. E187 collected later placements enriched for difficult switch decisions on three of those arms. Their entire bodies were excluded from their respective E185 fits. Training folds, coefficients and all held-arm scores are archived.","",
        "| Inputs | E185 AUROC | E187 AUROC | E185 average precision | E187 average precision | E185 / E187 mean within-arm AUROC |",
        "|---|---:|---:|---:|---:|---:|"]
    def table(name):
        a,b=[r["metrics"][name] for r in summary.values()]
        return f"| {names[name]} | {a['auc']:.3f} | {b['auc']:.3f} | {a['ap']:.3f} | {b['ap']:.3f} | {a['within_arm_auc']:.3f} / {b['within_arm_auc']:.3f} |"
    lines.extend(table(k) for k in study.MODELS)
    interval=lambda x:" to ".join(f"{v:.3f}" for v in x)
    lines+=["",f"Loss prevalence was 2.9% in E185 and 13.8% in E187. Only five of the 16 broader-panel arms supplied a positive event. Mean within-arm AUROC uses arms with both classes. The combined E185 AUROC had a 95% arm-bootstrap interval of {interval(ci['auc'])}. Its paired difference from gripper alone was bounded by {interval(ci['difference']['gripper'])}. Intervals resample arms with predictions fixed and omit draws containing a single outcome class.","",
        "On the subset where E120 completed the task, the combined score had AUROC 0.611 and 0.612. When the broader label counted any E120 lift that switching lost, AUROC was 0.563 and 0.629. These checks use the primary classifier without refitting.","",
        "## Action representation sensitivity","",
        "After the primary comparison we removed the twelve raw joint-command coordinates and repeated the fits. A second variant included the earlier motion-estimator history channels. This was an exploratory comparison on the same outcomes.","",
        "| Inputs | E185 AUROC | E187 AUROC | E185 average precision | E187 average precision | E185 / E187 mean within-arm AUROC |",
        "|---|---:|---:|---:|---:|---:|"]
    lines.extend(table(k) for k in study.SENSITIVITY)
    lines+=["","Removing the raw commands raised broader-panel AUROC. Adding history reached 0.735 there and 0.660 on the later placements. Gripper alone reached 0.662 on those later placements.","",
        "## Actual task outcomes at the warning threshold","",
        "Each model warned at its training-score 75th percentile. The decision rule retained E120 for warnings and switched elsewhere. Counts below use the two archived continuations for each placement. A foregone rescue is a task the analytical branch would have completed and E120 failed.","",
        "| Cohort | Rule | Switches | Completions | Grasp losses prevented / missed | False alarms | Foregone rescues | Task gains / losses vs E120 | Collisions |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c,r in summary.items():
        for name in ("E120","always_switch","gripper","actions","combined"):
            p=r["policies"][name];loss=f"{p['prevented']} / {p['missed']}" if "prevented" in p else "—"
            lines.append(f"| {c} | {names[name]} | {p['switches']} | {p['success']} | {loss} | {p.get('false_alarms','—')} | {p.get('foregone_rescues','—')} | {p['gained_success']} / {p['lost_success']} | {p['collisions']} |")
    lines+=["","The combined rule completed four fewer tasks than E120 on the broader set and seven more on the later set. A false alarm here means the paired grasp-loss event did not occur. Some false alarms can still prevent a later task failure. The later placements concentrate on difficult neighborhoods of three arms, and the two cohorts do not support a consistent completion gain.","",
            "![Held-arm ranking of grasp losses](ranking.png)","",
            f"All {len(clips)} paired videos were rendered from the recorded states. The renderer checked the shared prefix, displayed cube and gripper positions, outcome labels and decoded frame count. The gallery includes all four warning outcomes, switch rescues and losses after a successful lift.","",
            "[Success and failure videos](videos/index.html) · [Summary and per-arm results](summary.json) · [Held-arm predictions](predictions.json) · [Bootstrap intervals](arm_bootstrap.json) · [Protocol](protocol.json)",""]
    fig,ax=plt.subplots(figsize=(7,3.2),layout="constrained")
    for c,offset in (("E185",-.08),("E187",.08)):
        ax.scatter([summary[c]["metrics"][m]["auc"] for m in study.MODELS],np.arange(4)+offset,label=c)
    ax.set_yticks(range(4),[names[m] for m in study.MODELS]);ax.invert_yaxis();ax.set_xlim(0,1)
    ax.axvline(.5,color=".5",ls=":");ax.set_xlabel("Held-arm AUROC for losing a grasp E120 completes")
    ax.legend(loc="upper left");fig.savefig(ROOT/"ranking.png",dpi=150);plt.close(fig)
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf8")
    ledger=Path("outputs/ease_iteration_review_v1")
    title="## E193 · Held-arm prediction of grasp losses after switching"
    note="The combined gripper and candidate-action score reached AUROC 0.566 and 0.631 on the two fitting cohorts. Gripper alone reached 0.696 and 0.662. The combined warning caught 4/11 and 21/39 losses, yielding 235/374 and 166/283 task completions compared with E120’s 239 and 159. Recovery stayed frozen."
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md",ledger/"WORKING_STATE.md"):
        old=p.read_text(encoding="utf8");rel=Path(os.path.relpath(ROOT,p.parent)).as_posix()
        if title not in old:
            block=title+"\n\n"+note+f" [Report]({rel}/report.md) · [Videos]({rel}/videos/index.html)\n"
            if p.name=="WORKING_STATE.md":p.write_text("# Latest checkpoint: E193 complete\n\n"+block+"\n---\n"+old,encoding="utf8")
            else:
                with p.open("a",encoding="utf8") as stream:stream.write("\n"+block)
    studies=read(ledger/"studies.json")
    if not any(s["experiment"]=="E193" for s in studies):
        save(ledger/"studies.json",studies+[dict(experiment="E193",folder=ROOT.as_posix(),report_exists=True,videos=len(clips))])
    for f in (__file__,study.__file__,study.previous.__file__,grasp_loss_videos.__file__,candidate_action_videos.__file__):
        shutil.copy2(f,ROOT/"source"/Path(f).name)
    save(ROOT/"status.json",dict(complete=True,paired_placements=len(rows),paired_videos=len(clips)))
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in ROOT.rglob("*") if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    finish()
