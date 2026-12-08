"""Technical report and artifact checks for the E194 timing study."""
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import delayed_grasp_switch as run,delayed_grasp_analysis as analysis,delayed_grasp_videos as media
from .delayed_grasp_switch import ROOT,read,save,digest


def bootstrap(rows,pred):
    pairs=[(r,p) for r,p in zip(rows,pred) if r["cohort"]=="E185" and r["eligible"]]
    arms=np.array([r["body"] for r,p in pairs]);bodies=np.unique(arms)
    loss,rescue=np.array([analysis.labels(r,"a6") for r,p in pairs]).T
    draws=np.random.default_rng(194).multinomial(len(bodies),np.full(len(bodies),1/len(bodies)),4000)
    results={}
    for target,negative in (("all_other_cases",~loss),("rescues",rescue)):
        masks=[arms==b for b in bodies];den=(draws@[sum(loss&m) for m in masks])*(draws@[sum(negative&m) for m in masks])
        good=den>0;aucs={}
        for name in ("stale","late","six_history"):
            s=np.array([p["models"][name]["score"] for _,p in pairs])
            mass=np.zeros((len(masks),len(masks)))
            for i,a in enumerate(masks):
                for j,b in enumerate(masks):
                    diff=np.subtract.outer(s[a&loss],s[b&negative]);mass[i,j]=np.sum((diff>0)+.5*(diff==0))
            aucs[name]=np.einsum("bi,ij,bj->b",draws,mass,draws)[good]/den[good]
        results[target]=dict(valid=int(good.sum()),late_minus_stale=np.quantile(aucs["late"]-aucs["stale"],[.025,.975]).tolist(),
            full_history_minus_stale=np.quantile(aucs["six_history"]-aucs["stale"],[.025,.975]).tolist())
    return results


def finish():
    rows=read(ROOT/"rows.json");pred=read(ROOT/"predictions.json");summary=read(ROOT/"summary.json")
    clips=read(ROOT/"videos/manifest.json");files=read(ROOT/"video_selection.json")
    for r,p in zip(rows,pred,strict=True):
        assert all(r[k]==p[k] for k in ("case","cohort","body"))
    for f in read(ROOT/"folds.json"):assert f["excluded"] not in f["train_arms"]
    for v,r in zip(clips,files,strict=True):
        assert v["displayed_states_verified"] and all(v[k]==val for k,val in r.items())
        assert digest(ROOT/"videos"/v["file"])==v["sha256"]
    for p,h in read(ROOT/"protocol.json")["frozen"].items():assert digest(Path(p))==h
    ci=bootstrap(rows,pred);save(ROOT/"bootstrap.json",ci)
    models={"early":"Switch at 3, measure at 3","stale":"Switch at 6, measure at 3",
            "late":"Switch at 6, measure at 6","six_history":"Switch at 6, use both windows"}
    lines=["# E194 · Waiting three more descent commands before switching","",
        "We compared a permanent analytical switch after three descent commands with the same switch after six. Three more commands cost 120 ms. The arm continued under online E120 during the wait. E120, recovery, geometry protections, release behavior and phase budgets were frozen.","",
        "## Matched placements and labels","",
        "The full denominator is the 657 E193 fitting placements with a contact-free prefix at the early decision. The 16-arm E185 set had archived three- and six-command continuations. We ran the missing later continuations on the three-arm E187 set. Each eligible six-command run reproduced the E120 calibration, full recorded prefix, and every joint position and velocity through the decision. An unavailable late decision retains E120. Neither object displacement nor contact status is used by the warning rule.","",
        "A grasp loss means E120 completes pick-and-place and the switched branch never achieves a two-pad lift above 0.275 m. An analytical rescue means switching completes the task on a placement where E120 fails. These are paired labels for a particular switch time. The table follows individual early rescues through the later switch.","",
        "| Placements | Eligible at 6 | Contact during wait | Grasp losses at 3 → 6 | Rescues at 3 | Still rescued at 6 | Lost during wait | Newly rescued at 6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c,r in summary.items():
        lines.append(f"| {c} ({r['n']}) | {r['eligible_six']} | {r['contact_during_wait']} | {r['early_losses']} → {r['late_losses']} | {r['early_rescues']} | {r['retained_early_rescues']} | {r['lost_early_rescues']} | {r['new_late_rescues']} |")
    lines+=["","## Does waiting reveal which switch will lose the grasp?","",
        "Each checkpoint model uses measured gripper pose relative to the commanded pick goal and motion over the preceding 120 ms. A timing control uses early measurements to predict the exact same six-command outcomes. A secondary model uses both windows to retain the full 240 ms of observed descent. Inputs exclude candidate actions and outcomes. All models use the same L2-regularized logistic fit, training-fold standardization and test-arm exclusion as E193. E187 uses the E185 fold excluding the entire corresponding arm and never enters training. The early gripper scores and thresholds reproduced E193 to 1e-12.","",
        "Loss-versus-rescue AUROC counts how often a loss receives a higher warning score than a rescue. Overall AUROC and average precision (AP) include all eligible placements. Within-arm AUROC averages arms with both classes equally.","",
        "| Cohort | Decision and measurements | AUROC | AP | Within-arm AUROC | Loss-versus-rescue AUROC | AUROC on common contact-free subset |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for c,r in summary.items():
        for k,name in models.items():
            m=r["metrics"][k]
            lines.append(f"| {c} | {name} | {m['auc']:.3f} | {m['ap']:.3f} | {m['mean_within_arm_auc']:.3f} | {m['loss_vs_rescue_auc']:.3f} | {m['both_checkpoints_precontact']['auc']:.3f} |")
    lo,hi=ci["rescues"]["late_minus_stale"]
    lines+=["",f"For E185, the paired 95% arm-bootstrap interval for the change in six-command loss-versus-rescue AUROC with updated measurements was {lo:+.3f} to {hi:+.3f}. This resamples whole test arms with predictions fixed. Bootstrap results include the number of draws containing both outcomes.","",
        "## What the warnings would do in a full episode","",
        "A warning retains E120. With no warning, the arm switches at the stated checkpoint. The primary cutoff is the 75th percentile of the training scores. A second cutoff is at least that high and strictly above every rescue score in that training fold. It tests whether protecting all training rescues carries over to held arms. There was no test-set threshold search.","",
        "| Cohort | Decision | Cutoff | Caught / missed grasp losses | Blocked / available rescues at decision | Original early rescues realized | Task completions |",
        "|---|---|---|---:|---:|---:|---:|"]
    for c,r in summary.items():
        lines.append(f"| {c} | E120 throughout | — | — | — | 0 / {r['early_rescues']} | {r['E120_success']} / {r['n']} |")
        for k in ("early","late","six_history"):
            for which,desc in (("always","Always switch"),("q75","Training upper quarter"),("rescue_cut","Protect training rescues")):
                if k=="six_history" and which=="always":continue
                p=r["policies"][f"{k}_{which}"];nres=r["early_rescues" if k=="early" else "late_rescues"]
                lines.append(f"| {c} | {models[k]} | {desc} | {p['caught']} / {p['missed']} | {p['blocked_rescues']} / {nres} | {p['original_rescues_realized']} / {r['early_rescues']} | {p['completions']} / {r['n']} |")
    lines+=["","“Blocked” counts rescues still available at the chosen checkpoint. The original-rescues column also charges the strategy for rescue opportunities that disappeared during the wait. Other task losses after a lift are included in completion counts. These fitting cohorts have different placement distributions. E187 concentrates difficult neighborhoods from three previously selected fitting arms.","",
        "## Artifacts","",
        f"The {len(clips)} synchronized videos show E120, switching at three, and switching at six on the same placement. Each displayed gripper and cube pose was checked against the trial record, and every video was decoded to verify its frame count.","",
        "[Success and failure videos](videos/index.html) · [Metrics and decisions](summary.json) · [Per-placement predictions](predictions.json) · [Fold parameters](folds.json) · [Protocol](protocol.json)",""]
    note=[]
    for c,r in summary.items():
        w=r["policies"]["late_q75"]
        note.append(f"{c} retained {r['retained_early_rescues']}/{r['early_rescues']} original analytical rescues after waiting. The six-command warning caught {w['caught']}/{r['late_losses']} grasp losses and blocked {w['blocked_rescues']}/{r['late_rescues']} rescues still available.")
    fig,axes=plt.subplots(1,2,figsize=(8.6,4.1),sharex=True,sharey=True,layout="constrained")
    for ax,(c,r) in zip(axes,summary.items()):
        for model,color in (("early","#22699c"),("late","#b35b32")):
            loss=r["early_losses" if model=="early" else "late_losses"]
            for threshold,marker in (("q75","o"),("rescue_cut","s")):
                w=r["policies"][f"{model}_{threshold}"]
                ax.scatter(100*w["original_rescues_realized"]/r["early_rescues"],100*w["caught"]/loss,
                           color=color,marker=marker,s=70,label=f"{3 if model=='early' else 6} commands · "+("upper quarter" if threshold=="q75" else "protect rescues"))
        ax.set(xlim=(-4,104),ylim=(-4,104),title=c);ax.grid(alpha=.2)
    axes[0].legend(loc="upper right",fontsize=8);fig.supxlabel("Original early rescues completed (%)")
    fig.supylabel("Grasp losses caught at decision (%)")
    fig.savefig(ROOT/"rescue_tradeoff.png",dpi=155);plt.close(fig)
    lines[lines.index("## Artifacts"):lines.index("## Artifacts")]=["![Grasp protection and original rescue retention](rescue_tradeoff.png)",""]
    lines[2:2]=[" ".join(note),""]
    lines[lines.index("## What the warnings would do in a full episode"):lines.index("## What the warnings would do in a full episode")]=[
        "On identical six-command outcomes, updating the gripper measurements improved loss-versus-rescue AUROC from 0.608 to 0.715 on E185. On the later E187 placements it fell from 0.554 to 0.503. Using both motion windows gave 0.483 on E187. The later observed motion therefore helped distinguish the two outcomes in the broader cohort only.",""]
    lines[lines.index("## Artifacts"):lines.index("## Artifacts")]=[
        "With the primary cutoff the delayed rule matched E120 at 239 completions on E185 and completed seven fewer tasks on E187 (152 versus 159). Only 10 of the 42 original E187 rescues were realized after both waiting and applying the warning. The cutoff designed to spare every training rescue still blocked 15 of the 34 available late rescues on E187. These results support retaining E120 as the baseline.",""]
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf8")
    ledger=Path("outputs/ease_iteration_review_v1");title="## E194 · Delayed gripper-only grasp-loss prediction"
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md",ledger/"WORKING_STATE.md"):
        old=p.read_text(encoding="utf8");rel=Path(os.path.relpath(ROOT,p.parent)).as_posix()
        if title not in old:
            block=title+"\n\n"+" ".join(note)+f" [Report]({rel}/report.md) · [Videos]({rel}/videos/index.html)\n"
            if p.name=="WORKING_STATE.md":p.write_text("# Latest checkpoint: E194 complete\n\n"+block+"\n---\n"+old,encoding="utf8")
            else:
                with p.open("a",encoding="utf8") as stream:stream.write("\n"+block)
    studies=read(ledger/"studies.json")
    if not any(s["experiment"]=="E194" for s in studies):
        save(ledger/"studies.json",studies+[dict(experiment="E194",folder=ROOT.as_posix(),report_exists=True,videos=len(clips))])
    for f in (__file__,run.__file__,analysis.__file__,media.__file__,run.runner.__file__,run.prior.previous.__file__):
        shutil.copy2(f,ROOT/"source"/Path(f).name)
    save(ROOT/"status.json",dict(complete=True,placements=len(rows),new_continuations=summary["E187"]["eligible_six"],three_way_videos=len(clips)))
    paths=[*ROOT.glob("*.*"),*(ROOT/"videos").glob("*"),*(ROOT/"source").glob("*"),*(ROOT/"E187").glob("case_*/after_6/result.json")]
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in paths if p.name!="result_hashes.json"})


if __name__=="__main__":finish()
