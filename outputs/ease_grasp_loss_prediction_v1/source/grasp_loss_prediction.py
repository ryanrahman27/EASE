"""E193. Predict paired grasp losses on contact-free fitting placements."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import precontact_push as previous
from .candidate_action_audit import read, save, digest

ROOT=Path("outputs/ease_grasp_loss_prediction_v1")
ARM_COMMANDS=[f"{branch}_joint_{j+1}" for branch in ("online","switch") for j in range(6)]
GRIPPER=previous.POSE+previous.MOTION
ACTIONS=previous.prior.COMMAND+ARM_COMMANDS
MODELS={"gripper":GRIPPER,"actions":ACTIONS,"combined":GRIPPER+ACTIONS,
        "earlier_action_model":previous.prior.MODELS["history_actions"]}
SENSITIVITY={"gripper_action_summaries":GRIPPER+previous.prior.COMMAND,
             "gripper_history_action_summaries":GRIPPER+previous.prior.HISTORY+previous.prior.COMMAND}


def label(row):
    c,i=row["cohort"],row["case"]
    base=previous.ARCHIVES[c]
    old=read((previous.prior.OUT if c=="E185" else base)/"rows"/f"{i}.json")
    assert (old["case"],old["step"],old["body"])==(i,row["step"],row["body"])
    for key,value in old["features"].items():assert row["features"][key]==value
    p=base/f"case_{i}/after_3"
    trials=[read(base/"online/trials"/f"{i}_e120_ensemble_frozen_bias.json"),
            read(p/"trials"/f"{i}_after_3_frozen_bias.json")]
    k=row["step"]
    assert trials[0]["trace"][:k]==trials[1]["trace"][:k]
    assert trials[0]["calibration"]==trials[1]["calibration"]
    assert all(t["trace"][k]["phase"]=="descend" for t in trials)
    record=dict(row)
    record["features"]=row["features"]|dict(zip(ARM_COMMANDS,old["online_command"]+old["switch_command"],strict=True))
    for key,t in zip(("baseline","switched"),trials):
        assert t["dof"]==6 and row[key]==old[key] and row[key]["success"]==t["success"]
        assert not t["success"] or t["lifted"]
        assert not t["lifted"] or t["grasped"]
        record[key]=row[key]|{k:t[k] for k in ("grasped","lifted")}
    b,s=record["baseline"],record["switched"]
    record.update(grasp_loss=b["success"] and not s["lifted"],
                  lift_loss=b["lifted"] and not s["lifted"],
                  no_bilateral=b["success"] and not s["grasped"],
                  later_loss=b["success"] and s["lifted"] and not s["success"])
    return record


def prepare():
    for sub in ("source","videos"):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    source=previous.ROOT/"rows.json"
    h=read(previous.ROOT/"result_hashes.json")
    assert digest(source)==h["rows.json"]
    base=previous.ARCHIVES["E187"]
    for path,sha in (read(base/"locked.json")|read(base/"protocol.json")["weights"]).items():
        assert digest(Path(path))==sha
    save(ROOT/"protocol.json",dict(experiment="E193",source=str(source),rows_sha256=digest(source),
        population="Same E192 contact-free matched pairs from E185 and E187. Decision immediately after the third descent command. Both candidate commands computed on the shared state before acting.",
        primary="E120 completes the full pick-and-place and the analytical switch never lifts the cube with both pads above z=0.275 m.",
        diagnostics="Separate zero bilateral contact, two-pad contact without lift, and full-task losses after lift. Score broader lift-loss endpoint and conditional E120-success subgroup with the frozen primary scores.",
        models=MODELS,training="Fit unweighted logistic regression to the primary target using E192 regularization and training-fold standardization. Leave entire test arm out of E185. Evaluate the same fold on E187 later placements without refitting. No parameter or threshold search.",
        warning="Primary combined score at or above the training 75th percentile retains E120. Otherwise switch. Apply the same operating-point rule to each feature ablation.",
        uncertainty="4000 paired bootstrap draws of E185 test arms, conditional on fitted scores. Report pooled and mean within-arm AUROC, average precision, false alarms, missed losses, task completions and foregone rescues.",
        videos="Lowest case ID in each available warning/outcome cell per cohort. Also show the first switch rescue and first loss after a successful lift, where available."))
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(label,read(source)))
    save(ROOT/"rows.json",rows)


def evaluate():
    rows=read(ROOT/"rows.json"); n=len(rows)
    arms=np.array([r["body"] for r in rows]);cohorts=np.array([r["cohort"] for r in rows])
    y=np.array([r["grasp_loss"] for r in rows])
    pred=[dict(cohort=r["cohort"],case=r["case"],body=r["body"],grasp_loss=r["grasp_loss"],scores={},thresholds={}) for r in rows]
    folds=[]
    models=MODELS|SENSITIVITY
    for name,cols in models.items():
        x=np.array([[r["features"][k] for k in cols] for r in rows])
        assert np.isfinite(x).all()
        for arm in np.unique(arms):
            train=(cohorts=="E185")&(arms!=arm);test=np.flatnonzero(arms==arm)
            mean=x[train].mean(0);scale=x[train].std(0);scale[scale<1e-10]=1
            z=(x-mean)/scale
            assert len(np.unique(y[train]))==2
            beta=previous.fit_logistic(z[train],y[train].astype(float))
            scores=expit(z@beta[1:]+beta[0]);threshold=float(np.quantile(scores[train],.75))
            folds.append(dict(model=name,excluded_body=int(arm),training_bodies=np.unique(arms[train]).tolist(),
                n_train=int(train.sum()),events=int(y[train].sum()),columns=cols,mean=mean.tolist(),
                scale=scale.tolist(),coef=beta.tolist(),threshold=threshold))
            for i in test:
                pred[i]["scores"][name]=float(scores[i]);pred[i]["thresholds"][name]=threshold
    assert len(pred)==n and all(len(p["scores"])==len(models) for p in pred)
    save(ROOT/"predictions.json",pred);save(ROOT/"folds.json",folds)
    summary={};clips=[]
    for cohort in previous.ARCHIVES:
        idx=np.flatnonzero(cohorts==cohort)
        rr=[rows[i] for i in idx];a=arms[idx];target=y[idx]
        positives=sum(r["baseline"]["success"] for r in rr)
        out=dict(n=len(rr),arms=len(np.unique(a)),E120_success=positives,
                 primary=int(target.sum()),lift_loss=sum(r["lift_loss"] for r in rr),
                 no_bilateral=sum(r["no_bilateral"] for r in rr),later_loss=sum(r["later_loss"] for r in rr),
                 metrics={},policies={})
        for name in models:
            s=np.array([pred[i]["scores"][name] for i in idx]);warning=s>=np.array([pred[i]["thresholds"][name] for i in idx])
            per={str(b):previous.metrics(target[a==b],s[a==b]) for b in np.unique(a)}
            valid=[m["auc"] for m in per.values() if m["auc"] is not None]
            success=np.array([r["baseline"]["success"] for r in rr])
            rescues=np.array([r["switched"]["success"] and not r["baseline"]["success"] for r in rr])
            out["metrics"][name]=previous.metrics(target,s)|dict(within_arm_auc=float(np.mean(valid)) if valid else None,
                eligible_arms=len(valid),per_arm=per,among_E120_success=previous.metrics(target[success],s[success]),
                broader_lift_loss=previous.metrics(np.array([r["lift_loss"] for r in rr]),s))
            out["policies"][name]=previous.policy(rr,~warning)|dict(warnings=int(warning.sum()),prevented=int(sum(warning&target)),
                missed=int(sum(~warning&target)),false_alarms=int(sum(warning&~target)),foregone_rescues=int(sum(warning&rescues)))
            if name=="combined":
                for mask,tag in ((warning&target,"correct warning"),(~warning&target,"missed grasp loss"),(warning&~target,"false alarm"),
                                 (~warning&~target,"correct low risk"),(rescues,"switch rescues task"),
                                 (np.array([r["later_loss"] for r in rr]),"loss after lift")):
                    if not np.any(mask):continue
                    j=int(np.flatnonzero(mask)[0]);r=rr[j]
                    clip=next((v for v in clips if (v["cohort"],v["case"])==(cohort,r["case"])),None)
                    if clip:clip["tags"].append(tag)
                    else:clips.append({k:r[k] for k in ("cohort","case","body","baseline","switched","grasp_loss")}|dict(
                        tags=[tag],risk=float(s[j]),threshold=pred[idx[j]]["thresholds"][name]))
        for name,choice in (("E120",False),("always_switch",True)):
            out["policies"][name]=previous.policy(rr,[choice]*len(rr))
        assert out["policies"]["always_switch"]["lost_success"]==out["primary"]+out["later_loss"]
        summary[cohort]=out
    save(ROOT/"summary.json",summary);save(ROOT/"video_selection.json",clips)
    save(ROOT/"sensitivity_design.json",dict(models=SENSITIVITY,selection="Exploratory after the primary comparison. Keep folds, labels, regularization and thresholds fixed. Remove raw candidate vectors, then add the prior history channels. Gripper inputs already include both E186 state channels up to a sign change."))


if __name__=="__main__":
    if sys.argv[1]=="run":
        prepare();evaluate()
    elif sys.argv[1]=="evaluate":
        evaluate()
