"""E195. Predict which switch time rescues a placement from its first three commands."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import delayed_grasp_switch as previous
from .candidate_action_audit import read,save,digest

ROOT=Path("outputs/ease_rescue_timing_v1")
GRIPPER=previous.prior.GRIPPER
SEQUENCE=[f"command_{t}_joint_{j}" for t in range(1,4) for j in range(1,7)]+[
    f"motion_{t}_{axis}_mm" for t in range(1,4) for axis in "xyz"]
MODELS={"gripper":GRIPPER,"gripper_and_executed":GRIPPER+SEQUENCE}


def extract(row):
    c,i,k=row["cohort"],row["case"],row["k3"]
    online=previous.ARCHIVES[c]/"online"
    name=f"{i}_e120_ensemble_frozen_bias.json"
    trial=read(online/"trials"/name)
    trace=trial["trace"][:k];actions=read(online/"actions"/name)[k-3:k]
    assert len(actions)==3 and [x["phase"] for x in actions]==["descend"]*3
    assert [x["phase"] for x in trace[-4:]]==["approach","descend","descend","descend"]
    assert not any(x["pads"] or any("cube" in contact for contact in x["bad"]) for x in trace)
    pos=np.array([x["position"] for x in trace[-4:]])
    np.testing.assert_allclose([x["position_before"] for x in actions],pos[:-1],atol=1e-12,rtol=0)
    cmds=np.array([x["executed_command"] for x in actions]);assert cmds.shape==(3,6)
    delta=np.diff(pos,axis=0)*1000
    np.testing.assert_allclose(delta.sum(0)/.12,[row["f3"][f"velocity_{a}"] for a in "xyz"],atol=1e-8)
    assert row["eligible"] and row["k6"]==k+3
    b,e,l=[row[key]["success"] for key in ("baseline","a3","a6")]
    timing="early_only" if not b and e and not l else "late_only" if not b and l and not e else "other"
    return {key:row[key] for key in ("cohort","body","case","k3","k6","baseline","a3","a6")}|dict(timing=timing,
        features=row["f3"]|dict(zip(SEQUENCE,np.r_[cmds.ravel(),delta.ravel()],strict=True)))


def bootstrap(y,s,arms):
    # Cross-body as well as within-body event pairs contribute to pooled AUROC.
    unique=np.unique(arms);mask=[arms==b for b in unique]
    weights=np.random.default_rng(195).multinomial(len(unique),np.ones(len(unique))/len(unique),4000)
    pos=weights@np.array([sum(y&m) for m in mask]);neg=weights@np.array([sum(~y&m) for m in mask])
    mass=np.zeros((len(mask),len(mask)))
    for i,a in enumerate(mask):
        for j,b in enumerate(mask):
            gaps=np.subtract.outer(s[a&y],s[b&~y]);mass[i,j]=np.sum((gaps>0)+.5*(gaps==0))
    valid=pos*neg>0
    return dict(valid=int(valid.sum()),interval=np.quantile(np.einsum("bi,ij,bj->b",weights,mass,weights)[valid]/(pos*neg)[valid],[.025,.975]).tolist())


def readout(rows,scores):
    target=np.array([r["timing"] for r in rows])
    e,l=target=="early_only",target=="late_only"; selected=e|l
    body=np.array([r["body"] for r in rows])
    b,early,late=np.array([[r[k]["success"] for k in ("baseline","a3","a6")] for r in rows]).T
    pick_early=scores>=.5; chosen=np.where(pick_early,early,late)
    metrics=previous.prior.previous.metrics
    per={}
    for arm in np.unique(body):
        idx=selected&(body==arm)
        if idx.any():
            per[str(arm)]=metrics(e[idx],scores[idx])|dict(correct_early=int(sum(idx&e&pick_early)),correct_late=int(sum(idx&l&~pick_early)))
    aucs=[m["auc"] for m in per.values() if m["auc"] is not None]
    return dict(n=len(rows),arms=len(set(body)),early_only=int(e.sum()),late_only=int(l.sum()),both_rescue=int(sum(~b&early&late)),
        conditional=metrics(e[selected],scores[selected]),bootstrap=bootstrap(e[selected],scores[selected],body[selected]),
        within_arm_auc=float(np.mean(aucs)) if aucs else None,per_arm=per,
        correct_early=int(sum(e&pick_early)),correct_late=int(sum(l&~pick_early)),chose_early=int(pick_early.sum()),
        early_only_vs_all=metrics(e,scores),fixed_early=int(early.sum()),fixed_late=int(late.sum()),E120=int(b.sum()),
        timed_success=int(chosen.sum()),task_gains=int(sum(~b&chosen)),task_losses=int(sum(b&~chosen)),
        sacrificed_vs_always_early=int(sum(early&~chosen)),gained_vs_always_early=int(sum(~early&chosen)))


def evaluate():
    for sub in ("videos","source"):(ROOT/sub).mkdir(parents=True,exist_ok=True)
    source=previous.ROOT/"rows.json";h=digest(source)
    assert h==read(previous.ROOT/"result_hashes.json")["rows.json"]
    for path,expected in read(previous.ROOT/"protocol.json")["frozen"].items():assert digest(Path(path))==expected
    save(ROOT/"protocol.json",dict(study="E195",source=str(source),sha256=h,
        population="All 657 E194 fitting placements for policy accounting. Primary contrast restricted to E120 failures where exactly one switch time completed pick-and-place. Labels refer to the two tested switch times only.",
        design="Train a direct binary classifier on early-only versus late-only rescues from other E185 arms. Use a fixed L2 penalty of 10 and train-only standardization. Apply a fixed 0.5 threshold to every evaluated placement. Leave out all E185 placements on each target arm. E187 never enters fitting or threshold selection.",
        features=MODELS,decision="End of third 40 ms descent command. Primary gripper-only features. Secondary includes the three actually executed six-joint commands and each corresponding measured 3D gripper displacement.",
        analysis="Report pooled ranking, within-arm ranking, conditional counts, average precision, and full-episode completions versus E120 and fixed three/six timing. Describe observed approach and losing-branch outcomes. Video gallery covers every timing-exclusive rescue."))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(extract,read(source)))
    save(ROOT/"rows.json",rows)
    bodies=np.array([r["body"] for r in rows]);cohorts=np.array([r["cohort"] for r in rows])
    target=np.array([r["timing"] for r in rows]);pred=[{k:r[k] for k in ("body","case","cohort","timing")}|dict(scores={}) for r in rows]
    folds=[];summary={}
    for name,cols in MODELS.items():
        x=np.array([[r["features"][k] for k in cols] for r in rows]);assert np.isfinite(x).all()
        scores=np.full(len(rows),np.nan)
        for arm in np.unique(bodies):
            train=(cohorts=="E185")&(bodies!=arm)&(target!="other");test=bodies==arm
            y=target[train]=="early_only";assert len(set(y))==2
            center=x[train].mean(0);scale=x[train].std(0);scale[scale<1e-10]=1
            z=(x-center)/scale
            beta=previous.prior.previous.fit_logistic(z[train],y.astype(float))
            scores[test]=expit(z[test]@beta[1:]+beta[0])
            folds.append(dict(model=name,excluded_arm=int(arm),train_cases=[r["case"] for r,m in zip(rows,train) if m],
                train_arms=np.unique(bodies[train]).tolist(),training_early=int(y.sum()),training_late=int(sum(~y)),
                columns=cols,mean=center.tolist(),scale=scale.tolist(),coef=beta.tolist()))
        assert np.isfinite(scores).all()
        for i,p in enumerate(pred):p["scores"][name]=float(scores[i])
        for c in previous.ARCHIVES:
            mask=cohorts==c;summary.setdefault(c,{})[name]=readout([r for r,m in zip(rows,mask) if m],scores[mask])
    save(ROOT/"folds.json",folds);save(ROOT/"predictions.json",pred);save(ROOT/"summary.json",summary)
    events=[];groups={}
    for r,p in zip(rows,pred):
        if r["timing"]=="other":continue
        score=p["scores"]["gripper"];pick="early" if score>=.5 else "late"
        event={k:r[k] for k in ("case","cohort","body","k3","k6","baseline","a3","a6","timing")}|dict(
            scores=p["scores"],picked=pick,correct=r["timing"]==pick+"_only",
            tags=[f"Only {r['timing'].split('_')[0]} rescues  |  Predicted {pick}"])
        events.append(event);groups.setdefault((r["cohort"],r["timing"]),[]).append(r)
    save(ROOT/"exclusive_rescues.json",events)
    descriptors={}
    for (c,group),rr in groups.items():
        losing="a6" if group=="early_only" else "a3"
        features={k:np.quantile([r["features"][k] for r in rr],[.25,.5,.75]).tolist() for k in GRIPPER}
        descriptors.setdefault(c,{})[group]=dict(n=len(rr),gripper_quartiles=features,
            losing_no_grasp=sum(not r[losing]["grasped"] for r in rr),losing_no_lift=sum(not r[losing]["lifted"] for r in rr),
            losing_after_lift=sum(r[losing]["lifted"] for r in rr))
    save(ROOT/"comparison.json",descriptors)


if __name__=="__main__":evaluate()
