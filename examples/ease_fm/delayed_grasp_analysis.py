"""Score switching at three or six commands using only pre-decision gripper motion."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit

from .delayed_grasp_switch import ROOT,NEW,ARCHIVES,prior,read,save

MODELS={"early":("f3","a3"),"late":("f6","a6"),"stale":("f3","a6"),"six_history":("both","a6")}


def branch(cohort,i,count):
    root=NEW if cohort=="E187" and count==6 else ARCHIVES[cohort]
    return root/f"case_{i}/after_{count}"


def extract(r):
    cohort,i=r["cohort"],r["case"];src=ARCHIVES[cohort];base=src/"online"
    d=branch(cohort,i,6);res=read(d/"result.json");k=res["switch"];stem=f"{i}_e120_ensemble_frozen_bias"
    t=read(base/"trials"/f"{stem}.json");trace=t["trace"]
    assert k==r["step"]+3 and res["baseline"]=={key:r["baseline"][key] for key in res["baseline"]}
    row={key:r[key] for key in ("case","cohort","body","baseline")}
    row.update(a3=r["switched"],f3={key:r["features"][key] for key in prior.GRIPPER},
               k3=r["step"],k6=k,eligible=res["eligible"],a6=r["baseline"],f6=None)
    post=trace[r["step"]:k]
    row["contact_during_wait"]=any(x["pads"] or any("cube" in pair for pair in x["bad"]) for x in post)
    if not res["eligible"]:return row
    alt=read(d/"trials"/f"{i}_after_6_frozen_bias.json")
    assert trace[:k]==alt["trace"][:k] and t["calibration"]==alt["calibration"]
    with np.load(base/"states"/f"{stem}.npz") as native,np.load(d/"states"/f"{i}_after_6_frozen_bias.npz") as sw:
        np.testing.assert_array_equal(native["states"][:k],sw["states"][:k])
    assert [x["phase"] for x in post]==["descend"]*3 and trace[k]["phase"]=="descend"
    xy=read(src/"cases.json")[i]["xy"]
    row["f6"]=prior.previous.gripper_features(base,stem,k,trace[:k],np.r_[xy,.24])
    row["a6"]=res["switched"]|{key:alt[key] for key in ("grasped","lifted")}
    assert alt["success"]==res["switched"]["success"]
    return row


def labels(r,outcome):
    b,s=r["baseline"],r[outcome]
    return b["success"] and not s["lifted"],s["success"] and not b["success"]


def fits(rows):
    early={(p["cohort"],p["case"]):p for p in read(prior.ROOT/"predictions.json")}
    ids=np.arange(len(rows));arms=np.array([r["body"] for r in rows]);cohorts=np.array([r["cohort"] for r in rows])
    predictions=[{k:r[k] for k in ("cohort","case","body")}|dict(models={}) for r in rows]
    folds=[]
    for name,(features,outcome) in MODELS.items():
        eligible=np.array([name=="early" or r["eligible"] for r in rows])
        windows=["f3","f6"] if features=="both" else [features]
        columns=[f"{w}_{k}" for w in windows for k in prior.GRIPPER]
        x=np.array([[r[w][k] for w in windows for k in prior.GRIPPER] if e else [0.]*len(columns) for e,r in zip(eligible,rows)])
        y,rescue=np.array([labels(r,outcome) for r in rows]).T
        for arm in np.unique(arms):
            train=eligible&(cohorts=="E185")&(arms!=arm);test=ids[eligible&(arms==arm)]
            mean=x[train].mean(0);scale=x[train].std(0);scale[scale<1e-10]=1
            z=(x-mean)/scale;coef=prior.previous.fit_logistic(z[train],y[train].astype(float))
            scores=expit(z@coef[1:]+coef[0]);cut=float(np.quantile(scores[train],.75))
            assert np.any(train&rescue)
            conservative=max(cut,float(np.nextafter(scores[train&rescue].max(),np.inf)))
            assert not np.any((scores>=conservative)&rescue&train)
            folds.append(dict(model=name,excluded=int(arm),train_arms=np.unique(arms[train]).tolist(),
                cases=int(train.sum()),losses=int(y[train].sum()),rescues=int(rescue[train].sum()),
                columns=columns,center=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),
                q75=cut,rescue_cut=conservative))
            for i in test:
                predictions[i]["models"][name]=dict(score=float(scores[i]),q75=cut,rescue_cut=conservative)
                if name=="early":
                    p=early[rows[i]["cohort"],rows[i]["case"]]
                    np.testing.assert_allclose([scores[i],cut],[p["scores"]["gripper"],p["thresholds"]["gripper"]],rtol=0,atol=1e-12)
    save(ROOT/"folds.json",folds);save(ROOT/"predictions.json",predictions)
    return predictions


def summarize(rows,predictions):
    summary={};videos=[]
    for cohort in ARCHIVES:
        pairs=[(r,p) for r,p in zip(rows,predictions) if r["cohort"]==cohort]
        rr,pp=zip(*pairs);arms=np.array([r["body"] for r in rr])
        base=np.array([r["baseline"]["success"] for r in rr])
        earlyloss,earlyres=np.array([labels(r,"a3") for r in rr]).T
        lateloss,lateres=np.array([labels(r,"a6") for r in rr]).T
        contacts=np.array([r["contact_during_wait"] for r in rr]);elig=np.array([r["eligible"] for r in rr])
        out=dict(n=len(rr),arms=len(set(arms)),E120_success=int(base.sum()),eligible_six=int(elig.sum()),
                 contact_during_wait=int(contacts.sum()),early_rescues=int(earlyres.sum()),late_rescues=int(lateres.sum()),
                 retained_early_rescues=int(sum(earlyres&lateres)),new_late_rescues=int(sum(~earlyres&lateres)),
                 lost_early_rescues=int(sum(earlyres&~lateres)),early_losses=int(earlyloss.sum()),late_losses=int(lateloss.sum()),
                 persistent_losses=int(sum(earlyloss&lateloss)),metrics={},policies={})
        for name,(_,outcome) in MODELS.items():
            ok=np.array([name in p["models"] for p in pp])
            s=np.array([p["models"].get(name,{}).get("score",np.nan) for p in pp])
            y,rescue=np.array([labels(r,outcome) for r in rr]).T
            def metric(mask):
                return prior.previous.metrics(y[mask],s[mask])
            per_arm={str(b):metric(ok&(arms==b)) for b in np.unique(arms)}
            aucs=[m["auc"] for m in per_arm.values() if m["auc"] is not None]
            out["metrics"][name]=metric(ok)|dict(per_arm=per_arm,mean_within_arm_auc=float(np.mean(aucs)) if aucs else None,
                loss_vs_rescue_auc=prior.previous.prior.rank(s[y&ok],s[rescue&ok]),both_checkpoints_precontact=metric(ok&elig&~contacts))
            for rule in ("always","q75","rescue_cut"):
                if rule=="always":warn=np.zeros(len(rr),dtype=bool)
                else:warn=np.array([o and score>=p["models"][name][rule] for score,p,o in zip(s,pp,ok)])
                switched=ok&~warn
                successes=np.where(switched,[r[outcome]["success"] for r in rr],base)
                out["policies"][f"{name}_{rule}"]=dict(completions=int(successes.sum()),switches=int(switched.sum()),
                    warnings=int(warn.sum()),caught=int(sum(warn&y)),missed=int(sum(switched&y)),
                    blocked_rescues=int(sum(warn&rescue)),taken_rescues=int(sum(switched&rescue)),
                    original_rescues_realized=int(sum(successes&earlyres)),
                    later_task_losses=int(sum(base&~successes))-int(sum(switched&y)))
        summary[cohort]=out
        def select(mask,title):
            if not np.any(mask):return
            j=int(np.flatnonzero(mask)[0]);r,p=pairs[j]
            existing=next((v for v in videos if v["cohort"]==cohort and v["case"]==r["case"]),None)
            if existing:existing["tags"].append(title);return
            videos.append({k:r[k] for k in ("case","cohort","body","baseline","a3","a6","k3","k6")}|dict(tags=[title],models=p["models"]))
        warn=np.array([p["models"].get("late",{}).get("score",-1)>=p["models"].get("late",{}).get("q75",1) for p in pp])
        for mask,title in ((lateloss&warn,"late warning protects grasp"),(lateloss&~warn,"missed late loss"),
                           (lateres&warn,"late warning blocks rescue"),(lateres&~warn,"late rescue allowed"),
                           (earlyres&~lateres,"rescue lost by waiting"),(~earlyres&lateres,"rescue gained by waiting")):
            select(mask&elig,title)
    save(ROOT/"summary.json",summary);save(ROOT/"video_selection.json",videos)


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(extract,read(prior.ROOT/"rows.json")))
    save(ROOT/"rows.json",rows)
    summarize(rows,fits(rows))


if __name__=="__main__":
    main()
