"""E192: predict future cube pushes from the shared, pre-switch approach."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import candidate_action_audit as prior
from .candidate_action_audit import read, save, digest

ROOT=Path("outputs/ease_precontact_push_v1")
ARCHIVES={"E185":prior.BASE,"E187":Path("outputs/ease_same_arm_switch_v1")}
XYZ=list("xyz")
POSE=["offset_"+c for c in XYZ]+["gap_xy","gap_across","gap_along","tilt"]
MOTION=["velocity_"+c for c in XYZ]+["last_velocity_"+c for c in XYZ]+[
    "speed_xy","closing_speed_xy","velocity_across","velocity_along","projected_gap_xy","projected_across","projected_along"]
MODELS={"prior_history":prior.HISTORY,"prior_actions":prior.MODELS["history_actions"],
        "position":POSE,"position_motion":POSE+MOTION}
ENDPOINTS=("analytical_push","added_push")


def protocol():
    return dict(experiment="E192",hypothesis="Signed gripper displacement from the commanded pick pose and measured descent velocity predict a future pre-close cube push after switching.",
        cohorts={"E185":"leave one fitting arm out of all fitting and scaling","E187":"later enriched placements on three fitting arms, scored by their same E185 arm-excluded models; no E187 row enters fitting"},
        decision="After three executed descent commands, before the fourth. Require no earlier observed pad/cube contact or other robot/cube contact and pre-switch sampled drift <=1e-6 mm. Contact is accumulated over all 20 physics ticks per command. Exclusion is for evaluation only.",
        endpoints=["analytical pre-close XY drift >1 mm","analytical drift >1 mm with paired E120 drift <=1 mm"],
        units="Reported outcome peak uses archived 40 ms command endpoints before close. Position in mm, velocity in mm/s from the last three completed commands over 120 ms; final velocity over 40 ms. Goal is the original commanded grasp center. Gripper yaw frame recovered from pre-switch tool pose. Project constant mean velocity toward goal height for at most 160 ms.",
        models=MODELS,fit="Train each feature set independently for each endpoint with unweighted logistic regression, C=0.1, standardized on the other E185 bodies. Include training event-rate comparator. No hyperparameter search.",
        gate="Illustrative operating point for primary position-motion model: flag scores at or above the 75th percentile of training scores. Stay with E120 on flagged cases, otherwise switch. Count actual paired outcomes.",
        uncertainty="Within-body AUROC averages eligible arms equally. Paired 95% bootstrap intervals for primary AUROC differences on E185 resample whole test bodies with replacement, condition on fitted out-of-fold predictions. E187 reports individual arms.",
        videos="Per cohort, select the lowest-ID available case in each risk classification cell for the primary endpoint and additional cases if needed to show a rescue and a lost success. Video examples are outcome-selected.")


def extract(args):
    cohort,i,task=args
    base=ARCHIVES[cohort]
    old=(prior.OUT if cohort=="E185" else base)/"rows"/f"{i}.json"
    ref=read(old)
    branch=base/f"case_{i}/after_3"
    pair=read(branch/"result.json")
    key=dict(cohort=cohort,case=i,body=task["arm"]["seed"],family=task["arm"]["family"])
    assert not task["validation"] and pair["body"]==key["body"]
    if not pair["eligible"]:
        return key|dict(exclude="ineligible")
    k=pair["switch"]; stem=f"{i}_e120_ensemble_frozen_bias"
    online=base/"online"
    t=read(online/"trials"/f"{stem}.json")
    s=read(branch/"trials"/f"{i}_after_3_frozen_bias.json")
    tr=t["trace"][:k]
    assert tr==s["trace"][:k] and t["calibration"]==s["calibration"]
    assert [r["phase"] for r in tr[-4:]]==["approach","descend","descend","descend"]
    if any(r["pads"] or any("cube" in p for p in r["bad"]) for r in tr) or pair["pre_peak_mm"]>1e-6:
        return key|dict(exclude="prior contact or drift")
    goal=np.r_[task["xy"],.24]
    features=ref["features"]|gripper_features(online,stem,k,tr,goal)
    np.testing.assert_allclose([features["gap_xy"],-features["offset_z"]],[features[x] for x in prior.STATE],atol=1e-8)
    for trial,which in ((t,"baseline"),(s,"switched")):
        end=next(j for j,r in enumerate(trial["trace"]) if r["phase"]=="close")
        peak=np.max(np.linalg.norm(np.array([r["object"][:2] for r in trial["trace"][k:end]])-goal[:2],axis=1))*1000
        np.testing.assert_allclose(peak,pair[which]["peak_mm"],atol=1e-6,rtol=0)
        assert pair[which]==ref[which] and pair[which]["success"]==trial["success"]
    a=pair["switched"]["peak_mm"]>1
    return key|dict(step=k,features=features,baseline=pair["baseline"],switched=pair["switched"],
                    analytical_push=a,added_push=a and pair["baseline"]["peak_mm"]<=1)


def gripper_features(online,stem,k,tr,goal):
    # No measured object coordinate enters any predictor.
    p=np.array([r["position"] for r in tr[-4:]])
    delta=(p[-1]-goal)*1000
    v=(p[-1]-p[0])*1000/.12
    last=(p[-1]-p[-2])*1000/.04
    model=mujoco.MjModel.from_xml_path(str(online/"states"/f"{stem}.xml"))
    data=mujoco.MjData(model)
    with np.load(online/"states"/f"{stem}.npz") as pack:
        state=pack["states"][k-1]
    data.qpos[:]=state[:model.nq]
    mujoco.mj_kinematics(model,data)
    site=model.site("grasp_center").id
    np.testing.assert_allclose(data.site_xpos[site],p[-1],rtol=0,atol=1e-12)
    across=data.site_xmat[site].reshape(3,3)[:2,1].copy()
    across/=np.linalg.norm(across)
    along=np.array([across[1],-across[0]])
    gap=np.linalg.norm(delta[:2])
    projected=delta[:2]+v[:2]*(np.clip(-delta[2]/v[2],0,.16) if v[2]<-1e-8 else 0.)
    vals=[*delta,gap,delta[:2]@across,delta[:2]@along,tr[-1]["rotation_error"],*v,*last,
          np.linalg.norm(v[:2]),-delta[:2]@v[:2]/max(gap,1e-8),v[:2]@across,v[:2]@along,
          np.linalg.norm(projected),projected@across,projected@along]
    return dict(zip(POSE+MOTION,vals,strict=True))


def data():
    for sub in ("source","videos"):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    for path,h in (read(ARCHIVES["E187"]/"locked.json")|read(ARCHIVES["E187"]/"protocol.json")["weights"]).items():
        assert digest(Path(path))==h
    save(ROOT/"protocol.json",protocol())
    jobs=[(cohort,i,t) for cohort,base in ARCHIVES.items() for i,t in enumerate(read(base/"cases.json"))]
    with ThreadPoolExecutor(max_workers=6) as pool:
        all_rows=list(pool.map(extract,jobs))
    save(ROOT/"excluded.json",[r for r in all_rows if "exclude" in r])
    save(ROOT/"rows.json",[r for r in all_rows if "exclude" not in r])


def metrics(y,s):
    ap=sum(np.sum(y & (s==v))*y[s>=v].mean() for v in np.unique(s[y]))/y.sum() if y.any() else None
    return dict(n=len(y),events=int(y.sum()),auc=prior.rank(s[y],s[~y]),ap=ap,brier=float(np.mean((y-s)**2)))


def fit_logistic(z,y):
    def objective(coef):
        logits=z@coef[1:]+coef[0]
        residual=expit(logits)-y
        penalty=10.*coef[1:]
        return (np.sum(np.logaddexp(0.,logits)-y*logits)+.5*penalty@coef[1:],
                np.r_[residual.sum(),z.T@residual+penalty])
    sol=minimize(objective,np.zeros(z.shape[1]+1),jac=True,method="L-BFGS-B",options=dict(ftol=1e-13,maxiter=1000))
    assert sol.success
    return sol.x


def policy(rows,choices):
    selected=[r["switched"] if choose else r["baseline"] for r,choose in zip(rows,choices)]
    return dict(switches=int(sum(choices)),success=sum(z["success"] for z in selected),
                pushes=sum(z["peak_mm"]>1 for z in selected),collisions=sum(z["collision"] for z in selected),
                added_pushes=sum(z["peak_mm"]>1>=r["baseline"]["peak_mm"] for r,z in zip(rows,selected)),
                gained_success=sum(z["success"] and not r["baseline"]["success"] for r,z in zip(rows,selected)),
                lost_success=sum(r["baseline"]["success"] and not z["success"] for r,z in zip(rows,selected)))


def evaluate():
    rows=read(ROOT/"rows.json")
    pred=[dict(cohort=r["cohort"],case=r["case"],body=r["body"],scores={},thresholds={}) for r in rows]
    ids=np.arange(len(rows)); bodies=np.array([r["body"] for r in rows]); groups=np.array([r["cohort"] for r in rows])
    folds=[]
    for body in np.unique(bodies):
        train=ids[(bodies!=body)&(groups=="E185")]; test=ids[bodies==body]
        for target in ENDPOINTS:
            y=np.array([rows[i][target] for i in train],int)
            for i in test:
                pred[i]["scores"][target]={"event_rate":float(y.mean())}
                pred[i]["thresholds"][target]={}
            for name,cols in MODELS.items():
                x=np.array([[r["features"][c] for c in cols] for r in rows])
                mean=x[train].mean(0);scale=x[train].std(0);scale[scale<1e-10]=1
                z=(x-mean)/scale
                coef=fit_logistic(z[train],y)
                threshold=float(np.quantile(expit(z[train]@coef[1:]+coef[0]),.75))
                scores=expit(z[test]@coef[1:]+coef[0])
                folds.append(dict(excluded_body=int(body),train_bodies=sorted(set(map(int,bodies[train]))),target=target,
                    model=name,columns=cols,n_train=len(train),mean=mean.tolist(),scale=scale.tolist(),
                    coefficients=coef[1:].tolist(),intercept=float(coef[0]),threshold=threshold))
                for i,score in zip(test,scores):
                    pred[i]["scores"][target][name]=float(score);pred[i]["thresholds"][target][name]=threshold
    save(ROOT/"predictions.json",pred);save(ROOT/"folds.json",folds)
    report={};videos=[]
    for cohort in ARCHIVES:
        idx=ids[groups==cohort];arms=bodies[idx];subset=[rows[i] for i in idx]; scores={}
        for target in ENDPOINTS:
            y=np.array([r[target] for r in subset])
            scores[target]={}
            for model in ["event_rate",*MODELS]:
                s=np.array([pred[i]["scores"][target][model] for i in idx])
                v=metrics(y,s)
                per_arm={str(b):metrics(y[arms==b],s[arms==b]) for b in np.unique(arms)}
                aucs=[z["auc"] for z in per_arm.values() if z["auc"] is not None]
                scores[target][model]=v|dict(per_arm=per_arm,within_arm_auc=float(np.mean(aucs)) if aucs else None)
        name="position_motion";target="analytical_push"
        warn=np.array([pred[i]["scores"][target][name]>=pred[i]["thresholds"][target][name] for i in idx])
        y=np.array([r[target] for r in subset])
        def pick(mask,tag):
            if mask.any():
                i=idx[np.flatnonzero(mask)[0]];r=rows[i]
                found=next((v for v in videos if v["cohort"]==cohort and v["case"]==r["case"]),None)
                if found:found["tags"].append(tag)
                else:videos.append(dict(cohort=cohort,case=r["case"],body=r["body"],tags=[tag],
                     risk=pred[i]["scores"][target][name],threshold=pred[i]["thresholds"][target][name],
                     actual_push=r[target],baseline=r["baseline"],switched=r["switched"]))
        confusion={}
        for flag,actual,tag in [(1,1,"correct warning"),(0,1,"missed push"),(1,0,"false alarm"),(0,0,"correct low risk")]:
            mask=(warn==flag)&(y==actual);confusion[tag]=int(mask.sum());pick(mask,tag)
        for a,b,tag in [(False,True,"switch rescues task"),(True,False,"switch loses task")]:
            pick(np.array([r["baseline"]["success"]==a and r["switched"]["success"]==b for r in subset]),tag)
        report[cohort]=dict(arms=len(set(arms)),scores=scores,confusion=confusion,
            policies={"E120":policy(subset,[False]*len(subset)),"always":policy(subset,[True]*len(subset)),"risk_veto":policy(subset,~warn)})
    save(ROOT/"summary.json",report);save(ROOT/"video_selection.json",videos)


if __name__=="__main__":
    if sys.argv[1]=="extract":data()
    elif sys.argv[1]=="evaluate":evaluate()
