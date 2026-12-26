"""E197. Predict matched switch advantages from calibration on held-out fitting arms."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from three_way_switch import ACTIONS, FEATURES, MARGIN, PENALTY, SOURCE, read, save, summarize

ROOT = Path("outputs/ease_calibration_switch_prediction_v1")
ARCHIVES = {"E185": Path("outputs/ease_push_cohort_v1"),
            "E187": Path("outputs/ease_same_arm_switch_v1"), "Fresh": SOURCE / "fresh"}
COMMAND = [f"command_{j}_{s}" for s in ("mean", "rms") for j in range(6)]
RESPONSE = [f"mm_per_rad_joint{j}_{c}" for j in range(6) for c in "xyz"] + [
    f"{stat}_{c}_mm" for stat in ("drift", "residual_rms") for c in "xyz"]
MODELS = {"calibration": RESPONSE, "commands_only": COMMAND, "descent_only": list(FEATURES),
          "calibration_and_descent": RESPONSE + list(FEATURES)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_features(records):
    u = np.asarray([s["command"] for s in records])
    p = np.asarray([s["position"] for s in records])
    assert u.shape == (32,6) and p.shape == (32,3)
    d = np.diff(p, axis=0)*1000
    u = u[1:]  # Position after command zero is the first measured reference.
    uc = u - u.mean(axis=0)
    gain = np.linalg.solve(uc.T@uc + 1e-5*np.eye(6), uc.T@(d-d.mean(axis=0)))
    drift = d.mean(axis=0) - u.mean(axis=0)@gain
    residual = d - u@gain - drift
    resp = np.r_[gain.ravel(), drift, np.sqrt(np.mean(residual**2,axis=0))]
    cmds = np.r_[u.mean(axis=0), np.sqrt(np.mean(u**2,axis=0))]
    assert np.isfinite(resp).all() and np.isfinite(cmds).all()
    return dict(zip(RESPONSE+COMMAND, np.r_[resp,cmds]))


def metrics(rows):
    out = summarize(rows)
    arm_groups = {arm:[r for r in rows if r["arm"]==arm] for arm in sorted({r["arm"] for r in rows})}
    out["timing"] = {}
    for a in ACTIONS[1:]:
        arm_stats = []
        for arm, group in arm_groups.items():
            obs = np.mean([int(r[a])-int(r["baseline"]) for r in group])
            estimate = np.mean([r[a+"_gain"] for r in group])
            arm_stats.append((obs,estimate))
        observed, predicted = np.asarray(arm_stats).T
        discordant = [r for r in rows if r[a]!=r["baseline"]]
        y = [r[a] for r in discordant]
        scores = [r[a+"_gain"] for r in discordant]
        eligible = observed!=0
        out["timing"][a] = dict(arms=len(arm_groups), non_tie_arms=int(eligible.sum()),
                arm_sign_correct=int(((np.sign(observed)==np.sign(predicted))&eligible).sum()),
                arm_rank_correlation=float(spearmanr(observed,predicted).statistic)
                if np.ptp(observed)>0 and np.ptp(predicted)>0 else None,
                discordant=len(y),rescues=sum(y),losses=len(y)-sum(y),
                paired_auc=float(roc_auc_score(y,scores)) if len(set(y))==2 else None)
    return out


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    paths = [SOURCE/"rows.json", SOURCE/"fresh/analysis_rows.json"]
    frozen = read(Path("outputs/ease_delayed_grasp_switch_v1/protocol.json"))["frozen"]
    assert all(digest(Path(p))==h for p,h in frozen.items())
    save(ROOT/"protocol.json", dict(experiment="E197",design="Retrospective matched fitting-arm evaluation",
         primary="Calibration-only policy, paired full task completions, gains and losses versus E120 in each cohort. E185 uses all 16 held-arm folds.",
         secondary="Rank arm-average early and late gains separately; AUROC distinguishes rescues from losses among discordant pairs only.",
         cohorts="Train only E185, remove the entire evaluation arm for every model and scaler. E187 and E195 reuse three studied fitting arms. No threshold selection on evaluation.",
         primary_inputs=RESPONSE,controls=MODELS, calibration_fit="31 aligned command/delta-position pairs. Centered linear least squares with diagonal penalty 1e-5; output mm response per radian, intercept and RMS residual per axis.",
         rule="Ridge regression on each switch's success minus E120 success. Switch at 3 or 6 if estimated gain exceeds margin; ties favor 3. Both choices fixed before approach for calibration-only. Apply only to originally eligible placements.",
         penalty=PENALTY,margin=MARGIN,inputs={str(p):digest(p) for p in paths},frozen=frozen))
    rows = read(paths[0])+read(paths[1])
    folds, preds, measures = [], [], []
    for r in rows:
        case = r["case"]
        base = ARCHIVES[r["cohort"]]/"online"/"trials"/f"{case}_e120_ensemble_frozen_bias.json"
        trial = read(base)
        assert trial["case"]==case and trial["body"]==r["body"] and trial["success"]==r["baseline"]["success"]
        c = trial["calibration"]
        for step, action in ((3,"a3"),(6,"a6")):
            prefix = ARCHIVES[r["cohort"]]
            if step==6 and r["cohort"]=="E187":
                prefix=Path("outputs/ease_delayed_grasp_switch_v1/E187")
            branch=prefix/f"case_{case}/after_{step}/trials"/f"{case}_after_{step}_frozen_bias.json"
            if branch.exists():
                alt=read(branch)
                assert c==alt["calibration"] and alt["success"]==r[action]["success"]
            else:
                result=read(branch.parents[1]/"result.json")
                assert not result["eligible"] and r[action]["success"]==trial["success"]
        values=calibration_features(c)
        measures.append(dict(cohort=r["cohort"], case=case, arm=r["body"],features=values,
                  calibration_sha256=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()))
        r["features"].update(values)
    save(ROOT/"measurements.json", measures)
    ids=np.arange(len(rows))
    arms=np.array([r["body"] for r in rows])
    cohorts=np.array([r["cohort"] for r in rows])
    y=np.array([[int(r[a]["success"])-int(r["baseline"]["success"]) for a in ACTIONS[1:]] for r in rows])
    for name, columns in MODELS.items():
        x=np.array([[r["features"][k] for k in columns] for r in rows])
        for arm in sorted(set(arms)):
            train=(cohorts=="E185")&(arms!=arm)
            test=ids[arms==arm]
            scaler=StandardScaler().fit(x[train])
            model=Ridge(alpha=PENALTY).fit(scaler.transform(x[train]),y[train])
            folds.append(dict(model=name,held_arm=int(arm),train_arms=np.unique(arms[train]).tolist(),
                training_rows=int(sum(train)),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                coefficients=model.coef_.tolist(),intercept=model.intercept_.tolist()))
            for i,scores in zip(test,model.predict(scaler.transform(x[test]))):
                r=rows[i]
                choice=ACTIONS[1+int(np.argmax(scores))] if max(scores)>MARGIN else "baseline"
                preds.append(dict(model=name, cohort=r["cohort"],arm=int(arm),case=r["case"],
                      a3_gain=scores[0],a6_gain=scores[1],choice=choice,chosen_success=r[choice]["success"],
                      **{a:r[a]["success"] for a in ACTIONS}))
    lookup={(r["cohort"],r["case"]):r for r in read(Path("outputs/ease_three_way_switch_v1/predictions.json"))}
    history=[r for r in preds if r["model"]=="descent_only"]
    assert len(history)==len(rows)==len(lookup)==728
    for r in history:
        old=lookup[r["cohort"],r["case"]]
        assert r["choice"]==old["choice"]
        np.testing.assert_allclose([r["a3_gain"],r["a6_gain"]],[old["a3_gain"],old["a6_gain"]],atol=1e-12,rtol=0)
    save(ROOT/"predictions.json",preds)
    save(ROOT/"folds.json",folds)
    summary={}
    for name in MODELS:
        summary[name]={}
        for cohort in ARCHIVES:
            rr=[r for r in preds if r["model"]==name and r["cohort"]==cohort]
            summary[name][cohort]=dict(overall=metrics(rr),by_arm={arm:metrics([r for r in rr if r["arm"]==arm])
                for arm in sorted({r["arm"] for r in rr})})
            m=summary[name][cohort]["overall"]
            print(name,cohort,m["completed"],m["gains"],m["losses"],m["choices"])
    save(ROOT/"summary.json",summary)
    within={}
    for name, cohorts in summary.items():
        within[name]={}
        for cohort, data in cohorts.items():
            by_timing={}
            for timing in ACTIONS[1:]:
                values=[]
                for arm, arm_data in data["by_arm"].items():
                    stats=arm_data["timing"][timing]
                    pairs=stats["rescues"]*stats["losses"]
                    if pairs:
                        values.append((arm,pairs,stats["paired_auc"]))
                by_timing[timing]=dict(arms_with_both=len(values),by_arm=values,
                    mean_within_arm_auc=np.mean([v for _,_,v in values]) if values else None)
            within[name][cohort]=by_timing
    save(ROOT/"within_arm.json",within)


if __name__=="__main__":
    main()

