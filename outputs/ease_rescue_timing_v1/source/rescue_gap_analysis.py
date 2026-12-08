"""Audit the exploratory scalar gap rule and its locked fresh-placement test."""
from pathlib import Path
import numpy as np
from scipy.special import expit

from .rescue_timing import ROOT,previous,read,save,digest
from .rescue_timing_fresh import FRESH


def results(rows,scores,early_choice):
    labels=np.array([r["timing"] for r in rows]);arm=np.array([r["body"] for r in rows])
    early,late=labels=="early_only",labels=="late_only";chosen=early|late
    b,e,l=np.array([[r[k]["success"] for k in ("baseline","a3","a6")] for r in rows]).T
    success=np.where(early_choice,e,l);rank=previous.prior.previous.prior.rank
    per={}
    for a in np.unique(arm):
        same=arm==a
        per[str(a)]=dict(early=int(sum(early&same)),late=int(sum(late&same)),correct_early=int(sum(same&early&early_choice)),
                         correct_late=int(sum(same&late&~early_choice)),auc=rank(scores[early&same],scores[late&same]))
    eligible=[r["auc"] for r in per.values() if r["auc"] is not None]
    return dict(n=len(rows),exclusive=int(chosen.sum()),early_only=int(early.sum()),late_only=int(late.sum()),per_arm=per,
        auc=rank(scores[early],scores[late]),within_arm_auc=float(np.mean(eligible)) if eligible else None,
        correct_early=int(sum(early&early_choice)),correct_late=int(sum(late&~early_choice)),chose_early=int(early_choice.sum()),
        completions=int(success.sum()),E120=int(b.sum()),fixed_early=int(e.sum()),fixed_late=int(l.sum()),
        task_gains=int(sum(~b&success)),task_losses=int(sum(b&~success)))


def main():
    for p,h in read(FRESH/"locked.json").items():assert digest(Path(p))==h
    splits=read(FRESH/"gap_folds.json")
    folds={f["excluded_arm"]:f for f in read(ROOT/"folds.json") if f["model"]=="gripper"}
    tasks=read(FRESH/"cases.json");fresh=[];excluded=[];clips=[]
    for i,t in enumerate(tasks):
        online=FRESH/"online";name=f"{i}_e120_ensemble_frozen_bias"
        native=read(online/"trials"/f"{name}.json")
        branches=[FRESH/f"case_{i}/after_{j}" for j in (3,6)]
        e,l=[read(d/"result.json") for d in branches]
        k=e["switch"];prefix=native["trace"][:k]
        if not e["eligible"] or e["pre_peak_mm"]>1e-6 or any(s["pads"] or any("cube" in pair for pair in s["bad"]) for s in prefix):
            excluded.append(dict(case=i,body=t["arm"]["seed"],reason="outside initial contact-free decision population",baseline=e["baseline"]))
            continue
        assert l["switch"]==k+3 and e["baseline"]==l["baseline"]
        assert [z["phase"] for z in prefix[-4:]]==["approach","descend","descend","descend"]
        with np.load(online/"states"/f"{name}.npz") as pack:states=pack["states"]
        base=e["baseline"]|{key:native[key] for key in ("grasped","lifted")}
        alts=[]
        for j,d,res in zip((3,6),branches,(e,l)):
            if not res["eligible"]:
                alts.append(base);continue
            stem=f"{i}_after_{j}_frozen_bias";tr=read(d/"trials"/f"{stem}.json");end=res["switch"]
            assert tr["calibration"]==native["calibration"] and tr["trace"][:end]==native["trace"][:end]
            with np.load(d/"states"/f"{stem}.npz") as pack:np.testing.assert_array_equal(states[:end],pack["states"][:end])
            alts.append(res["switched"]|{key:tr[key] for key in ("grasped","lifted")})
        g=previous.prior.previous.gripper_features(online,name,k,prefix,np.r_[t["xy"],.24])
        arm=t["arm"]["seed"];f=folds[arm];z=(np.array([g[col] for col in f["columns"]])-f["mean"])/f["scale"]
        logit=float(expit(z@f["coef"][1:]+f["coef"][0]))
        b,early,late=base["success"],alts[0]["success"],alts[1]["success"]
        timing="early_only" if not b and early and not late else "late_only" if not b and late and not early else "other"
        r=dict(cohort="Fresh",case=i,body=arm,baseline=base,a3=alts[0],a6=alts[1],eligible_six=l["eligible"],
            timing=timing,k3=k,k6=l["switch"],features=g,scores=dict(gripper=logit),gap_cut_mm=splits[str(arm)]["early_cut_mm"])
        fresh.append(r)
        if timing!="other" and l["eligible"]:
            pick="early" if g["gap_xy"]>=r["gap_cut_mm"] else "late"
            clips.append(r|dict(picked=pick,correct=timing==pick+"_only",
                tags=[f"Only {timing.split('_')[0]} rescues  |  Gap rule picked {pick}"]))
    save(FRESH/"analysis_rows.json",fresh);save(FRESH/"excluded.json",excluded);save(FRESH/"exclusive_rescues.json",clips)
    archive=read(ROOT/"rows.json");summary={}
    for c in ("E185","E187","Fresh"):
        rows=fresh if c=="Fresh" else [r for r in archive if r["cohort"]==c]
        gaps=np.array([r["features"]["gap_xy"] for r in rows]);cuts=np.array([splits[str(r["body"])]["early_cut_mm"] for r in rows])
        summary[c]={"gap":results(rows,gaps,gaps>=cuts)}
        if c=="Fresh":
            s=np.array([r["scores"]["gripper"] for r in rows]);summary[c]["gripper"]=results(rows,s,s>=.5)
        summary[c]["gap_medians"]={g:float(np.median([r["features"]["gap_xy"] for r in rows if r["timing"]==g]))
            for g in ("early_only","late_only") if any(r["timing"]==g for r in rows)}
    save(ROOT/"gap_comparison.json",summary)


if __name__=="__main__":main()
