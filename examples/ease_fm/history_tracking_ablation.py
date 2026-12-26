"""E224 secondary controls for history-dependent blend selection."""
from pathlib import Path

import numpy as np

from . import history_tracking as study

ROOT = study.ROOT


def one_split(x, costs):
    """Fit one mismatch threshold and two constant blend weights on training only."""
    order=np.argsort(x)
    x,costs=x[order],costs[order]
    candidates=[]
    for k in range(24,len(x)-23):
        if x[k-1]==x[k]:continue
        low,high=costs[:k].sum(axis=0),costs[k:].sum(axis=0)
        candidates.append((float(low.min()+high.min()),float((x[k-1]+x[k])/2),int(low.argmin()),int(high.argmin())))
    _,cutoff,left,right=min(candidates)
    return dict(cutoff=cutoff,left=left,right=right)


def prepare():
    rows=[dict(np.load(p)) for p in sorted((ROOT/"train").glob("*.npz"))]
    assert len(rows)==240
    rule=one_split(np.array([r["mismatch"] for r in rows]),np.stack([r["costs"] for r in rows]))
    study.front.save(ROOT/"ablation_lock.json",dict(source=study.front.digest(__file__),rule=rule,
        protocol="Secondary controls, specified without inspecting held costs. Execute the five fixed calibration-only blends on each held case, verify original branch equality. Compare learned choice to threshold/weights fit to mean training RMSE using only the minimum library mismatch (at least 24 fitting episodes per side). Also use the mean cost of the three alternate learned choices from other held bodies of the same family and pose index (or from all other families within pose index), substituting only the chosen weight and preserving the recipient body's measured maps. No held outcome enters these assignments. Per-family bootstrap descriptive."))


def run():
    study.verify()
    spec=study.front.read(ROOT/"ablation_lock.json")
    assert spec["source"]==study.front.digest(__file__)
    bank=study.noise.library()
    rules=study.front.read(study.noise.ROOT/"lock.json")["rules"]
    cases=[c for c in study.front.read(ROOT/"cases.json") if c["split"]=="held"]
    rows=[]
    for case in cases:
        env=study.environment(case)
        for pose in range(3):
            seed=case["seed"]*10+pose
            with np.load(ROOT/"held"/f"{seed}.npz") as data:
                q,p,obs,_,stamp=study.calibrate(env,case,pose,seed)
                assert stamp==str(data["calibration_hash"])
                maps=study.noise.methods(q,obs,bank,[])
                ridge,proto=maps[rules["position/zero"]],maps[rules["position/prototype"]]
                costs=[]
                sensor=np.random.default_rng([seed,72]).normal(0,.0005,(study.STEPS,3))
                for w in study.WEIGHTS:
                    study.calibrate(env,case,pose,seed)
                    cost,_,_=study.track(env,(1-w)*ridge+w*proto,data["target"],sensor,q,obs)
                    costs.append(cost)
                choice=int(data["choice"])
                np.testing.assert_allclose(costs[choice],data["costs"][0],atol=1e-9,rtol=0)
                rule=spec["rule"]
                stump=rule["left"] if float(data["mismatch"])<=rule["cutoff"] else rule["right"]
                rows.append(dict(seed=seed,family=case["family"],pose=pose,choice=choice,costs=costs,
                                 learned=costs[choice],mismatch_only=costs[stump],hindsight_min=min(costs)))
    for r in rows:
        within=[s for s in rows if s["pose"]==r["pose"] and s["family"]==r["family"] and s["seed"]!=r["seed"]]
        across=[s for s in rows if s["pose"]==r["pose"] and s["family"]!=r["family"]]
        assert len(within)==3 and len(across)==44
        r["other_body"]=np.mean([r["costs"][s["choice"]] for s in within])
        r["other_family"]=np.mean([r["costs"][s["choice"]] for s in across])
    families=study.front.read(ROOT/"protocol.json")["groups"]["held"]
    draws=np.random.default_rng(224).integers(12,size=(20000,12))
    results={}
    for name in ("learned","mismatch_only","other_body","other_family","hindsight_min"):
        d=np.array([np.mean([r[name]-r["learned"] for r in rows if r["family"]==f]) for f in families])
        results[name]=dict(mm=np.mean([r[name] for r in rows]),gain_of_learned_mm=d.mean(),
                           interval_mm=np.percentile(d[draws].mean(axis=1),[2.5,97.5]).tolist())
    study.front.save(ROOT/"ablation.json",dict(metrics=results,per_episode=rows))
    print(results,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1]=="lock":prepare()
    else:run()
