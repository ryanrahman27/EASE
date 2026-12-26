"""Compute paired E233 estimates and uncertainty for fixed arm designs."""
import numpy as np
from scipy.stats import beta
from . import efficient_ik_test as test

study,ROOT = test.study,test.ROOT


def score(case,sel):
    path = ROOT/"trials"/f"{case['seed']}.npz"
    with np.load(path) as z:
        p = dict(z)
    assert case["path_hash"]==study.prev.base.exp.track.checksum(p["target"])
    n = study.prev.ARMS[case["arm"]][0]
    entries = {}
    for k in p:
        if not k.endswith("_command"):
            continue
        name = k[:-8]
        q = np.vstack([p["cal_state"][-1,:n],p[name+"_state"][:,:n]])
        assert np.max(np.abs(p[k]-q[:-1]))<.04000001
        travel = float(np.abs(np.diff(q,axis=0)).sum())
        assert abs(travel-p[name+"_travel"])<1e-9
        error = np.linalg.norm(p[name+"_xyz"]-p["target"],axis=1)*1000
        assert len(error)==120 and np.isfinite(error).all()
        rmse = float(np.sqrt(np.mean(error**2)))
        entries[name] = dict(rmse_mm=rmse,passed=rmse<=10,travel_rad=travel,absolute_mm=error.tolist())
    conditions = {key:entries[key+"_"+str(v["main"])] for key,v in sel.items()}
    conditions["same_servo"] = entries["short_"+str(sel["memory"]["main"])]
    for name in ("exact","legacy"):
        if name in entries:
            conditions[name] = entries[name]
    travel = np.linalg.norm(np.diff(p["cal_path"],axis=0),axis=1).sum()*1000
    return dict(arm=case["arm"],seed=case["seed"],pose=case["pose"],probe_mm=float(travel),
                response=study.response(p,n).tolist(),conditions=conditions,points=entries,
                sha256=test.digest(path))


def stats(rows,sel,rng):
    n = len(rows)
    arms = sorted({r["arm"] for r in rows})
    groups = [np.array([i for i,r in enumerate(rows) if r["arm"]==a]) for a in arms]
    draws = np.column_stack([rng.choice(idx,size=(20000,len(idx))) for idx in groups])
    def estimate(z):
        return dict(mean=float(z.mean()),ci95=np.percentile(z[draws].mean(axis=1),[2.5,97.5]).tolist())
    def arr(k):
        return np.array([[r["conditions"][k][metric] for metric in ("rmse_mm","travel_rad","passed")] for r in rows])
    values = {k:arr(k) for k in rows[0]["conditions"]}
    summaries,contrasts,curves = {},{},{}
    for key,z in values.items():
        summaries[key] = dict(rmse_mm=float(z[:,0].mean()),travel_rad=float(z[:,1].mean()),passes=int(z[:,2].sum()))
        if key=="memory":
            continue
        mem = values["memory"]
        diff = mem-z
        ratios = 100*(1-mem[:,1][draws].mean(axis=1)/z[:,1][draws].mean(axis=1))
        lost = diff[:,2]<0
        # A conservative lower confidence limit for paired pass change.
        # Each arm's loss probability has an exact Bonferroni upper bound.
        upper = []
        for idx in groups:
            k = int(lost[idx].sum())
            upper.append(1. if k==len(idx) else float(beta.ppf(1-.025/len(groups),k+1,len(idx)-k)))
        contrasts[key] = dict(error_mm=estimate(diff[:,0]),travel_rad=estimate(diff[:,1]),
            saving_pct=dict(mean=float(100*(1-mem[:,1].mean()/z[:,1].mean())),ci95=np.percentile(ratios,[2.5,97.5]).tolist()),
            pass_pp=estimate(diff[:,2]*100),conservative_pass_lower_pp=float(-100*np.mean(upper)),
            lost=[r["seed"] for r,flag in zip(rows,lost) if flag],
            rescued=[r["seed"] for r,flag in zip(rows,diff[:,2]>0) if flag])
    for name,v in sel.items():
        pts = []
        for w,i in zip(test.WEIGHTS,v["points"]):
            data = [row["points"][f"{name}_{i}"] for row in rows]
            pts.append(dict(weight=w,index=i,rmse_mm=float(np.mean([z["rmse_mm"] for z in data])),
                            travel_rad=float(np.mean([z["travel_rad"] for z in data])),
                            passes=sum(z["passed"] for z in data)))
        curves[name] = pts
    return dict(n=n,probe_mm=float(np.mean([r["probe_mm"] for r in rows])),methods=summaries,
                memory_vs=contrasts,curves=curves)


def main():
    test.verify()
    sel = test.read(ROOT/"selection.json")
    rows = [score(c,sel) for c in test.read(ROOT/"cases.json")]
    assert len(rows)==len({r["seed"] for r in rows})==256
    rng = np.random.default_rng(233)
    results = {}
    for name,arms in [("external",study.EXTERNAL),("familiar",study.FAMILIAR)]+[(a,[a]) for a in test.ARMS]:
        subset = [r for r in rows if r["arm"] in arms]
        results[name] = stats(subset,sel,rng)
        print(name,results[name]["methods"],flush=True)
    test.save(ROOT/"results.json",results)
    test.save(ROOT/"per_episode.json",rows)


if __name__=="__main__":
    main()
