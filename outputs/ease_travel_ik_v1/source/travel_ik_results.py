"""E232 paired analysis and travel-match verification."""
import sys
import numpy as np

from . import travel_ik as study

ROOT = study.ROOT/"accuracy_first" if "accuracy_first" in sys.argv else study.ROOT


def score(c):
    path = ROOT/"trials"/f"{c['seed']}.npz"
    with np.load(path) as z:
        p = dict(z)
    assert study.prev.base.exp.track.checksum(p["target"])==c["path_hash"]
    n = study.prev.ARMS[c["arm"]][0]
    travel = np.linalg.norm(np.diff(p["cal_path"],axis=0),axis=1).sum()*1000
    audit = dict(seed=c["seed"],arm=c["arm"],sha256=study.digest(path),probe_mm=float(travel))
    out = []
    for s in study.SCENARIOS:
        goal = float(p[s+"_goal"])
        key = str(p[s+"_method"])
        steps = p[s+"_schedule"]
        lo,hi = 0.,.04
        cap = .04
        best = float(p[f"frozen_{s}_{key}_travel"])
        for limit,distance in steps:
            assert limit==(lo+hi)/2 and abs(best/goal-1)>study.TOL
            if abs(distance-goal)<abs(best-goal):
                best,cap = distance,limit
            if distance>goal:
                hi = limit
            else:
                lo = limit
        assert float(p[f"matched_{s}_{key}_cap"])==cap and float(p[f"matched_{s}_{key}_travel"])==best
        for mode in ("matched","frozen"):
            cond = {}
            for k in study.METHODS:
                prefix = f"{mode}_{s}_{k}_"
                q = np.vstack([p["cal_state"][-1,:n],p[prefix+"state"][:,:n]])
                cost = float(np.abs(np.diff(q,axis=0)).sum())
                assert np.isclose(cost,float(p[prefix+"travel"]),rtol=0,atol=1e-12)
                assert np.max(np.abs(p[prefix+"command"]-q[:-1]))<=p[prefix+"cap"]+1e-10
                errors = 1000*np.linalg.norm(p[prefix+"xyz"]-p["target"],axis=1)
                assert len(errors)==120 and np.isfinite(errors).all()
                rmse = float(np.sqrt(np.mean(errors**2)))
                cond[k] = dict(rmse_mm=rmse,passed=rmse<=10,travel_rad=cost,cap=float(p[prefix+"cap"]),
                               absolute_mm=errors.tolist())
                if k!=key or mode=="frozen":
                    assert p[prefix+"cap"]==.04
            assert cond[next(k for k in study.METHODS if k!=key)]["travel_rad"]==goal
            delta = abs(cond["adaptive"]["travel_rad"]-cond["measured"]["travel_rad"])/goal
            out.append(dict(seed=c["seed"],arm=c["arm"],pose=c["pose"],mode=mode,scenario=s,
                            travel_difference=delta,steps=len(steps) if mode=="matched" else 0,
                            conditions=cond))
    return out,audit


def stats(rows,draws):
    def pairs(field):
        return np.array([[float(r["conditions"][k][field]) for k in study.METHODS] for r in rows])
    def summarize(z):
        diff = (z[:,0]-z[:,1]).reshape(len(draws),-1)
        samples = np.mean([v[index].mean(axis=1) for v,index in zip(diff,draws)],axis=0)
        return dict(means=z.mean(axis=0).tolist(),delta=float(diff.mean()),
                    ci95=np.percentile(samples,[2.5,97.5]).tolist())
    err = pairs("rmse_mm")
    cost = pairs("travel_rad")
    success = pairs("passed").astype(int)
    gap = np.array([r["travel_difference"] for r in rows])
    flags = 2*success[:,0]+success[:,1]
    return dict(n=len(rows),error=summarize(err),travel=summarize(cost),pass_rate=summarize(success),
                passes=success.sum(axis=0).tolist(),lower_adaptive=int((err[:,0]<err[:,1]).sum()),
                outcomes=dict(zip(("neither","measured_only","adaptive_only","both"),
                                  np.bincount(flags,minlength=4).tolist())),
                mean_abs_mismatch_pct=float(100*gap.mean()),max_mismatch_pct=float(100*gap.max()),
                within_tolerance=int((gap<=study.TOL).sum()),bisections=sum(r["steps"] for r in rows),
                caps_reduced=(pairs("cap")<.04).sum(axis=0).tolist())


def main():
    study.verify(True)
    for p,h in study.read(ROOT/"selection_lock.json").items():
        assert study.digest(p)==h
    rows,audit = [],[]
    for arm in study.prev.ARMS:
        group = study.cohort(arm,"test")
        assert [c["pose"] for c in group]==list(range(32))
        for c in group:
            results,check = score(c)
            rows.extend(results)
            audit.append(check)
    study.save(ROOT/"per_episode.json",rows)
    study.save(ROOT/"audit.json",audit)
    draws = np.random.default_rng(232).integers(32,size=(4,20000,32))
    out = dict(order=study.METHODS,mean_probe_mm=float(np.mean([r["probe_mm"] for r in audit])))
    for mode in ("matched","frozen"):
        out[mode] = {}
        for s in study.SCENARIOS:
            subset = [r for r in rows if r["mode"]==mode and r["scenario"]==s]
            result = dict(overall=stats(subset,draws))
            for i,arm in enumerate(study.prev.ARMS):
                result[arm] = stats([r for r in subset if r["arm"]==arm],draws[i:i+1])
            out[mode][s] = result
            print(mode,s,result["overall"],flush=True)
    study.save(ROOT/"results.json",out)


if __name__=="__main__":
    main()
