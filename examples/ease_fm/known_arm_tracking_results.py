"""E230 paired absolute tracking errors and within-design uncertainty."""
import numpy as np

from . import known_arm_tracking as study
from .online_recovery_results import rolling, rmse

ROOT = study.ROOT


def score(case):
    arm,seed = case["arm"],case["seed"]
    n = study.ARMS[arm][0]
    rows = []
    with np.load(ROOT/"trials"/f"{seed}.npz") as p:
        target = p["target"]
        assert np.isfinite(target).all() and np.linalg.norm(np.ptp(target,axis=0))>.001
        trace = p["cal_path"]
        np.testing.assert_array_equal(trace[::(len(trace)-1)//8],p["cal_xyz"])
        audit = dict(arm=arm,seed=seed,travel_mm=float(1000*np.linalg.norm(np.diff(trace,axis=0),axis=1).sum()),
                     substeps=len(trace)-1,calibration_hash=study.base.exp.track.checksum(trace),
                     target_span_mm=float(1000*np.linalg.norm(np.ptp(target,axis=0))))
        for j in range(1,n+1):
            conditions = {}
            for method in study.METHODS:
                def error(branch):
                    return 1000*np.linalg.norm(p[f"{method}_{branch}_xyz"]-target,axis=1)
                pre,unchanged,changed = error("pre"),error(0),error(j)
                np.testing.assert_array_equal(p[f"{method}_{j}_command"][0],p[f"{method}_0_command"][0])
                diff = rolling(pre,changed)-rolling(pre,unchanged)
                assert np.isfinite(diff).all() and len(diff)==60
                independent = []
                for stream in (changed,unchanged):
                    windows = np.lib.stride_tricks.sliding_window_view(np.r_[pre[-4:],stream],5)
                    independent.append(np.sqrt(np.mean(windows**2,axis=1)))
                np.testing.assert_allclose(diff,independent[0]-independent[1],rtol=0,atol=1e-10)
                conditions[method] = dict(rmse_mm=rmse(changed),pre_mm=rmse(pre),unchanged_mm=rmse(unchanged),
                    increase_mm=rmse(changed)-rmse(unchanged),passed=bool(diff.max()<=3),
                    first_breach=int(np.argmax(diff>3)+1) if diff.max()>3 else None,
                    excess_mm=diff.tolist(),absolute_mm=changed.tolist())
            rows.append(dict(arm=arm,seed=seed,pose=case["pose"],joint=j,conditions=conditions))
    return rows,audit


def summarize(rows,draws):
    def metrics(key):
        return np.array([[row["conditions"][m][key] for m in study.METHODS] for row in rows])
    errors = metrics("rmse_mm")
    penalties = metrics("increase_mm")
    def paired(values):
        differences = (values[:,1]-values[:,0]).reshape(study.N_POSES,-1).mean(axis=1)
        return dict(mean=float(differences.mean()),ci95=np.percentile(differences[draws].mean(axis=1),[2.5,97.5]).tolist(),
                    pose_delta=differences.tolist())
    return dict(n=len(rows),mean_mm=errors.mean(axis=0).tolist(),paired_mm=paired(errors),
                pre_mm=metrics("pre_mm").mean(axis=0).tolist(),unchanged_mm=metrics("unchanged_mm").mean(axis=0).tolist(),
                increase_mm=penalties.mean(axis=0).tolist(),paired_increase_mm=paired(penalties),
                pass_counts=metrics("passed").sum(axis=0).tolist(),
                learned_lower=int((errors[:,0]<errors[:,1]).sum()))


def main():
    frozen = study.read(ROOT/"lock.json")
    for p,h in frozen["files"].items():
        assert study.digest(p)==h,p
    rng = np.random.default_rng(230)
    rows,audits,results,draws = [],[],{},{}
    for name,(n,*_) in study.ARMS.items():
        checks = study.read(ROOT/f"{name}_audit.json")
        assert checks["poses"]==study.N_POSES
        group = [c for c in study.read(ROOT/"cases.json") if c["arm"]==name]
        assert [c["pose"] for c in group]==list(range(study.N_POSES))
        subset = []
        distances = []
        for c in group:
            sites,audit = score(c)
            subset.extend(sites)
            audits.append(audit)
            distances.append(audit["travel_mm"])
        rows.extend(subset)
        draws[name] = rng.integers(study.N_POSES,size=(20000,study.N_POSES))
        result = summarize(subset,draws[name])
        result["calibration_mm"] = float(np.mean(distances))
        result["audit"] = checks
        result["sites"] = {j:summarize([r for r in subset if r["joint"]==j],draws[name]) for j in range(1,n+1)}
        results[name] = result
    assert len(rows)==432 and len({a["calibration_hash"] for a in audits})==64
    overall = {key:np.mean([v[key] for v in results.values()],axis=0).tolist()
               for key in ("mean_mm","unchanged_mm","pre_mm","increase_mm","calibration_mm")}
    for key in ("paired_mm","paired_increase_mm"):
        bootstrap = [np.array(r[key]["pose_delta"])[draws[name]].mean(axis=1) for name,r in results.items()]
        overall[key] = dict(mean=float(np.mean([r[key]["mean"] for r in results.values()])),
                            ci95=np.percentile(np.mean(bootstrap,axis=0),[2.5,97.5]).tolist())
    overall["raw_pass_counts"] = np.sum([r["pass_counts"] for r in results.values()],axis=0).tolist()
    study.save(ROOT/"results.json",dict(order=study.METHODS,overall=overall,arms=results))
    study.save(ROOT/"per_episode.json",rows)
    study.save(ROOT/"calibration_audit.json",audits)
    print(overall,flush=True)
    for name,r in results.items():
        print(name,r["mean_mm"],r["paired_mm"]["ci95"],r["pass_counts"],r["calibration_mm"],flush=True)


if __name__=="__main__":
    main()
