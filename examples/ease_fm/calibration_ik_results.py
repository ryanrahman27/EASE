"""Paired pose-level analysis of E231 and verification of DLS and stored trajectories."""
import numpy as np
from . import calibration_ik as study

ROOT = study.ROOT


def score(case):
    path = ROOT/"trials"/f"{case['seed']}.npz"
    with np.load(path) as trial:
        pack = dict(trial)
    target = np.tile(pack["target"],(2,1))
    n = study.prev.ARMS[case["arm"]][0]
    rows = []
    travel = float(1000*np.linalg.norm(np.diff(pack["cal_path"],axis=0),axis=1).sum())
    assert travel>0 and np.linalg.norm(np.ptp(target,axis=0))>.001
    for scenario in study.SCENARIOS:
        stats = {}
        for method in study.METHODS:
            key = method if method=="adaptive" else f"{method}_{scenario}"
            actual = pack[key+"_xyz"]
            e = np.linalg.norm(actual-target,axis=1)*1000
            assert e.shape==(120,) and np.isfinite(e).all()
            q = np.vstack([pack["cal_state"][-1,:n],pack[key+"_state"][:,:n]])
            commands = pack[key+"_command"]
            assert commands.shape==(120,n)
            rmse = float(np.sqrt(np.mean(e**2)))
            stats[method] = dict(rmse_mm=rmse,passed=bool(rmse<=study.PASS_MM),
                                 loops_mm=np.sqrt(np.mean(e.reshape(2,60)**2,axis=1)).tolist(),
                                 peak_mm=float(e.max()),absolute_mm=e.tolist(),
                                 joint_travel_rad=float(np.sum(np.abs(np.diff(q,axis=0)))),
                                 max_command_rad=float(np.max(np.abs(commands-q[:-1]))))
        rows.append(dict(arm=case["arm"],seed=case["seed"],pose=case["pose"],
                         scenario=scenario,conditions=stats))
    return rows,dict(seed=case["seed"],arm=case["arm"],travel_mm=travel,
                     max_jac_error=float(pack["max_jacobian_error"]),sha256=study.digest(path))


def summarize(errors,draws):
    # Design, pose, scenario, method. Preserve all paired conditions in each draw.
    def paired(raw):
        samples = np.stack([v[idx].mean(axis=1) for v,idx in zip(raw,draws)])
        return dict(mean=float(raw.mean()),ci95=np.percentile(samples.mean(axis=0),[2.5,97.5]).tolist())
    result = {}
    for i,label in enumerate(study.SCENARIOS):
        values = errors[:,:,i]
        a,b,c = values.transpose(2,0,1)
        passes = values<=study.PASS_MM
        flags = passes[:,:,0]*2+passes[:,:,1]
        result[label] = dict(mean_mm=values.mean(axis=(0,1)).tolist(),
            passes=passes.sum(axis=(0,1)).tolist(),
            adaptive_minus_measured=paired(a-b),adaptive_minus_fk=paired(a-c),
            measured_minus_exact=paired(b-errors[:,:,0,1]),fk_minus_exact=paired(c-errors[:,:,0,2]),
            adaptive_lower=int((a<b).sum()),
            outcomes=dict(zip(("neither","measured_only","adaptive_only","both"),
                              np.bincount(flags.ravel(),minlength=4).tolist())))
    return result


def main():
    study.verify()
    cases = study.read(ROOT/"cases.json")
    assert len({c["seed"] for c in cases})==4*study.N
    rows,audits = [],[]
    for case in cases:
        scores,audit = score(case)
        rows.extend(scores)
        audits.append(audit)
    shape = (4,study.N,len(study.SCENARIOS),3)
    def matrix(key):
        a = np.array([[s[key] for s in row["conditions"].values()] for row in rows])
        return a.reshape(*shape,*a.shape[2:])
    errors = matrix("rmse_mm")
    loops = matrix("loops_mm")
    np.testing.assert_allclose(np.sqrt(np.mean(loops**2,axis=-1)),errors,atol=1e-12,rtol=0)
    rng = np.random.default_rng(231)
    draws = rng.integers(study.N,size=(4,20000,study.N))
    results = dict(order=study.METHODS,overall=summarize(errors,draws),arms={},
                   mean_calibration_mm=float(np.mean([a["travel_mm"] for a in audits])),
                   max_jacobian_error=max(a["max_jac_error"] for a in audits),
                   max_command_rad=float(matrix("max_command_rad").max()))
    for i,arm in enumerate(study.prev.ARMS):
        assert [c["pose"] for c in cases[i*study.N:(i+1)*study.N] if c["arm"]==arm]==list(range(study.N))
        results["arms"][arm] = summarize(errors[i:i+1],draws[i:i+1])
    for j,scenario in enumerate(study.SCENARIOS):
        r = results["overall"][scenario]
        r["loops_mm"] = loops[:,:,j].mean(axis=(0,1)).tolist()
        print(scenario,np.round(r["mean_mm"],3),r["passes"],r["adaptive_minus_measured"],flush=True)
    study.save(ROOT/"per_episode.json",rows)
    study.save(ROOT/"audit.json",audits)
    study.save(ROOT/"results.json",results)


if __name__=="__main__":
    main()
