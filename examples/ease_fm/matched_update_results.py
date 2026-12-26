"""Score the preregistered E228 interaction and retain all paired outcomes."""
import numpy as np

from . import matched_update as study
from .online_recovery_results import rolling, rmse

ROOT = study.ROOT
CONDITIONS = tuple(f"{m}_{s}" for m in study.METHODS for s in study.MODES)
CONTRASTS = {"interaction":[1,-1,-1,1], "E120_update":[1,-1,0,0],
             "ridge_update":[0,0,1,-1], "live_advantage":[1,0,-1,0], "fixed_advantage":[0,1,0,-1]}


def score(case, pose):
    seed = case["seed"]*10 + pose
    with np.load(ROOT/"trials"/f"{seed}.npz") as p:
        target = p["target"]
        def error(key):
            return 1000*np.linalg.norm(p[key]-target,axis=1)
        before = error("prefix_xyz")
        np.testing.assert_allclose(p["prefix_obs"][1:], p["prefix_xyz"]+p["noise"][:60],atol=1e-12)
        np.testing.assert_array_equal(p["prefix_q"][1:],p["prefix_state"][:,:6])
        unchanged = {k:error(k+"_0_xyz") for k in CONDITIONS}
        refs = {k:rolling(before,v) for k,v in unchanged.items()}
        common = np.mean(list(refs.values()),axis=0)
        # Reconstruct every fixed-map command from the saved handoff map and fresh
        # noisy tool feedback. This checks both halves of the fixed-map intervention.
        for method in study.METHODS:
            motion = p[method+"_handoff_map"]
            for j in (0,*study.SITES):
                key = f"{method}_fixed_{j}"
                q = np.vstack([p["prefix_q"][-1],p[key+"_state"][:-1,:6]])
                obs = np.vstack([p["prefix_obs"][-1],p[key+"_xyz"][:-1]+p["noise"][60:-1]])
                delta = (motion @ np.linalg.solve(motion.T@motion+.045**2*np.eye(3),.85*(target-obs).T)).T
                expected = np.clip(q+np.clip(delta,-.04,.04),-2.5,2.5)
                np.testing.assert_allclose(expected,p[key+"_command"],atol=1e-12,rtol=0)
        rows = []
        for j in study.SITES:
            conditions = {}
            for k in CONDITIONS:
                changed = error(f"{k}_{j}_xyz")
                smooth = rolling(before,changed)
                excess = smooth-refs[k]
                assert len(excess)==60 and np.isfinite(excess).all()
                direct = np.r_[before[-4:],changed]
                sham = np.r_[before[-4:],unchanged[k]]
                independent = [rmse(direct[i:i+5])-rmse(sham[i:i+5]) for i in range(60)]
                np.testing.assert_allclose(excess, independent, atol=1e-10, rtol=0)
                conditions[k] = dict(passed=bool(excess.max()<=3), excess_mm=excess.tolist(),
                    shared_pass=bool(np.all(smooth-common<=3)), post_rmse_mm=rmse(changed),
                    unchanged_rmse_mm=rmse(unchanged[k]))
            rows.append(dict(seed=seed,body=case["seed"],pose=pose,family=case["family"],joint=j,conditions=conditions))
        audit = dict(seed=seed, calibration_hash=str(p["cal_stamp"]),
            travel_mm=float(1000*np.linalg.norm(np.diff(p["cal_substeps"],axis=0),axis=1).sum()),
            switch_state_hash=study.exp.track.checksum(p["switch_state"]),
            history_hash=study.exp.track.checksum(np.c_[p["prefix_q"],p["prefix_obs"]]))
    return rows, audit


def summarize(rows,families,draws):
    def matrix(group, key):
        return np.asarray([[r["conditions"][k][key] for k in CONDITIONS] for r in group],float)
    def contrasts(by_family,scale):
        summary = {}
        for name, weights in CONTRASTS.items():
            effect = scale * (by_family @ weights)
            summary[name] = dict(mean=float(effect.mean()),
                ci95=np.percentile(effect[draws].mean(axis=1),[2.5,97.5]).tolist())
        return summary
    groups = [[r for r in rows if r["family"]==f] for f in families]
    assert len(set(map(len,groups)))==1 and all(groups)
    def means(key):
        return np.stack([matrix(g,key).mean(axis=0) for g in groups])
    by_family = means("passed")
    outcome = matrix(rows,"passed").astype(int)
    transitions = {}
    for i,method in enumerate(study.METHODS):
        live,fixed = outcome[:,2*i:2*i+2].T
        transitions[method] = dict(gained=int(((live==1)&(fixed==0)).sum()),
                                   lost=int(((live==0)&(fixed==1)).sum()))
    return dict(n=len(rows),passes=outcome.sum(axis=0).tolist(), contrasts_pp=contrasts(by_family,100),
        per_family_pass_counts={f:matrix(g,"passed").sum(axis=0).astype(int).tolist() for f,g in zip(families,groups)},
        changed_outcomes=transitions,
        post_rmse_mm=matrix(rows,"post_rmse_mm").mean(axis=0).tolist(),
        unchanged_rmse_mm=matrix(rows,"unchanged_rmse_mm").mean(axis=0).tolist(),
        shared_reference_counts=matrix(rows,"shared_pass").sum(axis=0).astype(int).tolist(),
        shared_reference_pp=contrasts(means("shared_pass"),100),
        absolute_rmse_contrasts_mm=contrasts(means("post_rmse_mm"),1))


def analyze():
    study.verify()
    protocol = study.read(ROOT/"protocol.json")
    families = protocol["families"]
    assert len(set(families))==20 and set(families).isdisjoint(protocol["excluded"])
    rows, audits = [], []
    for case in study.read(ROOT/"cases.json"):
        for pose in range(2):
            result, audit = score(case,pose)
            rows.extend(result)
            audits.append(audit)
    assert len(rows)==480 and len({x["switch_state_hash"] for x in audits})==80
    draws = np.random.default_rng(228).integers(20,size=(20000,20))
    result = dict(order=CONDITIONS, primary=summarize(rows,families,draws),
        by_joint={j:summarize([r for r in rows if r["joint"]==j],families,draws) for j in study.SITES},
        mean_calibration_travel_mm=float(np.mean([a["travel_mm"] for a in audits])))
    study.save(ROOT/"results.json", result)
    study.save(ROOT/"per_episode.json", rows)
    study.save(ROOT/"handoff_audit.json", audits)
    return result


if __name__ == "__main__":
    print(analyze()["primary"]["contrasts_pp"], flush=True)
