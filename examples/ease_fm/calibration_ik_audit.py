"""Validate exact IK against the plant Jacobian and infer ridge commands by augmented least squares."""
import mujoco
import numpy as np
from . import calibration_ik as study

ROOT = study.ROOT


def check(m,case,archive):
    n = study.prev.ARMS[case["arm"]][0]
    lo,hi = study.prev.limits(m,n)
    tcp = m.site("tracking_tool").id
    d = mujoco.MjData(m)
    jac = np.empty((3,m.nv))
    diffs = {}
    initial = archive["cal_state"]
    goal = np.tile(archive["target"],(2,1))
    for key in ("measured_exact","fk_exact","adaptive"):
        state = np.vstack([initial,archive[key+"_state"]])
        observed = np.vstack([archive["cal_obs"],archive[key+"_xyz"]+archive["noise"]])
        errors = []
        for i in range(120):
            t = i+8
            q = state[t,:n]
            pos = observed[t]
            if key=="adaptive":
                start = max(0,t-12)
                w = .98**(.5*np.arange(t-start-1,-1,-1)[:,None])
                A = np.vstack([np.diff(state[start:t+1,:n],axis=0)*w,.01*np.eye(n)])
                y = np.vstack([np.diff(observed[start:t+1],axis=0)*w,np.zeros((n,3))])
                J = np.linalg.lstsq(A,y,rcond=None)[0].T
            else:
                d.qpos[:] = state[t]
                mujoco.mj_forward(m,d)
                mujoco.mj_jacSite(m,d,jac,None,tcp)
                J = jac[:,:n]
                if key=="fk_exact":
                    pos = d.site_xpos[tcp]
            # Independent least-squares formulation of damped inversion.
            step = np.linalg.lstsq(np.vstack([J,.045*np.eye(n)]),
                                   np.r_[.85*(goal[i]-pos),np.zeros(n)],rcond=None)[0]
            expected = np.clip(q+np.clip(step,-.04,.04),lo,hi)
            errors.append(np.max(np.abs(expected-archive[key+"_command"][i])))
        diffs[key] = float(max(errors))
        assert diffs[key]<1e-10,(case,key,diffs[key])
    return diffs


def main():
    study.verify()
    audits = study.read(ROOT/"audit.json")
    cases = study.read(ROOT/"cases.json")
    rows = []
    for arm in study.prev.ARMS:
        m = study.prev.model_for(arm)
        for case,audit in zip(cases,audits):
            if case["arm"]!=arm:
                continue
            path = ROOT/"trials"/f"{case['seed']}.npz"
            assert study.digest(path)==audit["sha256"] and audit["seed"]==case["seed"]
            with np.load(path) as z:
                delta = check(m,case,dict(z))
            rows.append(dict(seed=case["seed"],arm=arm,difference_rad=delta))
        print(arm,"checked",flush=True)
    assert len(rows)==4*study.N
    summary = {k:max(r["difference_rad"][k] for r in rows) for k in rows[0]["difference_rad"]}
    print(summary)
    study.save(ROOT/"command_check.json",dict(maximum_rad=summary,commands=len(rows)*120*3,poses=rows))


if __name__=="__main__":
    main()
