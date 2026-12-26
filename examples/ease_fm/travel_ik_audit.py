"""Verify commands independently, quantify saturation and compare E231 defaults on E232 paths."""
from pathlib import Path
import numpy as np
import mujoco

from . import travel_ik as study

ROOT = study.ROOT


def check(trial,case,p,run,method,pair):
    n = trial.n
    q = np.vstack([p["cal_state"][:,:n],run["state"][:,:n]])
    obs = np.vstack([p["cal_obs"],run["xyz"]+p["noise"]])
    gain,damping = pair
    cap = run["cap"]
    errors = []
    for i in range(120):
        t = 8+i
        if method=="adaptive":
            start = max(0,t-12)
            w = .98**(.5*np.arange(t-start-1,-1,-1)[:,None])
            A = np.vstack([np.diff(q[start:t+1],axis=0)*w,.01*np.eye(n)])
            y = np.vstack([np.diff(obs[start:t+1],axis=0)*w,np.zeros((n,3))])
            J = np.linalg.lstsq(A,y,rcond=None)[0].T
        else:
            # Independent geometric Jacobian via world hinge axes and lever arms.
            geo = trial.geo["moderate"]
            d,m = geo.data,geo.m
            d.qpos[:n] = q[t]+geo.bias
            mujoco.mj_forward(m,d)
            point = d.site_xpos[trial.tcp]+d.site_xmat[trial.tcp].reshape(3,3)@geo.offset
            J = geo.R@np.cross(d.xaxis[:n],point-d.xanchor[:n]).T
        dq = np.linalg.lstsq(np.vstack([J,damping*np.eye(n)]),
            np.r_[gain*(p["target"][i]-obs[t]),np.zeros(n)],rcond=None)[0]
        expected = np.clip(q[t]+np.clip(dq,-cap,cap),trial.lo,trial.hi)
        errors.append(np.abs(run["command"][i]-expected).max())
    assert max(errors)<1e-10,(case["seed"],max(errors))
    return float(max(errors))


def diagnostics(p,run,n):
    q = np.vstack([p["cal_state"][-1,:n],run["state"][:,:n]])
    at_limit = np.any(np.abs(run["command"]-q[:-1])>=run["cap"]-1e-10,axis=1)
    return [study.rmse(run["xyz"],p["target"]),float(np.abs(np.diff(q,axis=0)).sum()),
            float(at_limit.mean()),float(run["cap"])]


def main():
    study.verify(True)
    cases = [c for c in study.read(ROOT/"cases.json") if c["split"]=="test"]
    out = ROOT/"diagnostics"
    out.mkdir(exist_ok=True)
    allrows = []
    groups = {"ceiling":ROOT,"accuracy":ROOT/"accuracy_first"}
    settings = {k:study.read(folder/"selection.json") for k,folder in groups.items()}
    audits = {k:{r["seed"]:r for r in study.read(folder/"audit.json")} for k,folder in groups.items()}
    maximum = 0.
    for arm in study.prev.ARMS:
        m = study.prev.model_for(arm)
        for case in cases:
            if case["arm"]!=arm:
                continue
            seed = case["seed"]
            trial = study.Trial(m,case)
            row = dict(seed=seed,arm=arm)
            p = trial.pack
            archive = {}
            for method in study.METHODS:
                r = trial.run(method,"moderate",study.DEFAULT)
                row["default_"+method] = diagnostics(p,r,trial.n)
                archive.update({method+"_"+k:v for k,v in r.items()})
            np.savez_compressed(out/f"{seed}.npz",**archive)
            for label,folder in groups.items():
                path = folder/"trials"/f"{seed}.npz"
                assert study.digest(path)==audits[label][seed]["sha256"]
                with np.load(path) as z:
                    for k in p:
                        np.testing.assert_array_equal(z[k],p[k])
                    for mode in ("frozen","matched"):
                        for method in study.METHODS:
                            key = f"{mode}_moderate_{method}_"
                            run = {k:z[key+k] for k in ("cap","state","command","xyz")}
                            extra = folder/"refinement"/f"{seed}_moderate.npz"
                            if mode=="matched" and extra.exists() and str(z["moderate_method"])==method:
                                with np.load(extra) as replacement:
                                    run = dict(replacement)
                            pair = settings[label][arm][method]["pair"]
                            maximum = max(maximum,check(trial,case,p,run,method,pair))
                            row[f"{label}_{mode}_{method}"] = diagnostics(p,run,trial.n)
            allrows.append(row)
        print(arm,"checked",flush=True)
    means = {k:np.mean([r[k] for r in allrows],axis=0).tolist() for k in allrows[0] if k not in ("seed","arm")}
    study.save(out/"results.json",dict(columns=["RMSE mm","joint travel rad","fraction of steps with at least one joint at its command cap","cap rad"],
                                  means=means,max_command_difference_rad=maximum,commands_checked=len(allrows)*120*8,rows=allrows))
    print(means,maximum)


if __name__=="__main__":
    main()
