"""Reconstruct all E234 commands with batch least squares. Analyze complete path pairs."""
import csv
import numpy as np
from . import motion_factorial as f

ROOT = f.ROOT
arms = f.study.EXTERNAL


def table(file, rows):
    with (ROOT/file).open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(p, k, bounds):
    lag, window = f.METHODS[k]
    n = len(bounds[0])
    q = np.vstack((p["cal_state"],p[k+"_state"]))[:,:n]
    x = np.vstack((p["cal_obs"],p[k+"_xyz"]+p["noise"]))
    assert len(x)==len(q)==129
    scale = f.study.response(p,n)
    u, v = q[lag:]-q[:-lag], x[lag:]-x[:-lag]
    worst = 0.
    for t in range(8,128):
        end = t-lag+1
        sl = slice(max(0,end-(window or end)), end)
        w = .96**(.5*np.arange(len(u[sl]))[::-1,None])
        design = np.vstack((w*u[sl], .01*np.eye(n)))
        labels = np.vstack((w*v[sl], np.zeros((n,3))))
        A = np.linalg.lstsq(design,labels,rcond=None)[0]*scale[:,None]
        delta = np.linalg.lstsq(np.vstack([A.T,.15*scale.mean()*np.eye(n)]),
                   np.r_[p["target"][t-8]-x[t],np.zeros(n)],rcond=None)[0]
        cmd = np.clip(q[t]+np.clip(delta,-.04,.04),*bounds)
        worst = max(worst, np.max(np.abs(cmd-p[k+"_command"][t-8])))
    assert worst<1e-9
    return float(worst),np.abs(np.diff(q[8:],axis=0)).sum()


def analyze():
    f.verify("test_lock.json")
    out = []
    mats = {}
    bounds = {}
    worst = 0.
    for cohort in ["development","trials"]:
        for r in f.read(ROOT/f"{cohort}.json"):
            a,seed = r["arm"],r["seed"]
            if a not in bounds:
                m = f.study.model_for(a)
                bounds[a] = f.study.prev.limits(m,f.study.prev.ARMS[a][0])
            path = ROOT/cohort/f"{seed}.npz"
            assert f.digest(path)==r["sha256"]
            with np.load(path) as data:
                p = dict(data)
            vals = []
            for k in f.METHODS:
                err,dist = check(p,k,bounds[a])
                worst = max(worst,err)
                rmse = 1000*np.sqrt(np.mean(np.sum((p[k+"_xyz"]-p["target"])**2,axis=1)))
                np.testing.assert_allclose([rmse,dist],r["scores"][k],rtol=0,atol=1e-10)
                vals.append([dist,rmse,float(rmse<=10)])
                out.append(dict(cohort=cohort,arm=a,seed=seed,method=k,travel_rad=dist,
                                rmse_mm=rmse,passed=int(rmse<=10),max_command_error_rad=err))
            mats.setdefault(a,[]).append(vals)
    print("Commands",len(out)*120,"max difference",worst)
    table("paths.csv",out)
    totals, diffs = [], []
    rng = np.random.default_rng(234)
    draws = {}
    for a in arms:
        x = np.array(mats[a])
        assert x.shape==(64,4,3)
        draws[a] = x[rng.integers(64,size=(20000,64))].mean(axis=1)
    for a in [*f.study.FAMILIAR,"Development",*arms,"Test"]:
        names = {"Development":f.study.FAMILIAR,"Test":arms}.get(a,[a])
        x = np.vstack([mats[key] for key in names])
        for k,(dist,err,pr) in zip(f.METHODS,x.mean(0)):
            totals.append(dict(arm=a,condition=k,travel_rad=dist,rmse_mm=err,passes=round(pr*len(x)),paths=len(x)))
        if a not in (*arms,"Test"):
            continue
        boot = np.mean([draws[key] for key in names],axis=0)
        for name,c in dict(lag=[-.5,-.5,.5,.5],history=[-.5,.5,-.5,.5],interaction=[1,-1,-1,1],
                lag_short=[-1,0,1,0],lag_long=[0,-1,0,1],history_one=[-1,1,0,0],
                history_two=[0,0,-1,1],combined=[-1,0,0,1],extra_history_vs_lag=[0,1,-1,0]).items():
            point = c@x.mean(0)
            lower,upper = np.percentile(c@boot,[2.5,97.5],axis=0)
            delta = c@x
            for j,metric in enumerate(("travel_rad","rmse_mm","pass_fraction")):
                diffs.append(dict(arm=a,effect=name,metric=metric,estimate=point[j],lower=lower[j],upper=upper[j],
                                decreases=int((delta[:,j]<0).sum()),increases=int((delta[:,j]>0).sum())))
            if a=="Test" or name in ("lag","history","interaction"):
                print(a,name, np.round([point,lower,upper],3).T.tolist())
    table("means.csv",totals)
    table("contrasts.csv",diffs)
    f.save(ROOT/"verification.json",dict(n_commands=len(out)*120,max_error_rad=worst,
        check="Batch augmented least squares from archived states and noise, identical probe scaling and limits. Recomputed path RMSE and summed travel."))


if __name__=="__main__":
    analyze()
