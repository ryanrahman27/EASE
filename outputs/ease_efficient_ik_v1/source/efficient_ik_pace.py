"""Supplementary pace intervention, independent path seeds, no re-selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
from . import efficient_ik_test as test
from .efficient_ik import Motion, response, prev
from .efficient_ik_results import stats

study = test.study
ROOT = test.ROOT/"pace"

def rollout(trial,method,setting,scenario="moderate"):
    m,p,n = trial.m,trial.pack,trial.n
    steps = len(p["target"])
    gain,damping,smooth = setting
    d = mujoco.MjData(m)
    mujoco.mj_setState(m,d,p["cal_snapshot"],prev.base.exp.STATE)
    mujoco.mj_forward(m,d)
    np.testing.assert_array_equal(d.qpos,p["cal_state"][-1])
    q = np.empty((steps+9,m.nq))
    obs = np.empty((steps+9,3))
    q[:9],obs[:9] = p["cal_state"],p["cal_obs"]
    xyz,commands = np.empty((steps,3)),np.empty((steps,n))
    scale = response(p,n)
    reg = (damping*np.mean(scale))**2*np.eye(3)
    previous = np.zeros(n)
    if method=="memory":
        fit = Motion(n)
        for k in range(2,8):
            fit.update(q,obs,k)
    for t in range(8,8+steps):
        if method=="memory":
            fit.update(q,obs,t)
            B = np.linalg.solve(fit.G,fit.C)
        elif method=="short":
            B = prev.estimate(q[None,:t+1,:n],obs[None,:t+1],"ridge",None)[0]
        else:
            assert method=="measured"
            _,B = trial.geo[scenario].at(q[t])
        A = B*scale[:,None]
        raw = A@np.linalg.solve(A.T@A+reg,gain*(p["target"][t-8]-obs[t]))
        delta = np.clip((1-smooth)*raw+smooth*previous,-.04,.04)
        commands[t-8] = np.clip(q[t,:n]+delta,trial.lo,trial.hi)
        previous = commands[t-8]-q[t,:n]
        d.ctrl[:n] = commands[t-8]
        mujoco.mj_step(m,d,nstep=trial.steps)
        mujoco.mj_forward(m,d)
        q[t+1] = d.qpos
        xyz[t-8] = d.site_xpos[trial.tcp]
        obs[t+1] = xyz[t-8]+p["noise"][t-8]
    assert np.isfinite(q).all() and np.isfinite(xyz).all()
    return dict(xyz=xyz,state=q[9:],command=commands,travel=float(np.abs(np.diff(q[8:,:n],axis=0)).sum()))



def lock():
    test.verify()
    if (ROOT/"lock.json").exists():
        for f,h in test.read(ROOT/"lock.json").items():
            assert test.digest(f)==h
        return
    cases = [study.new_case(a,i) for a in study.EXTERNAL for i in range(64,96)]
    assert len({c["path_hash"] for c in cases})==64
    assert not {c["path_hash"] for c in cases}.intersection(c["path_hash"] for c in test.read(test.ROOT/"cases.json"))
    test.save(ROOT/"cases.json",cases)
    test.save(ROOT/"protocol.json",dict(study="E233 secondary pace test",reason="Low UR5e pass rate under all methods. Decided after E233 main evaluation.",
        design="New 32 paths per external design, paired 4.8 s and 9.6 s at 25 Hz. Insert midpoint between each consecutive pair of reference XYZ positions including starting tool position. At shared points use identical noise, at extra midpoints independent samples. Same eight probes, same E233 global controllers and fixed cap. No exclusions.",
        outcomes="Full-path RMSE and pass counts by arm. Also evaluate both durations at identical original 120 points. Report total travel without normalizing by time. Moderate errors for measured controller."))
    files = [Path(__file__),test.ROOT/"test_lock.json",ROOT/"protocol.json",ROOT/"cases.json"]
    test.save(ROOT/"lock.json",{str(p):test.digest(p) for p in files})


def run(case):
    path = ROOT/f"{case['seed']}.npz"
    if path.exists():
        return
    sel = test.read(test.ROOT/"selection.json")
    trial = study.prior.Trial(study.model_for(case["arm"]),case)
    pack = dict(trial.pack)
    for mult in (1,2):
        if mult==2:
            orig = pack["target"]
            start = np.vstack([pack["cal_xyz"][-1],orig[:-1]])
            trial.pack["target"] = np.stack([.5*(orig+start),orig],axis=1).reshape(-1,3)
            noise = np.random.default_rng([case["seed"],75]).normal(0,.0005,(120,3))
            trial.pack["noise"] = np.stack([noise,pack["noise"]],axis=1).reshape(-1,3)
            pack["slow_target"],pack["slow_noise"] = trial.pack["target"],trial.pack["noise"]
        for key,v in sel.items():
            r = rollout(trial,key,v["setting"])
            if mult==1 and case["pose"]==64:
                check = study.rollout(trial,key,v["setting"])
                np.testing.assert_array_equal(check["command"],r["command"])
            pack.update({f"{mult}_{key}_{k}":x for k,x in r.items()})
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**pack)
    tmp.replace(path)


def analyze(cases):
    rows = []
    for c in cases:
        with np.load(ROOT/f"{c['seed']}.npz") as z:
            p = dict(z)
        np.testing.assert_array_equal(p["target"],p["slow_target"][1::2])
        np.testing.assert_array_equal(p["noise"],p["slow_noise"][1::2])
        for mult in (1,2):
            target = p["target" if mult==1 else "slow_target"]
            cond = {}
            for k in study.METHODS:
                key = f"{mult}_{k}_"
                xyz = p[key+"xyz"]
                err = study.prior.rmse(xyz,target)
                common = study.prior.rmse(xyz[mult-1::mult],p["target"])
                cond[k] = dict(rmse_mm=err,passed=err<=10,travel_rad=float(p[key+"travel"]),
                               common_mm=common,common_pass=common<=10)
            rows.append(dict(seed=c["seed"],arm=c["arm"],duration=4.8*mult,conditions=cond))
    summaries = {}
    for name in study.EXTERNAL:
        summary = {}
        rng = np.random.default_rng(233)
        draws = rng.integers(32,size=(20000,32))
        for k in study.METHODS:
            by_speed = [[r["conditions"][k] for r in rows if r["arm"]==name and r["duration"]==dur] for dur in (4.8,9.6)]
            def metric(key):
                return np.array([[r[key] for r in group] for group in by_speed])
            delta = metric("common_mm")[0]-metric("common_mm")[1]
            summary[k] = dict(mean_mm=metric("rmse_mm").mean(1).tolist(),passes=metric("passed").sum(1).tolist(),
                              mean_rad=metric("travel_rad").mean(1).tolist(),common_pass=metric("common_pass").sum(1).tolist(),
                              common_mm=metric("common_mm").mean(1).tolist(),common_reduction_ci95=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist())
        summaries[name] = summary
        print(name,summary,flush=True)
    test.save(ROOT/"per_episode.json",rows)
    test.save(ROOT/"results.json",summaries)


if __name__=="__main__":
    lock()
    cases = test.read(ROOT/"cases.json")
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,cases))
    analyze(cases)
