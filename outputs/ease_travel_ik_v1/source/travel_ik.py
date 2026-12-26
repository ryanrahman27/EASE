"""E232. Tune on separate paths, then compare frozen and travel-matched IK."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
import sys

import mujoco
import numpy as np

from . import calibration_ik as old

prev = old.prev
read,save,digest = old.read,old.save,old.digest
ROOT = Path("outputs/ease_travel_ik_v1")
SPLITS = {"development":16,"test":32}
METHODS = ("adaptive","measured")
SCENARIOS = ("moderate","exact")
GRID = list(itertools.product((.50,.70,.85,1.10,1.45,1.85,2.3),(.02,.045,.08,.13,.20)))
DEFAULT = (.85,.045)
TOL = .005


def targets(m,case,start):
    # Independent directions and continuous frequencies. No second lap.
    n = len(start)
    rng = np.random.default_rng([case["seed"],71])
    u,v,w = np.linalg.qr(rng.normal(size=(n,3)))[0].T
    a,b,c = rng.uniform([.87,.64,1.21],[1.08,.84,1.49])
    t = 2*np.pi*np.arange(1,121)[:,None]/60
    q = start+.16*np.sin(a*t)*u+.12*(1-np.cos(b*t))*v+.095*np.sin(c*t)*w
    data = prev.reset(m,case["arm"])
    site = m.site("tracking_tool").id
    path = []
    for point in np.clip(q,*prev.limits(m,n)):
        data.qpos[:n] = point
        mujoco.mj_forward(m,data)
        path.append(data.site_xpos[site].copy())
    path = np.array(path)
    assert np.unique(path,axis=0).shape==(120,3)
    assert not np.allclose(path[:60],path[60:])
    return path


def verify(selected=False):
    for p,h in read(ROOT/"lock.json")["files"].items():
        assert digest(p)==h,p
    if selected:
        for p,h in read(ROOT/"selection_lock.json").items():
            assert digest(p)==h,p


def lock():
    if (ROOT/"lock.json").exists():
        verify()
        return
    old.verify()
    cases = []
    for a,arm in enumerate(prev.ARMS):
        m = prev.model_for(arm)
        n = prev.ARMS[arm][0]
        lo,hi = prev.limits(m,n)
        home = prev.reset(m,arm).qpos[:n].copy()
        for k,(split,num) in enumerate(SPLITS.items()):
            for i in range(num):
                seed = 2320000+1000*k+100*a+i
                rng = np.random.default_rng(seed)
                initial = np.clip(home+rng.uniform(-.35,.35,n),lo+.15,hi-.15)
                offset = rng.normal(size=3)
                case = dict(arm=arm,seed=seed,split=split,pose=i,home=initial.tolist(),
                            joint_sign=rng.choice([-1,1],n).tolist(),yaw_sign=int(rng.choice([-1,1])),
                            tool_unit=(offset/np.linalg.norm(offset)).tolist())
                d,p = prev.calibration(m,case)
                path = targets(m,case,d.qpos[:n])
                case["path_hash"] = prev.base.exp.track.checksum(path)
                cases.append(case)
    assert len(cases)==len({c["seed"] for c in cases})==len({c["path_hash"] for c in cases})
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(experiment="E232",splits=SPLITS,methods=METHODS,scenarios=SCENARIOS,
        task="Each fixed E231 robot supplies 16 development and 32 new test poses. One 120-command nonrepeating Cartesian path per pose, generated from three random orthogonal joint directions with randomized frequencies and bounded true FK. No filters. 25 Hz free space as E231. Eight identical calibration commands and same starting state per comparison. Both use external tool measurements with matched 0.5 mm coordinate noise. Limits and gravity compensation as E231.",
        models="E231 adaptive incremental ridge unchanged. Conventional DLS with Jacobian evaluated at measured angles. Moderate static model errors (2 deg joint zero magnitudes with random signs, 4 deg signed base yaw, 20 mm tool offset in random direction). Also test accurate model using the same selected settings.",
        grid=GRID,selection="For each arm, evaluate both methods on the same moderate development cases with every gain and damping pair. Tracking travel is total absolute measured joint displacement at command boundaries, excluding probes. Shared per-arm development ceiling = 110% of mean travel with E231 conventional moderate default (0.85,0.045). For each method separately minimize mean RMSE among feasible pairs, breaking ties by travel then grid order. If none feasible choose least travel then error. Freeze before test. All use initial step cap 0.04 rad.",
        primary="Offline matched-travel adaptive minus measured full-trajectory XYZ RMSE (mm), moderate errors. Equal weight to four fixed designs. 20000 paired pose bootstrap draws within design seed 232. Percentile 95% intervals conditional on selected settings and fixed designs. A lower error is better.",
        matching="Run both frozen settings first. Use the smaller realized tracking travel as the common reference. If the other exceeds it by over 0.5%, bisect that controller's per-joint step cap between 0 and 0.04 for at most 20 steps. At each trial compare only travel with the reference. Take first within 0.5%, otherwise closest travel. Use identical initial state and measurements noise on every rerun. No exclusions. Flag any tolerance misses. This is an offline resource comparison, never a deployable travel oracle.",
        secondary="Report both frozen and matched outcomes for moderate and exact, travel differences, per-arm effects and E231 absolute <=10 mm trajectory pass rates. No repeated loops. All secondary intervals descriptive.",
        videos="First occurrence of every observed paired pass/fail outcome per arm and model accuracy in matched test runs. Verify full-mesh command replay."))
    files = [Path(__file__),Path(old.__file__),Path(prev.__file__),old.ROOT/"lock.json",ROOT/"cases.json",ROOT/"protocol.json"]
    for arm in prev.ARMS:
        files.extend(prev.model_xml(arm,True)[1])
    save(ROOT/"lock.json",dict(files={str(p):digest(p) for p in files}))
    print("Locked",len(cases),"distinct paths",flush=True)


class Trial:
    def __init__(self,m,case):
        self.m = m
        self.n = n = prev.ARMS[case["arm"]][0]
        self.lo,self.hi = prev.limits(m,n)
        self.tcp = m.site("tracking_tool").id
        self.steps = round(.04/m.opt.timestep)
        d,p = prev.calibration(m,case)
        p["target"] = targets(m,case,d.qpos[:n])
        assert prev.base.exp.track.checksum(p["target"])==case["path_hash"]
        p["noise"] = np.random.default_rng([case["seed"],72]).normal(0,.0005,(120,3))
        self.pack = p
        self.geo = {s:old.Geometry(m,case,s) for s in SCENARIOS}
        for s,g in self.geo.items():
            g.check(d,s=="exact")

    def run(self,method,scenario,settings,cap=.04):
        m,n,p = self.m,self.n,self.pack
        d = mujoco.MjData(m)
        mujoco.mj_setState(m,d,p["cal_snapshot"],prev.base.exp.STATE)
        mujoco.mj_forward(m,d)
        np.testing.assert_array_equal(d.qpos,p["cal_state"][-1])
        gain,damping = settings
        reg = damping**2*np.eye(3)
        geo = self.geo[scenario]
        state = np.empty((129,m.nq))
        state[:9] = p["cal_state"]
        obs = np.empty((129,3))
        obs[:9] = p["cal_obs"]
        xyz,cmd = np.empty((120,3)),np.empty((120,n))
        for i in range(120):
            t = i+8
            if method=="adaptive":
                B = prev.estimate(state[None,:t+1,:n],obs[None,:t+1],"ridge",None)[0]
            else:
                _,B = geo.at(state[t])
            delta = B@np.linalg.solve(B.T@B+reg,gain*(p["target"][i]-obs[t]))
            cmd[i] = np.clip(state[t,:n]+np.clip(delta,-cap,cap),self.lo,self.hi)
            d.ctrl[:n] = cmd[i]
            mujoco.mj_step(m,d,nstep=self.steps)
            mujoco.mj_forward(m,d)
            state[t+1] = d.qpos
            xyz[i] = d.site_xpos[self.tcp]
            obs[t+1] = xyz[i]+p["noise"][i]
        assert np.isfinite(state).all() and np.isfinite(xyz).all()
        travel = float(np.abs(np.diff(state[8:,:n],axis=0)).sum())
        return dict(state=state[9:],xyz=xyz,command=cmd,cap=cap,travel=travel)


def rmse(xyz,target):
    return float(1000*np.sqrt(np.mean(np.sum((xyz-target)**2,axis=1))))


def cohort(arm,split):
    return [c for c in read(ROOT/"cases.json") if c["arm"]==arm and c["split"]==split]


def develop(arm):
    m = prev.model_for(arm)
    rows = []
    for case in cohort(arm,"development"):
        path = ROOT/"development"/f"{case['seed']}.json"
        if not path.exists():
            trial = Trial(m,case)
            row = dict(seed=case["seed"],arm=arm)
            for method in METHODS:
                row[method] = []
                for settings in GRID:
                    r = trial.run(method,"moderate",settings)
                    row[method].append([rmse(r["xyz"],trial.pack["target"]),r["travel"]])
            save(path,row)
        rows.append(read(path))
    averages = {k:np.mean([r[k] for r in rows],axis=0) for k in METHODS}
    ceiling = 1.1*float(averages["measured"][GRID.index(DEFAULT),1])
    settings = {}
    for method,values in averages.items():
        ok = np.flatnonzero(values[:,1]<=ceiling)
        winner = min(ok,key=lambda i:tuple(values[i])) if len(ok) else min(range(len(GRID)),key=lambda i:tuple(values[i,::-1]))
        settings[method] = dict(pair=GRID[winner],feasible=bool(len(ok)),index=int(winner),
                                mean_mm_rad=values[winner].tolist(),grid_mm_rad=values.tolist())
        print(arm,method,GRID[winner],values[winner],flush=True)
    return dict(arm=arm,ceiling_rad=ceiling,**settings)


def match(trial,scenario,settings,frozen):
    limited = frozen.copy()
    key = max(METHODS,key=lambda k:frozen[k]["travel"])
    goal = min(r["travel"] for r in frozen.values())
    assert goal>0
    low,high = 0.,.04
    history = []
    for _ in range(20):
        if abs(limited[key]["travel"]/goal-1)<=TOL:
            break
        cap = (low+high)/2
        run = trial.run(key,scenario,settings[key]["pair"],cap)
        cost = run["travel"]
        history.append([cap,cost])
        if abs(cost-goal)<abs(limited[key]["travel"]-goal):
            limited[key] = run
        if cost>goal:
            high = cap
        else:
            low = cap
    return limited,dict(method=key,goal=goal,schedule=history)


def evaluate(arm):
    m = prev.model_for(arm)
    settings = read(ROOT/"selection.json")[arm]
    for case in cohort(arm,"test"):
        path = ROOT/"trials"/f"{case['seed']}.npz"
        if path.exists():
            continue
        trial = Trial(m,case)
        archive = trial.pack.copy()
        adaptive = trial.run("adaptive","moderate",settings["adaptive"]["pair"])
        for scenario in SCENARIOS:
            frozen = dict(adaptive=adaptive,measured=trial.run("measured",scenario,settings["measured"]["pair"]))
            limited,log = match(trial,scenario,settings,frozen)
            archive.update({scenario+"_"+k:v for k,v in log.items()})
            for mode,pair in (("frozen",frozen),("matched",limited)):
                for k,r in pair.items():
                    archive.update({f"{mode}_{scenario}_{k}_{f}":v for f,v in r.items()})
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,**archive)
        tmp.replace(path)
        if case["pose"]%8==7:
            print(arm,case["pose"]+1,flush=True)


def main():
    lock()
    if "lock" in sys.argv:
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        if not (ROOT/"selection_lock.json").exists():
            (ROOT/"development").mkdir(exist_ok=True)
            entries = list(pool.map(develop,prev.ARMS))
            save(ROOT/"selection.json",{r["arm"]:r for r in entries})
            files = [ROOT/"lock.json",ROOT/"selection.json",*sorted((ROOT/"development").glob("*.json"))]
            assert len(files)==66
            save(ROOT/"selection_lock.json",{str(p):digest(p) for p in files})
        verify(True)
        if "development" not in sys.argv:
            (ROOT/"trials").mkdir(exist_ok=True)
            list(pool.map(evaluate,prev.ARMS))
            verify(True)


if __name__=="__main__":
    main()
