"""E229: autonomous tracking against a development-selected analytical baseline."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np
import torch

from . import matched_update as previous

exp = previous.exp
read, save, digest = previous.read, previous.save, previous.digest
ROOT = Path("outputs/ease_absolute_tracking_v1")
SITES = previous.SITES
ORIGINAL = "position_32_0.0001"
MATCHED = "increment_32_1e-06"
GRID = {f"{kind}_{window}_{lam:g}": (kind, window, lam)
        for kind in ("position", "increment") for window in (12,32)
        for lam in (1e-6,1e-5,1e-4,1e-3)}


def lock():
    if (ROOT/"lock.json").exists():
        return verify()
    previous.verify()
    old = read(previous.ROOT/"protocol.json")
    used = set(old["excluded"] + old["families"])
    pool = sorted({"ZX"+"".join(end) for end in itertools.product("XYZ", repeat=4)} - used)
    families = np.random.default_rng(229).permutation(pool)[:20].tolist()
    assert len(set(families)) == 20
    templates = read(exp.track.front.frozen.ROOT/"bodies.json")
    cases = []
    for i,family in enumerate(families):
        for b in range(2):
            seed = 2291000 + 2*i + b
            rng = np.random.default_rng(seed)
            template = templates[rng.integers(len(templates))]
            arm = template["arm"].copy()
            for key in ("lengths","masses"):
                arm[key] = (np.array(arm[key])*rng.uniform(.88,1.12,6)).tolist()
            for key in ("strength","damping"):
                arm[key] *= float(rng.uniform(.88,1.12))
            arm.update(seed=seed, family="absolute_"+family, split="held")
            base = np.clip(np.array(template["ik_start"])+rng.uniform(-.12,.12,6),-2.12,2.12)
            second = np.clip(base+.55*rng.choice([-1,1],6)*rng.uniform(.6,1,6),-2.32,2.32)
            cases.append(dict(seed=seed,family=family,arm=arm,homes=[base.tolist(),second.tolist()]))
    save(ROOT/"cases.json",cases)
    save(ROOT/"development.json",read(previous.ROOT/"cases.json")[::2])
    save(ROOT/"protocol.json",dict(experiment="E229",families=families,excluded=sorted(used),
        design="20 unused ZX-prefix simulated six-axis families, two bodies and two poses each. Same eight measured calibration commands, target path and noise draws. Each method drives its own prefix and all continuations. At command 60, fork unchanged and six independent pose-preserving +60 degree joint-axis changes. No event cue, no oracle prefix, no exclusions.",
        grid=GRID,selection="First body, first pose in each E228 family. Select the lowest mean post-change absolute 3D RMSE over all six sites, then lexicographic ID for ties. Position ridge shrinks toward the E227 initializer. Increment ridge uses the E120 discounted displacement statistics with zero prior. Include the exact E227 ridge and direct analytical solve on E120 inputs as secondary controls.",
        primary="Development winner minus E120 reference ensemble in mean per-trajectory absolute XYZ RMSE (mm) over all 60 post-change commands. Equal weights over six joint locations, poses, bodies, families. Positive 95% lower bound supports lower error for the learned method. 20000 paired whole-family percentile bootstrap resamples, seed 229. Report point reduction of at least 10% separately.",
        secondary="Report unchanged error, change-specific excess RMSE difference and previous relative 3 mm pass counts. Also report family wins and per-joint differences. Only the selected comparator's pooled changed RMSE contrast is primary.",
        videos="First paired example of each observed pass/fail combination under E227's relative band, cohort then pose then site order. Show the absolute error and both outcomes."))
    paths = [Path(__file__),previous.ROOT/"lock.json",ROOT/"cases.json",ROOT/"protocol.json",ROOT/"development.json"]
    save(ROOT/"lock.json",{str(p):digest(p) for p in paths})


def verify():
    previous.verify()
    for path,h in read(ROOT/"lock.json").items():
        assert digest(path)==h,path


class Fit:
    def __init__(self,name,initial,cq,cp):
        self.kind,self.window,self.penalty = GRID[name]
        self.initial = initial
        self.cq,self.cp = cq,cp

    def estimate(self,env,q,xyz):
        if self.kind=="position":
            if len(q)==1:
                return self.initial
            x,y = np.array(q[-self.window-1:]),np.array(xyz[-self.window-1:])
            x -= x.mean(axis=0)
            y -= y.mean(axis=0)
            return np.linalg.solve(x.T@x+self.penalty*np.eye(6),x.T@y+self.penalty*self.initial)
        # Match LocalPose.rebuild's 0.98 discount and constant regularization.
        missing = max(0,self.window+1-len(q))
        x = np.concatenate((self.cq[:-1][-missing:] if missing else self.cq[:0],q[-self.window-1:]))
        y = np.concatenate((self.cp[:-1][-missing:] if missing else self.cp[:0],xyz[-self.window-1:]))
        dx,dy = np.diff(x,axis=0),np.diff(y,axis=0)
        weighted = dx.T * (.98**np.arange(len(dx)-1,-1,-1))
        return np.linalg.solve(weighted@dx+self.penalty*np.eye(6),weighted@dy)


def trial(case,pose,methods,models,bank):
    seed = case["seed"]*10+pose
    env = exp.track.environment(case)
    cq,p,cp,states,stamp = exp.track.calibrate(env,case,pose,seed)
    target = exp.track.targets(env,seed,cq[-1])
    sensor = np.random.default_rng([seed,72]).normal(0,.0005,(120,3))
    calibration,check = previous.prior.audit.capture(exp.track.environment(case),case,pose,seed)
    assert stamp==check
    np.testing.assert_allclose(calibration[::20],p,rtol=0,atol=1e-12)
    maps = exp.track.noise.methods(cq,cp,bank,models)
    base = maps["position/zero/1e-05"]
    pack = dict(cal_state=states,cal_xyz=p,cal_stamp=stamp,cal_substeps=calibration,
                target=target,sensor=sensor,cal_q=cq,cal_obs=cp)
    for method in methods:
        assert exp.track.calibrate(env,case,pose,seed)[-1]==stamp
        q,obs = [cq[-1]],[cp[-1]]
        if method=="E120":
            estimator = exp.Estimator(method,models,maps[method],cq,cp)
        elif method==ORIGINAL:
            estimator = exp.Estimator("ridge",None,base,cq,cp)
        else:
            estimator = Fit(method,base,cq,cp)
        prefix = exp.segment(env,estimator,q,obs,target,sensor[:60])
        pack.update({f"{method}_pre_{key}":val for key,val in prefix.items()})
        start = exp.snapshot(env)
        for site in (0,*SITES):
            twin = exp.track.environment(case)
            mujoco.mj_setState(twin.model,twin.data,start,exp.STATE)
            mujoco.mj_forward(twin.model,twin.data)
            previous.prior.tilt(twin,site)
            branch = exp.segment(twin,estimator,q.copy(),obs.copy(),target,sensor[60:])
            pack.update({f"{method}_{site}_{key}":val for key,val in branch.items()})
            np.testing.assert_array_equal(branch["command"][0],pack[f"{method}_0_command"][0])
    return pack


def worker(task):
    jobs,development,methods = task
    torch.set_num_threads(1)
    bank = exp.track.noise.library()
    models = []
    if not development:
        _,loaded,_ = exp.track.front.frozen.old.broad.setup()
        models = [loaded[f"reference_{i}"] for i in range(3)]
    scores = []
    for case,pose in jobs:
        seed = case["seed"]*10+pose
        path = ROOT/"trials"/f"{seed}.npz"
        if not development and path.exists():
            continue
        pack = trial(case,pose,methods,models,bank)
        if development:
            for method in methods:
                for site in SITES:
                    delta = pack[f"{method}_{site}_xyz"]-pack["target"]
                    scores.append(dict(seed=seed,family=case["family"],method=method,joint=site,
                        rmse_mm=float(1000*np.sqrt(np.mean(np.sum(delta**2,axis=1))))))
        else:
            temp = path.with_suffix(".partial.npz")
            np.savez_compressed(temp,**pack)
            temp.replace(path)
    return scores


def run():
    lock()
    (ROOT/"trials").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        selection = ROOT/"selection.json"
        if not selection.exists():
            jobs = [(c,0) for c in read(ROOT/"development.json")]
            chunks = pool.map(worker,[(jobs[i::3],True,list(GRID)) for i in range(3)])
            rows = [r for chunk in chunks for r in chunk]
            assert len(rows)==20*6*len(GRID)
            scores = {m:float(np.mean([r["rmse_mm"] for r in rows if r["method"]==m])) for m in GRID}
            winner = min(GRID,key=lambda k:(scores[k],k))
            save(ROOT/"development_scores.json",rows)
            save(selection,dict(winner=winner,scores=scores,raw_hash=digest(ROOT/"development_scores.json")))
            save(ROOT/"selection_lock.json",dict(selection=digest(selection)))
        assert read(ROOT/"selection_lock.json")["selection"]==digest(selection)
        winner = read(selection)["winner"]
        print("Development selection:",winner,flush=True)
        methods = list(dict.fromkeys(["E120",winner,ORIGINAL,MATCHED]))
        jobs = [(c,p) for c in read(ROOT/"cases.json") for p in range(2)]
        list(pool.map(worker,[(jobs[i::3],False,methods) for i in range(3)]))
    print("Finished all 80 arm–pose cases.",flush=True)


if __name__=="__main__":
    run()
