"""E225 secondary common-state handoff and recovery-band sensitivity."""
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from . import online_recovery as exp
from . import online_recovery_results as analysis

ROOT=exp.ROOT


def lock():
    exp.save(ROOT/"handoff_lock.json",dict(source=exp.digest(__file__),cohort=exp.digest(ROOT/"cases.json"),
        protocol="Secondary test fixed before inspecting recovery scores. Replay each E225 exact-controller prefix and use its measured 60 tracking transitions to initialize both estimators without parameter updates. Fork at the identical simulator state for unchanged and 60-degree interventions. The same noisy observations and initial calibration maps are available to both estimators. Only the reference prefix driver uses exact kinematics. Apply the primary 3-mm settling definition and whole-family bootstrap. Separately show 1-mm and 5-mm band sensitivity for main and common-state comparisons."))


def run():
    exp.verify()
    spec=exp.read(ROOT/"handoff_lock.json")
    assert spec["source"]==exp.digest(__file__) and spec["cohort"]==exp.digest(ROOT/"cases.json")
    torch.set_num_threads(1)
    _,loaded,_=exp.track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    bank=exp.track.noise.library()
    ridge_rule=exp.read(exp.track.noise.ROOT/"lock.json")["rules"]["position/zero"]
    folder=ROOT/"handoffs"
    folder.mkdir(exist_ok=True)
    for case in exp.read(ROOT/"cases.json"):
        for pose in range(2):
            seed=case["seed"]*10+pose
            path=folder/f"{seed}.npz"
            if path.exists():continue
            env=exp.track.environment(case)
            cq,_,cp,_,stamp=exp.track.calibrate(env,case,pose,seed)
            target=exp.track.targets(env,seed,cq[-1])
            sensor=np.random.default_rng([seed,72]).normal(0,.0005,(2*exp.PHASE,3))
            q,obs=[cq[-1]],[cp[-1]]
            prefix=exp.segment(env,exp.Estimator("exact",None,None,cq,cp),q,obs,target,sensor[:exp.PHASE])
            state=exp.snapshot(env)
            maps=exp.track.noise.methods(cq,cp,bank,models)
            pack=dict(target=target,cal_stamp=stamp,prefix_state=prefix["state"],prefix_xyz=prefix["xyz"],
                      switch_state=state)
            for method in ("E120","ridge"):
                est=exp.Estimator(method,models,maps["E120" if method=="E120" else ridge_rule],cq,cp)
                pack[method+"_pre_xyz"]=prefix["xyz"]
                for deg in (0,60):
                    twin=exp.track.environment(case)
                    mujoco.mj_setState(twin.model,twin.data,state,exp.STATE)
                    mujoco.mj_forward(twin.model,twin.data)
                    np.testing.assert_allclose(twin.data.site_xpos[twin.site],prefix["xyz"][-1],atol=1e-12)
                    exp.change_axis(twin,deg)
                    branch=exp.segment(twin,est,q.copy(),obs.copy(),target,sensor[exp.PHASE:])
                    for k,v in branch.items():pack[f"{method}_{deg}_{k}"]=v
                np.testing.assert_array_equal(pack[method+"_60_command"][0],pack[method+"_0_command"][0])
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**pack)
            tmp.replace(path)


def analyze():
    families=exp.read(ROOT/"protocol.json")["families"]
    rows=[]
    for c in exp.read(ROOT/"cases.json"):
        for pose in range(2):
            seed=c["seed"]*10+pose
            with np.load(ROOT/"trials"/f"{seed}.npz") as main,np.load(ROOT/"handoffs"/f"{seed}.npz") as equal:
                assert main["cal_stamp"]==equal["cal_stamp"]
                np.testing.assert_array_equal(main["exact_pre_state"],equal["prefix_state"])
                np.testing.assert_array_equal(main["exact_pre_xyz"],equal["prefix_xyz"])
                r=dict(seed=seed,family=c["family"])
                for name,v in (("main",main),("shared",equal)):
                    for m in ("E120","ridge"):
                        stats=analysis.metrics(v,m,60)
                        r[name+m]=stats
                        excess=np.array(stats["excess_mm"])
                        # Shifting the series changes only the tolerance of the same settling definition.
                        for band in (1,3,5):
                            r[f"{name}_{m}_{band}"]=analysis.settle(excess+(analysis.BAND-band))[1]
                rows.append(r)
    draw=np.random.default_rng(225).integers(12,size=(20000,12))
    results={}
    for setting in ("main","shared"):
        for band in (1,3,5):
            def family_means(m):
                return np.array([np.mean([r[f"{setting}_{m}_{band}"] for r in rows if r["family"]==f]) for f in families])
            e,b=family_means("E120"),family_means("ridge")
            gain=b-e
            results[f"{setting}_{band}"]=dict(E120=e.mean(),ridge=b.mean(),gain=gain.mean(),
                interval=np.percentile(gain[draw].mean(axis=1),[2.5,97.5]).tolist())
    exp.save(ROOT/"handoff_results.json",dict(results=results,rows=rows))
    print(results,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="run":run()
    else:analyze()
