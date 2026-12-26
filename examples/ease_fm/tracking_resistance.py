"""E226: prospective paired test of uninterrupted post-change tracking."""
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from . import online_recovery as old
from . import online_recovery_results as scoring

ROOT = Path("outputs/ease_tracking_resistance_v1")
ANGLES = (0, 30, 60, 90, -60)
METHODS = ("E120", "ridge")
N = old.PHASE
read, save, digest = old.read, old.save, old.digest


def lock():
    if (ROOT/"lock.json").exists():
        return verify()
    old.verify()
    last = read(old.track.ROOT/"protocol.json")
    known = set(sum(last["groups"].values(), [])) | set(read(old.ROOT/"protocol.json")["families"])
    for path in last["archive_catalogs"]:
        for axes in read(path).values():
            if len(axes) == 6:
                known.add("".join(next(k for k,v in old.track.AXIS.items() if axis==v) for axis in axes))
    pool = sorted({"ZY"+"".join(t) for t in itertools.product("XYZ",repeat=4)} - known)
    families = np.random.default_rng(226).permutation(pool)[:20].tolist()
    assert len(set(families)) == 20 and not set(families).intersection(known)
    templates = read(old.track.front.frozen.ROOT/"bodies.json")
    cases = []
    for family_index,family in enumerate(families):
        for body_index in range(4):
            seed=2261000+4*family_index+body_index
            rng=np.random.default_rng(seed)
            template=templates[rng.integers(len(templates))]
            arm=template["arm"].copy()
            for key in ("lengths","masses"):
                arm[key]=(np.array(arm[key])*rng.uniform(.88,1.12,6)).tolist()
            for key in ("strength","damping"):
                arm[key]*=float(rng.uniform(.88,1.12))
            arm.update(family="resistance_"+family,seed=seed,split="held")
            base=np.clip(np.array(template["ik_start"])+rng.uniform(-.12,.12,6),-2.12,2.12)
            second=np.clip(base+.55*rng.choice([-1,1],6)*rng.uniform(.6,1,6),-2.32,2.32)
            cases.append(dict(family=family,seed=seed,arm=arm,homes=[base.tolist(),second.tolist()]))
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(experiment="E226",families=families,excluded_families=sorted(known),
        cohort="20 new six-joint ZY-prefix axis sequences, four new physical parameter draws per family, two poses per body. Keep all 160 paired cases. E225 free-space simulation, controllers, noise distribution and trajectory generator unchanged.",
        intervention="Joint 3 tilts after the first 60 commands, preserving current world link poses. Prespecified primary +60 degrees in the E225 direction. Secondary +30, +90 and -60 degrees; 0 is the matched unchanged trajectory. All branches run another 60 commands at 25 Hz. No event flag or extra probes.",
        matching="Verify identical executed eight-command calibration state and tool travel across E120 and ridge. Within each estimator, every angle forks from the exact same model, integration state and history; common targets and noise draws across all branches. Both estimators run online throughout.",
        endpoint="A case passes when all 60 post-switch five-command trailing Euclidean XYZ RMS errors are at most 3 mm ABOVE the same estimator's time-matched unchanged errors. Use the last four prefix samples at onset. Any breach fails even if subsequently recovered. The sole primary hypothesis uses +60 degrees. Pair pass/fail within case, average equally within family, then across families. Draw 20000 paired whole-family bootstrap samples with seed 226. Evidence for a higher rate requires the two-sided 95% lower bound on E120 minus ridge >0; separately report whether point gain reaches 5 percentage points. Secondary angles descriptive. Report absolute tracking error and uninterrupted absolute 3 mm rates to contextualize relative resistance. No optional stopping.",
        videos="First primary case in each available E120/ridge pass/fail combination. Verified executed-state, side-by-side replay with target, measured tool and relative tracking-error traces."))
    files=[Path(__file__),Path(old.__file__),Path(scoring.__file__),old.ROOT/"lock.json",old.ROOT/"protocol.json",
           ROOT/"protocol.json",ROOT/"cases.json"]
    save(ROOT/"lock.json",{str(p):digest(p) for p in files})


def verify():
    old.verify()
    for path,h in read(ROOT/"lock.json").items():
        assert digest(path)==h,path


def evaluate(case,pose,models,ridge_rule,bank):
    env=old.track.environment(case)
    seed=case["seed"]*10+pose
    cq,p,obs0,states,stamp=old.track.calibrate(env,case,pose,seed)
    target=old.track.targets(env,seed,cq[-1])
    noise=np.random.default_rng([seed,72]).normal(0,.0005,(2*N,3))
    maps=old.track.noise.methods(cq,obs0,bank,models)
    out=dict(target=target,cal_state=states,cal_xyz=p,cal_stamp=stamp,noise=noise,
             travel_mm=1000*np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
    for method in METHODS:
        assert old.track.calibrate(env,case,pose,seed)[-1]==stamp
        estimator=old.Estimator(method,models,maps["E120" if method=="E120" else ridge_rule],cq,obs0)
        q,obs=[cq[-1]],[obs0[-1]]
        pre=old.segment(env,estimator,q,obs,target,noise[:N])
        out.update({f"{method}_pre_{k}":v for k,v in pre.items()})
        start=old.snapshot(env)
        for angle in ANGLES:
            twin=old.track.environment(case)
            mujoco.mj_setState(twin.model,twin.data,start,old.STATE)
            mujoco.mj_forward(twin.model,twin.data)
            np.testing.assert_allclose(twin.data.site_xpos[twin.site],pre["xyz"][-1],rtol=0,atol=1e-12)
            old.change_axis(twin,angle)
            branch=old.segment(twin,estimator,q.copy(),obs.copy(),target,noise[N:])
            out.update({f"{method}_{angle}_{k}":v for k,v in branch.items()})
            np.testing.assert_array_equal(branch["command"][0],out[f"{method}_0_command"][0])
    return out


def run():
    verify()
    torch.set_num_threads(1)
    _,loaded,_=old.track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    bank=old.track.noise.library()
    rule=read(old.track.noise.ROOT/"lock.json")["rules"]["position/zero"]
    folder=ROOT/"trials"
    folder.mkdir(exist_ok=True)
    for case in read(ROOT/"cases.json"):
        for pose in range(2):
            path=folder/f"{case['seed']*10+pose}.npz"
            if path.exists():continue
            pack=evaluate(case,pose,models,rule,bank)
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**pack)
            tmp.replace(path)
    print("Complete:",len(list(folder.glob("*.npz"))),"paired cases",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="run":run()
