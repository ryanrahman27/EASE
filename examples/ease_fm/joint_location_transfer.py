"""E227 paired hinge-location transfer with frozen E225/E226 estimators."""
import itertools
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import tracking_resistance as previous
from . import tracking_resistance_verify as audit

ROOT = Path("outputs/ease_joint_location_transfer_v1")
JOINTS = (1,2,3,4,5,6)
PRIMARY = (1,2,4,5,6)
old = previous.old
read,save,digest = previous.read,previous.save,previous.digest


def tilt(env, site):
    """One +60 degree local hinge change. Site 0 is the unmodified fork."""
    if site == 0:
        return
    model,data=env.model,env.data
    j=model.joint(f"j{site-1}").id
    b=model.jnt_bodyid[j]
    original=model.jnt_axis[j].copy()
    tangent=np.roll(original,1)
    assert abs(original@tangent)<1e-12 and not np.any(model.jnt_pos[j])
    direction=.5*original+np.sin(np.pi/3)*tangent
    xyz,rot,world_axis=data.xpos.copy(),data.xmat.copy(),data.xaxis[j].copy()
    addr=model.jnt_qposadr[j]
    q=data.qpos[addr]-model.qpos0[addr]
    orientation=Rotation.from_quat(model.body_quat[b],scalar_first=True)
    orientation=orientation*Rotation.from_rotvec(original*q)*Rotation.from_rotvec(-direction*q)
    model.body_quat[b]=orientation.as_quat(scalar_first=True)
    model.jnt_axis[j]=direction
    mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.xpos,xyz,atol=1e-11,rtol=0)
    np.testing.assert_allclose(data.xmat,rot,atol=1e-11,rtol=0)
    np.testing.assert_allclose(data.xaxis[j]@world_axis,.5,atol=1e-11,rtol=0)


def lock():
    if (ROOT/"lock.json").exists():
        return verify()
    previous.verify()
    prior=read(previous.ROOT/"protocol.json")
    used=set(prior["families"])|set(prior["excluded_families"])
    rng=np.random.default_rng(227)
    def available(prefix):
        return sorted({prefix+"".join(t) for t in itertools.product("XYZ",repeat=4)}-used)
    familiar_prefix=available("ZY")
    assert len(familiar_prefix)==4
    other=rng.permutation(available("ZX"))[:16].tolist()
    families=rng.permutation(familiar_prefix+other).tolist()
    assert len(set(families))==20 and set(families).isdisjoint(used)
    templates=read(old.track.front.frozen.ROOT/"bodies.json")
    cases=[]
    for i,family in enumerate(families):
        for b in range(3):
            seed=2271000+3*i+b
            gen=np.random.default_rng(seed)
            template=templates[gen.integers(len(templates))]
            arm=template["arm"].copy()
            for key in ("lengths","masses"):
                arm[key]=(np.array(arm[key])*gen.uniform(.88,1.12,6)).tolist()
            for key in ("strength","damping"):
                arm[key]*=float(gen.uniform(.88,1.12))
            arm.update(family="location_"+family,seed=seed,split="held")
            base=np.clip(np.array(template["ik_start"])+gen.uniform(-.12,.12,6),-2.12,2.12)
            second=np.clip(base+.55*gen.choice([-1,1],6)*gen.uniform(.6,1,6),-2.32,2.32)
            cases.append(dict(seed=seed,family=family,arm=arm,homes=[base.tolist(),second.tolist()]))
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(experiment="E227",families=families,excluded_families=sorted(used),
        primary_sites=PRIMARY,reference_site=3,
        design="20 fresh six-joint axis sequences absent from the E226 cohort and its exclusion registry. Use all four remaining ZY-prefix layouts plus 16 new ZX-prefix layouts sampled before scoring. Three new physical parameter draws and two starting poses per family. 120 paired cases per site. Reuse the E226 simulator, target, noise, servo and frozen estimators; each continues updating.",
        intervention="After 60 tracking commands, independently tilt each of the six hinges by +60 degrees toward its next cyclic local cardinal axis. Preserve current link poses and velocities in joint coordinates. Run an unchanged fork and all six site forks from the identical pre-change state for that estimator. No event cue or extra probes. Same target and sensor-noise draws across the two estimators and all locations.",
        endpoint="Pass iff every post-change five-command rolling XYZ RMSE is at most 3 mm above the same estimator's own time-matched unchanged RMSE for the entire 2.4 s. Any breach fails. Primary: equally weighted paired pass-rate difference over five previously untested joints (1,2,4,5,6), bodies, poses and families. Joint 3 is a within-cohort reference excluded from this primary. No held-case exclusions or tuning.",
        inference="20000 paired bootstrap draws of 20 whole families with seed 227; preserve every body, pose and site within family. Support an average advantage if the two-sided 95% lower bound exceeds zero; separately report if point gain >=5 percentage points. Per-joint descriptive intervals; additionally give five Bonferroni-adjusted 99% intervals for secondary new-site comparisons. Record absolute tracking performance and a shared-reference diagnostic.",
        audit="Replay and verify both 160-substep calibration paths for every pose; align calibration hashes to scored archives. Independently compile and validate each changed hinge at one locked pose per family. Save native executed states, commands, tool trajectories and per-case results. Render the first instance of each available paired pass/fail outcome at new sites in joint-major order; add first E120 pass and first failure per remaining site when available, retaining ridge labels."))
    files=[Path(__file__),ROOT/"cases.json",ROOT/"protocol.json",previous.ROOT/"lock.json",
           Path(previous.__file__),Path(audit.__file__)]
    save(ROOT/"lock.json",{str(p):digest(p) for p in files})


def verify():
    previous.verify()
    for p,h in read(ROOT/"lock.json").items():
        assert digest(p)==h,p


def run():
    verify()
    torch.set_num_threads(1)
    _,loaded,_=old.track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    rule=read(old.track.noise.ROOT/"lock.json")["rules"]["position/zero"]
    bank=old.track.noise.library()
    folder=ROOT/"trials"
    folder.mkdir(exist_ok=True)
    # The previous fork runner labels branches by intervention ID. In E227 that
    # ID is a one-based site. Only the intervention and its branch IDs change.
    with patch.object(previous,"ANGLES",(0,*JOINTS)),patch.object(old,"change_axis",tilt):
        for c in read(ROOT/"cases.json"):
            for p in range(2):
                path=folder/f"{c['seed']*10+p}.npz"
                if path.exists():continue
                pack=previous.evaluate(c,p,models,rule,bank)
                tmp=path.with_suffix(".partial.npz")
                np.savez_compressed(tmp,**pack)
                tmp.replace(path)
    print("Completed paired cases",len(list(folder.glob("*.npz"))),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="run":run()
