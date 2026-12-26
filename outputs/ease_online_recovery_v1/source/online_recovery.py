"""E225: matched post-change settling time of two frozen online estimators."""
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import history_tracking as track
from . import history_tracking_continuation as continuation

ROOT = Path("outputs/ease_online_recovery_v1")
read, save, digest = track.front.read, track.front.save, track.front.digest
PHASE = 60
DT = .04
METHODS = ("E120", "ridge", "exact")
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def lock():
    if (ROOT/"lock.json").exists():
        return verify()
    track.verify()
    known = set(sum(read(track.ROOT/"protocol.json")["groups"].values(), []))
    for path in read(track.ROOT/"protocol.json")["archive_catalogs"]:
        for axes in read(path).values():
            if len(axes)==6:
                known.add("".join(next(k for k,v in track.AXIS.items() if axis==v) for axis in axes))
    pool=["ZY"+"".join(s) for s in itertools.product("XYZ",repeat=4) if "ZY"+"".join(s) not in known]
    families=np.random.default_rng(225).permutation(pool)[:12].tolist()
    assert len(set(families))==12
    templates=read(track.front.frozen.ROOT/"bodies.json")
    cases=[]
    for i,family in enumerate(families):
        for b in range(3):
            seed=2251000+3*i+b
            rng=np.random.default_rng(seed)
            tmpl=templates[rng.integers(len(templates))]
            arm=tmpl["arm"].copy()
            for key in ("lengths","masses"):
                arm[key]=(np.array(arm[key])*rng.uniform(.88,1.12,6)).tolist()
            for key in ("strength","damping"):
                arm[key]*=float(rng.uniform(.88,1.12))
            arm.update(family="recover_"+family,seed=seed,split="held")
            base=np.clip(np.array(tmpl["ik_start"])+rng.uniform(-.12,.12,6),-2.12,2.12)
            second=np.clip(base+.55*rng.choice([-1,1],6)*rng.uniform(.6,1,6),-2.32,2.32)
            cases.append(dict(seed=seed,family=family,arm=arm,homes=[base.tolist(),second.tolist()]))
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(experiment="E225",families=families,conditions=[0,30,60],primary_angle=60,
        cohort="12 previously unused six-joint ZY-prefix families, 3 new arm bodies per family, 2 distinct poses each. E224 gravity-compensated collision-disabled tracking. No model selection, retraining or discarded cases.",
        change="After 60 tracking commands tilt the third hinge axis toward the next cyclic cardinal axis by 60 degrees, with a secondary 30-degree change and 0-degree sham. Re-anchor the hinge rest orientation about its current angle to preserve the world pose of every link and tool. Keep joint positions, velocities and actuator settings. This instantaneous simulator reconfiguration changes local kinematics. Estimators get no event flag or extra probes.",
        pairing="Same eight calibration commands, final simulator state, executed tool travel, target loop and measurement-noise draws within every estimator comparison. Each estimator independently tracks for 60 commands; fork its own identical prefix for all interventions and for map-frozen controls. The target loop repeats for 60 more 40-ms commands. Frozen controls at 0 and 60 degrees retain live Cartesian feedback.",
        estimators="Unmodified E224 online E120 reference ensemble and latest-32 noise-aware ridge regularized to the eight-command ridge initialization. Same damped servo. Exact online Jacobian reference for trackability.",
        endpoint="Primary: mean capped settling time at 60 degrees. At each post step compute 5-command trailing true XYZ RMSE (include four pre-switch samples at onset), compare to synchronized own no-change branch. Settled from the first interval after the LAST excess >3 mm if at least five remaining samples stay inside the band. Score zero if never exceeds; 2.4 s if unresolved by end. This retrospective start time is not a real-time detection delay. Report never-disrupted, recovered-after-disruption and unresolved separately. Also report absolute post RMSE, final five-command RMSE <=10 mm, all time windows, frozen-map and exact controls. A faster-E120 claim requires family-paired 20,000 bootstrap 95% lower bound on ridge-minus-E120 >0 and mean gain >=0.12 s. Video examples first primary both-recovered, each discordant recovery outcome and both-unresolved, adding individual recovery/failure if available."))
    files=[ROOT/"cases.json",ROOT/"protocol.json",Path(__file__),Path(continuation.__file__),
           track.ROOT/"lock.json",track.noise.ROOT/"lock.json"]
    save(ROOT/"lock.json",{str(p):digest(p) for p in files})


def verify():
    track.verify()
    for p,h in read(ROOT/"lock.json").items():
        assert digest(p)==h,p


def change_axis(env, degrees):
    model,data=env.model,env.data
    joint=model.joint("j2").id
    body=model.jnt_bodyid[joint]
    old=model.jnt_axis[joint].copy()
    old_quat=model.body_quat[body].copy()
    before_xyz=data.xpos.copy()
    before_rot=data.xmat.copy()
    world_axis=data.xaxis[joint].copy()
    if degrees:
        assert not np.any(model.jnt_pos[joint])
        a=np.deg2rad(degrees)
        new=np.cos(a)*old+np.sin(a)*np.roll(old,1)
        qadr=model.jnt_qposadr[joint]
        q=data.qpos[qadr]-model.qpos0[qadr]
        orientation=Rotation.from_quat(old_quat,scalar_first=True)*Rotation.from_rotvec(old*q)*Rotation.from_rotvec(-new*q)
        model.body_quat[body]=orientation.as_quat(scalar_first=True)
        model.jnt_axis[joint]=new
        mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.xpos,before_xyz,atol=1e-11,rtol=0)
    np.testing.assert_allclose(data.xmat,before_rot,atol=1e-11,rtol=0)
    np.testing.assert_allclose(data.xaxis[joint]@world_axis,np.cos(np.deg2rad(degrees)),atol=1e-11)
    return old,old_quat


def snapshot(env):
    out=np.empty(mujoco.mj_stateSize(env.model,STATE))
    mujoco.mj_getState(env.model,env.data,out,STATE)
    return out


class Estimator:
    def __init__(self,method,reference,initial,cal_q,cal_xyz):
        self.method=method
        self.reference=reference
        self.initial=initial
        self.calibration=[(dq,np.r_[dx,0.,0.,0.]) for dq,dx in zip(np.diff(cal_q,axis=0),np.diff(cal_xyz,axis=0))]

    def estimate(self,env,q,xyz):
        if self.method=="exact":
            return env.jacobian()[:3].T
        if len(q)==1:
            return self.initial
        x,y=np.array(q[-33:]),np.array(xyz[-33:])
        if self.method=="E120":
            history=[(dq,np.r_[dx,0.,0.,0.]) for dq,dx in zip(np.diff(x,axis=0),np.diff(y,axis=0))]
            return track.predict_online((self.calibration+history)[-32:],self.reference)
        x-=x.mean(axis=0)
        y-=y.mean(axis=0)
        lam=continuation.STRENGTH
        return np.linalg.solve(x.T@x+lam*np.eye(6),x.T@y+lam*self.initial)


def segment(env,estimator,q,obs,targets,noise,fixed=None):
    records={k:[] for k in ("xyz","state","command","prediction_error","map_error")}
    for target,eps in zip(targets,noise):
        J=estimator.estimate(env,q,obs) if fixed is None else fixed
        position=env.data.site_xpos[env.site].copy()
        records["map_error"].append(np.linalg.norm(J-env.jacobian()[:3].T))
        command=J@np.linalg.solve(J.T@J+.045**2*np.eye(3),.85*(target-obs[-1]))
        env.data.ctrl[:6]=np.clip(q[-1]+np.clip(command,-.04,.04),-2.5,2.5)
        env.data.ctrl[6:]=0
        records["command"].append(env.data.ctrl[:6].copy())
        mujoco.mj_step(env.model,env.data,nstep=20)
        mujoco.mj_forward(env.model,env.data)
        actual=env.data.site_xpos[env.site].copy()
        after=env.data.qpos[:6].copy()
        records["prediction_error"].append(1000*np.linalg.norm((after-q[-1])@J-(actual-position)))
        records["state"].append(env.data.qpos.copy())
        records["xyz"].append(actual)
        q.append(after)
        obs.append(actual+eps)
    return {k:np.array(v) for k,v in records.items()}


def evaluate(case,pose,models,bank,rules):
    env=track.environment(case)
    seed=case["seed"]*10+pose
    cal_q,cal_xyz,cal_obs,cal_state,stamp=track.calibrate(env,case,pose,seed)
    target=track.targets(env,seed,cal_q[-1])
    sensor=np.random.default_rng([seed,72]).normal(0,.0005,(2*PHASE,3))
    maps=track.noise.methods(cal_q,cal_obs,bank,models)
    pack=dict(target=target,cal_xyz=cal_xyz,cal_state=cal_state,cal_stamp=stamp,
              sensor=sensor,travel_mm=1000*np.linalg.norm(np.diff(cal_xyz,axis=0),axis=1).sum())
    for method in METHODS:
        assert track.calibrate(env,case,pose,seed)[-1]==stamp
        initial=maps["E120" if method=="E120" else rules["position/zero"]]
        est=Estimator(method,models,initial,cal_q,cal_obs)
        q,obs=[cal_q[-1]],[cal_obs[-1]]
        pre=segment(env,est,q,obs,target,sensor[:PHASE])
        pack.update({f"{method}_pre_{k}":v for k,v in pre.items()})
        start=snapshot(env)
        unmodified=est.estimate(env,q,obs)
        hinge=env.model.joint("j2").id
        body=env.model.jnt_bodyid[hinge]
        original_axis=env.model.jnt_axis[hinge].copy()
        original_quat=env.model.body_quat[body].copy()
        for deg,freeze in [(0,False),(30,False),(60,False)]+([] if method=="exact" else [(0,True),(60,True)]):
            env.model.jnt_axis[hinge]=original_axis
            env.model.body_quat[body]=original_quat
            mujoco.mj_setState(env.model,env.data,start,STATE)
            mujoco.mj_forward(env.model,env.data)
            np.testing.assert_allclose(env.data.site_xpos[env.site],pre["xyz"][-1],atol=1e-12,rtol=0)
            change_axis(env,deg)
            name=f"{method}_{deg}"+("_fixed" if freeze else "")
            data=segment(env,est,q.copy(),obs.copy(),target,sensor[PHASE:],unmodified if freeze else None)
            pack.update({f"{name}_{k}":v for k,v in data.items()})
            if method!="exact":
                np.testing.assert_array_equal(data["command"][0],pack[f"{method}_0_command"][0])
            if freeze:
                np.testing.assert_array_equal(data["state"][0],pack[f"{method}_{deg}_state"][0])
        env.model.jnt_axis[hinge]=original_axis
        env.model.body_quat[body]=original_quat
    return pack


def run():
    verify()
    torch.set_num_threads(1)
    _,loaded,_=track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    rules=read(track.noise.ROOT/"lock.json")["rules"]
    bank=track.noise.library()
    folder=ROOT/"trials"
    folder.mkdir(exist_ok=True)
    for case in read(ROOT/"cases.json"):
        for pose in range(2):
            path=folder/f"{case['seed']*10+pose}.npz"
            if path.exists():continue
            pack=evaluate(case,pose,models,bank,rules)
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**pack)
            tmp.replace(path)
    print("Completed",len(list(folder.glob("*.npz"))),"paired cases",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="run":run()
