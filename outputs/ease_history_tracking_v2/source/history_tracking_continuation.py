"""Secondary E224 check with shared online updates after the eight-command decision."""
import sys

import mujoco
import numpy as np

from . import history_tracking as study

ROOT=study.ROOT
STRENGTH=1e-4


def update_rollout(env, initial, target, noise, start_observation):
    q=[env.data.qpos[:6].copy()]
    xyz=[start_observation]
    measured=[]
    states=[]
    for i,desired in enumerate(target):
        motion=initial
        if i:
            x=np.array(q[-33:])
            y=np.array(xyz[-33:])
            x-=x.mean(axis=0)
            y-=y.mean(axis=0)
            motion=np.linalg.solve(x.T@x+STRENGTH*np.eye(6),x.T@y+STRENGTH*initial)
        dq=motion@np.linalg.solve(motion.T@motion+.045**2*np.eye(3),.85*(desired-xyz[-1]))
        env.data.ctrl[:6]=np.clip(q[-1]+np.clip(dq,-.04,.04),-2.5,2.5)
        env.data.ctrl[6:]=0
        mujoco.mj_step(env.model,env.data,nstep=20)
        mujoco.mj_forward(env.model,env.data)
        p=env.data.site_xpos[env.site].copy()
        q.append(env.data.qpos[:6].copy())
        xyz.append(p+noise[i])
        measured.append(p)
        states.append(env.data.qpos.copy())
    return np.array(measured),np.array(states)


def run():
    lock=study.front.read(ROOT/"continuation_lock.json")
    assert lock["source"]==study.front.digest(__file__)
    bank=study.noise.library()
    rules=study.front.read(study.noise.ROOT/"lock.json")["rules"]
    rows=[]
    folder=ROOT/"continuation"
    folder.mkdir(exist_ok=True)
    for case in study.front.read(ROOT/"cases.json"):
        if case["split"]!="held":continue
        env=study.environment(case)
        for pose in range(3):
            seed=case["seed"]*10+pose
            with np.load(ROOT/"held"/f"{seed}.npz") as primary:
                q,p,obs,_,stamp=study.calibrate(env,case,pose,seed)
                assert stamp==str(primary["calibration_hash"])
                maps=study.noise.methods(q,obs,bank,[])
                a,b=maps[rules["position/zero"]],maps[rules["position/prototype"]]
                w=study.WEIGHTS[int(primary["choice"])]
                j0={"learned":(1-w)*a+w*b,"reuse":a if primary["mismatch"]>study.shift.CUTOFF else b,"ridge":a}
                sensor=np.random.default_rng([seed,72]).normal(0,.0005,(study.STEPS,3))
                target=primary["target"]
                out={}
                scores={}
                for method,initial in j0.items():
                    assert study.calibrate(env,case,pose,seed)[-1]==stamp
                    measured,states=update_rollout(env,initial,target,sensor,obs[-1])
                    np.testing.assert_allclose(states[0],primary["qpos_"+method][1],atol=1e-12,rtol=0)
                    scores[method]=float(1000*np.sqrt(np.mean(np.sum((measured-target)**2,axis=1))))
                    out["xyz_"+method]=measured
                    out["qpos_"+method]=states
                np.savez_compressed(folder/f"{seed}.npz",**out)
                rows.append(dict(seed=seed,family=case["family"],pose=pose,scores=scores))
    families=study.front.read(ROOT/"protocol.json")["groups"]["held"]
    draws=np.random.default_rng(224).integers(12,size=(20000,12))
    delta=np.array([np.mean([r["scores"]["reuse"]-r["scores"]["learned"] for r in rows if r["family"]==f]) for f in families])
    mm={k:np.mean([r["scores"][k] for r in rows]) for k in j0}
    result=dict(mean_mm=mm,gain_mm=delta.mean(),relative_percent=100*delta.mean()/mm["reuse"],
                interval_mm=np.percentile(delta[draws].mean(axis=1),[2.5,97.5]).tolist(),per_episode=rows)
    study.front.save(ROOT/"continuation.json",result)
    print(mm,result["interval_mm"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        study.front.save(ROOT/"continuation_lock.json",dict(source=study.front.digest(__file__),
            protocol="Secondary pre-analysis tracking control. Keep the model and E223 decisions frozen, then give both the same online analytical update. Fit centered measured absolute XYZ vs joints on the latest 32 executed tracking transitions, regularized to the original eight-command map at fixed strength 0.0001 rad^2. The first action must reproduce its calibration-only branch. Preserve the native ridge-initialized control, all paired outcomes and executed states. No tuning on test data."))
    else:run()
