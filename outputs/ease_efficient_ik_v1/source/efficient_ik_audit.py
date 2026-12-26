"""Independent augmented least-squares and geometric command reconstruction for E233."""
from pathlib import Path
import platform
import shutil

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import efficient_ik_test as test

study,ROOT = test.study,test.ROOT


def reconstruct(m,case,p,key,setting):
    tag = key.split("_")[0]
    n = m.nu if case["arm"] in study.EXTERNAL else study.prev.ARMS[case["arm"]][0]
    state = np.vstack((p["cal_state"],p[key+"_state"]))
    q = state[:,:n]
    x = np.vstack((p["cal_obs"],p[key+"_xyz"]+p["noise"]))
    gap = p["cal_commands"]-q[:8]
    y = np.diff(q[:9],axis=0)
    scale = np.clip((np.diag(gap.T@y)+.5e-6)/(np.diag(gap.T@gap)+1e-6),.15,1.15)
    lo,hi = study.prev.limits(m,n)
    gain,damping,smooth = setting
    assert smooth==0
    d = mujoco.MjData(m)
    tcp = m.site("tracking_tool").id
    errors = []
    for t in range(8,128):
        if tag in ("short","memory"):
            lag = 2 if tag=="memory" else 1
            times = np.arange(2 if lag==2 else max(1,t-11),t+1)
            w = (.96 if lag==2 else .98)**((t-times[:,None])/2)
            A = np.vstack([w*(q[times]-q[times-lag]),.01*np.eye(n)])
            V = np.vstack([w*(x[times]-x[times-lag]),np.zeros((n,3))])
            B = np.linalg.lstsq(A,V,rcond=None)[0]
        else:
            d.qpos[:] = state[t]
            wrong = tag=="measured"
            if wrong:
                d.qpos[:n] += np.deg2rad(2)*np.array(case["joint_sign"])
            mujoco.mj_forward(m,d)
            tip = d.site_xpos[tcp].copy()
            if wrong:
                tip += .02*(d.site_xmat[tcp].reshape(3,3)@case["tool_unit"])
            B = np.cross(d.xaxis[:n],tip-d.xanchor[:n])
            if wrong:
                B = Rotation.from_euler("z",case["yaw_sign"]*4,degrees=True).apply(B)
        L = np.vstack([B.T*scale,damping*np.mean(scale)*np.eye(n)])
        delta = np.linalg.lstsq(L,np.r_[gain*(p["target"][t-8]-x[t]),np.zeros(n)],rcond=None)[0]
        expected = np.clip(q[t]+np.clip(delta,-.04,.04),lo,hi)
        errors.append(float(np.max(np.abs(expected-p[key+"_command"][t-8]))))
    assert max(errors)<1e-10,(key,max(errors))
    return max(errors)


def main():
    test.verify()
    settings = test.read(ROOT/"selection.json")
    rows = {r["seed"]:r for r in test.read(ROOT/"per_episode.json")}
    cases = test.read(ROOT/"cases.json")
    audits = []
    for arm in test.ARMS:
        m = study.model_for(arm)
        for c in cases:
            if c["arm"]!=arm:
                continue
            path = ROOT/"trials"/f"{c['seed']}.npz"
            assert test.digest(path)==rows[c["seed"]]["sha256"]
            with np.load(path) as z:
                p = dict(z)
            trial = study.prior.Trial(m,c)
            for key,ref in trial.pack.items():
                np.testing.assert_array_equal(p[key],ref)
            errors = {k:reconstruct(m,c,p,f"{k}_{v['main']}",v["setting"]) for k,v in settings.items()}
            errors["exact"] = reconstruct(m,c,p,"exact",settings["measured"]["setting"])
            audits.append(dict(seed=c["seed"],errors=errors))
        print(arm,"verified",flush=True)
    test.save(ROOT/"command_audit.json",dict(rows=audits,commands=4*len(audits)*120,
        max_rad=max(max(a["errors"].values()) for a in audits)))
    source = ROOT/"source"
    source.mkdir(exist_ok=True)
    for file in [*Path(__file__).parent.glob("efficient_ik*.py"),Path(study.prev.__file__),Path(study.prior.__file__),
                 Path(study.prior.old.__file__),Path(__file__).with_name("known_arm_tracking_video.py")]:
        shutil.copyfile(file,source/file.name)
    test.save(ROOT/"runtime.json",dict(python=platform.python_version(),mujoco=mujoco.__version__,numpy=np.__version__))


if __name__=="__main__":
    main()
