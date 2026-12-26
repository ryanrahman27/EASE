"""E231. Differential IK using inferred versus model-derived local motion."""
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import known_arm_tracking as prev

ROOT = Path("outputs/ease_calibration_ik_v1")
read, save, digest = prev.read, prev.save, prev.digest
N = 32
# Angles in degrees, tool offset in millimeters. Perturb the controller only.
SCENARIOS = dict(exact=(0,0,0), small=(.5,1,5), moderate=(2,4,20),
                 large=(5,10,50), zeros=(2,0,0), yaw=(0,4,0), tool=(0,0,20))
PASS_MM = 10.
METHODS = ("adaptive","measured","fk")


def verify():
    for p,h in read(ROOT/"lock.json")["files"].items():
        assert digest(p)==h,p


def lock():
    if (ROOT/"lock.json").exists():
        verify()
        return
    original = read(prev.ROOT/"lock.json")["files"]
    selection = prev.base.ROOT/"selection.json"
    assert read(selection)["winner"]=="increment_12_0.0001"
    files = [Path(__file__),Path(prev.__file__),selection,prev.ROOT/"lock.json"]
    cases = []
    for i,(name,(n,*_)) in enumerate(prev.ARMS.items()):
        m = prev.model_for(name)
        full = prev.model_for(name,True)
        files.extend(prev.model_xml(name,True)[1])
        lo,hi = prev.limits(m,n)
        initial = prev.reset(m,name).qpos[:n].copy()
        for k in range(N):
            seed = 2310000+100*i+k
            rng = np.random.default_rng(seed)
            q0 = np.clip(initial+rng.uniform(-.35,.35,n),lo+.15,hi-.15)
            direction = rng.normal(size=3)
            case = dict(seed=seed,arm=name,pose=k,home=q0.tolist(),
                        tool_unit=(direction/np.linalg.norm(direction)).tolist(),
                        joint_sign=rng.choice([-1,1],n).tolist(),yaw_sign=int(rng.choice([-1,1])))
            cases.append(case)
            if k==0:
                _,a = prev.calibration(m,case)
                _,b = prev.calibration(full,case)
                np.testing.assert_allclose(a["cal_path"],b["cal_path"],atol=1e-10,rtol=0)
    for p in files[1:]:
        if p!=prev.ROOT/"lock.json":
            assert digest(p)==original[str(p)],p
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(study="E231",scenarios=SCENARIOS,order=METHODS,
        cases="32 new seeds per fixed E230 design. Uniform +/-0.35 rad around home with 0.15 rad margin. No exclusions. One target, noise stream and set of static model-error directions per pose.",
        task="Same eight probe commands and identical simulator snapshot per pose. Two repeated 60-command XYZ loops at 25 Hz, no midpoint change. Same E230 free-space plant, gravity compensation, collisions off. Shared DLS gain 0.85, damping 0.045, per-joint step cap 0.04 rad and actuator limits.",
        inputs="Adaptive uses E229/E230 incremental ridge (12 transitions, discount .98, lambda .0001). Measured IK uses a model Jacobian at measured q. Both get external XYZ with paired 0.5 mm SD per coordinate. Secondary FK IK uses that model for position too, without sensor noise. Only controller model is perturbed. Adaptive runs once per pose and is reused across scenarios.",
        errors="Per joint model zero angle magnitude (deg) with independent random signs, world yaw magnitude (deg) random sign, tool-center offset norm (mm) in random local direction. Draws fixed across severity. Controller FK and Jacobian use this model from step 1. No change to encoders, targets, physical tool, limits or sensors. Synthetic magnitudes.",
        primary="Adaptive minus measured IK mean absolute XYZ trajectory RMSE in mm over all 120 tracking commands at moderate combined error (2 deg, 4 deg, 20 mm). Equal design means. Negative favors adaptive. Paired 95% percentile bootstrap resampling 32 complete pose bundles within each design 20000 times seed 231.",
        secondary="Report exact models, smaller and larger combined errors, individual moderate components, FK-only IK, paired degradation from exact, second-loop RMSE and absolute pass counts at <=10 mm full-path RMSE. This engineering threshold differs from the relative band in E230. Intervals descriptive outside primary.",
        videos="For exact and moderate, first pose per observed pass/fail combination of adaptive and measured IK within arm. For large, first pose per arm. Both results side by side. Save all underlying command traces including FK-only."))
    files.extend([ROOT/"cases.json",ROOT/"protocol.json"])
    save(ROOT/"lock.json",dict(files={str(p):digest(p) for p in files}))
    print("Locked",len(cases),"poses",flush=True)


class Geometry:
    """Independent controller model. The plant is never edited."""
    def __init__(self,m,case,scenario):
        self.m,self.data = m,mujoco.MjData(m)
        self.site = m.site("tracking_tool").id
        self.body = m.site_bodyid[self.site]
        zero,yaw,offset = SCENARIOS[scenario]
        self.bias = np.deg2rad(zero)*np.array(case["joint_sign"])
        self.R = Rotation.from_euler("z",yaw*case["yaw_sign"],degrees=True).as_matrix()
        self.offset = offset*.001*np.array(case["tool_unit"])
        self.jac = np.empty((3,m.nv))

    def at(self,q):
        m,d = self.m,self.data
        d.qpos[:] = q
        d.qpos[:len(self.bias)] += self.bias
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d)
        point = d.site_xpos[self.site]+d.site_xmat[self.site].reshape(3,3)@self.offset
        mujoco.mj_jac(m,d,self.jac,None,point,self.body)
        return self.R@point, (self.R@self.jac[:,:len(self.bias)]).T

    def check(self,d,exact):
        q = d.qpos.copy()
        x,B = self.at(q)
        if exact:
            jac = np.zeros_like(self.jac)
            mujoco.mj_jacSite(self.m,d,jac,None,self.site)
            np.testing.assert_allclose(x,d.site_xpos[self.site],atol=1e-12,rtol=0)
            np.testing.assert_allclose(B,jac[:,:len(B)].T,atol=1e-12,rtol=0)
        h = np.eye(len(q))[:len(B)]*1e-6
        fd = np.stack([(self.at(q+t)[0]-self.at(q-t)[0])/2e-6 for t in h])
        err = float(np.max(np.abs(B-fd)))
        assert err<1e-8,err
        return err


def conventional(m,d,geo,pack,measured):
    n = len(geo.bias)
    lo,hi = prev.limits(m,n)
    steps = round(.04/m.opt.timestep)
    observed = pack["cal_obs"][-1]
    xyz,state,cmd = [],[],[]
    for i in range(120):
        fk,B = geo.at(d.qpos)
        error = pack["target"][i%60]-(observed if measured else fk)
        delta = B@np.linalg.solve(B.T@B+.045**2*np.eye(3),.85*error)
        d.ctrl[:n] = np.clip(d.qpos[:n]+np.clip(delta,-.04,.04),lo,hi)
        cmd.append(d.ctrl[:n].copy())
        mujoco.mj_step(m,d,nstep=steps)
        mujoco.mj_forward(m,d)
        state.append(d.qpos.copy())
        xyz.append(d.site_xpos[geo.site].copy())
        observed = xyz[-1]+pack["noise"][i]
    return dict(state=np.stack(state),xyz=np.stack(xyz),command=np.stack(cmd))


def run(case,m):
    seed,name = case["seed"],case["arm"]
    n = prev.ARMS[name][0]
    d,p = prev.calibration(m,case)
    p["target"] = prev.targets(m,case,d.qpos[:n])
    p["noise"] = np.random.default_rng([seed,72]).normal(0,.0005,(120,3))
    q,x = p["cal_state"][None,:,:n],p["cal_obs"][None]
    loops = []
    for i in (0,60):
        result,q,x = prev.segment([(m,d)],q,x,p["target"][None],p["noise"][None,i:i+60],"ridge",None)
        loops.append(result)
    for key in loops[0]:
        p["adaptive_"+key] = np.concatenate([r[key][0] for r in loops])
    fd = []
    for scenario in SCENARIOS:
        geo = Geometry(m,case,scenario)
        for method in METHODS[1:]:
            branch,replay = prev.calibration(m,case)
            for key,value in replay.items():
                np.testing.assert_array_equal(value,p[key])
            if method=="measured":
                fd.append(geo.check(branch,scenario=="exact"))
            result = conventional(m,branch,geo,p,method=="measured")
            p.update({f"{method}_{scenario}_{k}":v for k,v in result.items()})
    p["max_jacobian_error"] = max(fd)
    assert all(np.isfinite(v).all() for v in p.values())
    path = ROOT/"trials"/f"{seed}.npz"
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**p)
    tmp.replace(path)


def main():
    lock()
    if "lock" in sys.argv:
        return
    (ROOT/"trials").mkdir(exist_ok=True)
    cases = read(ROOT/"cases.json")
    for name in prev.ARMS:
        m = prev.model_for(name)
        for case in cases:
            if case["arm"]==name and not (ROOT/"trials"/f"{case['seed']}.npz").exists():
                run(case,m)
                if case["pose"]%8==7:
                    print(name,case["pose"]+1,flush=True)
    verify()


if __name__=="__main__":
    main()
