"""E233. Shared settings for six- and seven-axis Cartesian tracking."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
import sys
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from . import travel_ik as prior
from . import efficient_ik_assets as assets

ROOT = Path("outputs/ease_efficient_ik_v1")
prev = prior.prev
save,read,digest = prior.save,prior.read,prior.digest
FAMILIAR = ("PiperX","OpenArm","Panda","Kinova")
EXTERNAL = ("UR5e","iiwa14")
for name,n in zip(EXTERNAL,[6,7]):
    prev.ARMS[name] = (n,assets.ROOT/assets.FILES[name],"attachment_site",0.)
GRID = list(itertools.product((.65,.85,1.,1.15,1.35),(.025,.055,.095,.15),(0.,.25,.45)))
METHODS = ("short","memory","measured")
ORIGINAL = prior.ROOT/"accuracy_first"/"selection.json"


def model_for(name,visuals=False):
    if name in FAMILIAR:
        return prev.model_for(name,visuals)
    path = prev.ARMS[name][1]
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir",str((path.parent/"assets").resolve()))
    root.find(".//site[@name='attachment_site']").set("name","tracking_tool")
    for b in root.findall(".//worldbody//body"):
        b.set("gravcomp","1")
        for g in b.findall("geom"):
            g.set("contype","0")
            g.set("conaffinity","0")
            if not visuals:
                b.remove(g)
    if not visuals:
        root.remove(root.find("asset"))
        for g in root.iter():
            g.attrib.pop("material",None)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    assert m.nq==m.nu==prev.ARMS[name][0]
    np.testing.assert_array_equal(m.actuator_trnid[:,0],np.arange(m.nu))
    assert np.all(m.jnt_type==mujoco.mjtJoint.mjJNT_HINGE)
    return m


def new_case(arm,i):
    n = prev.ARMS[arm][0]
    m = model_for(arm)
    lo,hi = prev.limits(m,n)
    seed = 2330000+100*(FAMILIAR+EXTERNAL).index(arm)+i
    rng = np.random.default_rng(seed)
    init = np.clip(prev.reset(m,arm).qpos[:n]+rng.uniform(-.35,.35,n),lo+.15,hi-.15)
    v = rng.normal(size=3)
    c = dict(arm=arm,seed=seed,pose=i,home=init.tolist(),tool_unit=(v/np.linalg.norm(v)).tolist(),
             yaw_sign=int(rng.choice([-1,1])),joint_sign=rng.choice([-1,1],n).tolist())
    d,_ = prev.calibration(m,c)
    c["path_hash"] = prev.base.exp.track.checksum(prior.targets(m,c,d.qpos[:n]))
    return c


def response(p,n):
    q = p["cal_state"][:,:n]
    u = p["cal_commands"]-q[:-1]
    v = np.diff(q,axis=0)
    # Avoid large inverse gains when the probes barely moved a joint.
    return np.clip(((u*v).sum(axis=0)+.5e-6)/((u*u).sum(axis=0)+1e-6),.15,1.15)


class Motion:
    def __init__(self,n):
        self.n = n
        self.G = np.eye(n)*1e-4
        self.C = np.zeros((n,3))

    def update(self,q,x,t):
        u = q[t,:self.n]-q[t-2,:self.n]
        v = x[t]-x[t-2]
        self.G *= .96
        self.G += np.outer(u,u)
        self.G.flat[::self.n+1] += 4e-6
        self.C *= .96
        self.C += np.outer(u,v)


def rollout(trial,method,setting,scenario="moderate"):
    m,p,n = trial.m,trial.pack,trial.n
    gain,damping,smooth = setting
    d = mujoco.MjData(m)
    mujoco.mj_setState(m,d,p["cal_snapshot"],prev.base.exp.STATE)
    mujoco.mj_forward(m,d)
    np.testing.assert_array_equal(d.qpos,p["cal_state"][-1])
    q = np.empty((129,m.nq))
    obs = np.empty((129,3))
    q[:9],obs[:9] = p["cal_state"],p["cal_obs"]
    xyz,commands = np.empty((120,3)),np.empty((120,n))
    scale = response(p,n)
    reg = (damping*np.mean(scale))**2*np.eye(3)
    previous = np.zeros(n)
    if method=="memory":
        fit = Motion(n)
        for k in range(2,8):
            fit.update(q,obs,k)
    for t in range(8,128):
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


def develop(arm):
    m = model_for(arm)
    for c in prior.cohort(arm,"development"):
        path = ROOT/"development"/f"{c['seed']}.json"
        if path.exists():
            continue
        trial = prior.Trial(m,c)
        row = dict(arm=arm,seed=c["seed"])
        for method in METHODS:
            row[method] = []
            for setting in GRID:
                r = rollout(trial,method,setting)
                row[method].append([prior.rmse(r["xyz"],trial.pack["target"]),r["travel"]])
        save(path,row)
        if c["pose"]%4==3:
            print(arm,c["pose"]+1,flush=True)


if __name__=="__main__":
    prior.verify(True)
    if "check" in sys.argv:
        for arm in EXTERNAL:
            a,b = model_for(arm),model_for(arm,True)
            c = new_case(arm,0)
            _,p = prev.calibration(a,c)
            _,f = prev.calibration(b,c)
            np.testing.assert_allclose(p["cal_path"],f["cal_path"],rtol=0,atol=1e-9)
            print(arm,a.nq,response(p,a.nq))
    else:
        (ROOT/"development").mkdir(exist_ok=True)
        meta = dict(file=digest(__file__),grid=[list(g) for g in GRID],methods=list(METHODS),
                    split="E232 development cases only. All methods use the same three-factor grid. Moderate model errors for measured IK.")
        if (ROOT/"dev_lock.json").exists():
            assert read(ROOT/"dev_lock.json")==meta
        else:
            save(ROOT/"dev_lock.json",meta)
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(develop,FAMILIAR))
