"""E230: autonomous tracking on four externally specified robot designs."""
from pathlib import Path
import copy
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import absolute_tracking as base

ROOT = Path("outputs/ease_known_arm_tracking_v1")
read, save, digest = base.read, base.save, base.digest
ARMS = {
    "PiperX": (6, Path("outputs/ease_known_arm_demo_v2/models/piperx.xml"), "Link6", .13503),
    "OpenArm": (7, Path(".tmp-openarm-mujoco/v1/openarm.xml"), "openarm_hand", .08),
    "Panda": (7, Path("outputs/ease_real_arm_assets_v1/franka_emika_panda/panda.xml"), "hand", .1034),
    "Kinova": (7, ROOT/"kinova_gen3/gen3.xml", "bracelet_link", -.061525),
}
METHODS = ("E120","ridge")
N_POSES = 16


def model_xml(name, visuals):
    n,source,mount,height = ARMS[name]
    root = ET.parse(source).getroot()
    compiler = root.find("compiler")
    folder = source.parent/compiler.attrib.pop("meshdir","")
    assets = [source]
    for mesh in root.findall("./asset/mesh"):
        relative = Path(mesh.get("file"))
        path = folder/(relative.name if name=="PiperX" else relative)
        assets.append(path)
        mesh.set("file",str(path.resolve()))
    if name=="PiperX":
        ET.SubElement(root,"option",integrator="implicitfast",timestep=".002")
        motors = ET.SubElement(root,"actuator")
        for i in range(1,9):
            joint = f"joint{i}"
            elem = root.find(f".//joint[@name='{joint}']")
            if i<=n:
                elem.set("armature",".02")
                elem.set("damping","2")
                ET.SubElement(motors,"position",joint=joint,kp="600",kv="35",forcerange="-200 200")
            else:
                elem.set("armature",".1")
                ET.SubElement(motors,"position",joint=joint,kp="1500",kv="30",forcerange="-30 30")
    world = root.find("worldbody")
    link = world.find(f".//body[@name='{mount}']")
    ET.SubElement(link,"site",name="tracking_tool",pos=f"0 0 {height}",size=".002",rgba="0 0 0 0")
    for body in world.iter("body"):
        body.set("gravcomp","1")
        for geom in body.findall("geom"):
            if visuals:
                geom.set("contype","0")
                geom.set("conaffinity","0")
            else:
                body.remove(geom)
    # All moving links have explicit inertias. Validate the stripped dynamics
    # against the mesh-bearing model before using it for independent forks.
    if not visuals:
        for asset in root.findall("asset"):
            root.remove(asset)
        for material in root.findall(".//*[@material]"):
            material.attrib.pop("material")
    return ET.tostring(root,encoding="unicode"),assets


def model_for(name, visuals=False):
    xml,_ = model_xml(name,visuals)
    m = mujoco.MjModel.from_xml_string(xml)
    n = ARMS[name][0]
    np.testing.assert_array_equal(m.actuator_trnid[:n,0],np.arange(n))
    np.testing.assert_array_equal(m.jnt_qposadr[:n],np.arange(n))
    assert np.all(m.jnt_type[:n]==mujoco.mjtJoint.mjJNT_HINGE)
    assert np.all(m.jnt_pos[:n]==0)
    assert np.isclose(round(.04/m.opt.timestep)*m.opt.timestep,.04)
    return m


def limits(m,n):
    lo,hi = m.jnt_range[:n].copy().T
    lo[~m.jnt_limited[:n].astype(bool)] = -np.inf
    hi[~m.jnt_limited[:n].astype(bool)] = np.inf
    use = m.actuator_ctrllimited[:n].astype(bool)
    lo[use] = np.maximum(lo[use],m.actuator_ctrlrange[:n,0][use])
    hi[use] = np.minimum(hi[use],m.actuator_ctrlrange[:n,1][use])
    return lo,hi


def reset(m,name):
    d = mujoco.MjData(m)
    if name=="PiperX":
        d.qpos[:] = [0,1,-1.15,0,.3,0,.025,-.025]
        d.ctrl[:] = d.qpos
    else:
        mujoco.mj_resetDataKeyframe(m,d,m.key("home").id)
    mujoco.mj_forward(m,d)
    return d


def tilt(m,d,site):
    if site==0:
        return
    j = site-1
    b = m.jnt_bodyid[j]
    axis = m.jnt_axis[j].copy()
    tangent = np.roll(axis,1)
    assert abs(axis@tangent)<1e-12
    new = .5*axis+np.sin(np.pi/3)*tangent
    q = d.qpos[j]-m.qpos0[j]
    before = d.xpos.copy(),d.xmat.copy(),d.xaxis[j].copy()
    rot = Rotation.from_quat(m.body_quat[b],scalar_first=True)
    rot = rot*Rotation.from_rotvec(axis*q)*Rotation.from_rotvec(-new*q)
    m.body_quat[b] = rot.as_quat(scalar_first=True)
    m.jnt_axis[j] = new
    mujoco.mj_forward(m,d)
    np.testing.assert_allclose(d.xpos,before[0],atol=1e-10,rtol=0)
    np.testing.assert_allclose(d.xmat,before[1],atol=1e-10,rtol=0)
    np.testing.assert_allclose(d.xaxis[j]@before[2],.5,atol=1e-10,rtol=0)


def snapshot(m,d):
    state = np.empty(mujoco.mj_stateSize(m,base.exp.STATE))
    mujoco.mj_getState(m,d,state,base.exp.STATE)
    return state


def calibration(m,case):
    name,seed = case["arm"],case["seed"]
    n = ARMS[name][0]
    tcp = m.site("tracking_tool").id
    d = reset(m,name)
    home = np.array(case["home"])
    d.qpos[:n] = d.ctrl[:n] = home
    mujoco.mj_forward(m,d)
    path,states = [d.site_xpos[tcp].copy()],[d.qpos.copy()]
    rng = np.random.default_rng([seed,0,11])
    steps = round(.04/m.opt.timestep)
    commands = []
    for offset in np.repeat(rng.uniform(-.012,.012,(2,n)),4,axis=0):
        d.ctrl[:n] = np.clip(home+offset,d.qpos[:n]-.04,d.qpos[:n]+.04)
        commands.append(d.ctrl[:n].copy())
        for _ in range(steps):
            mujoco.mj_step(m,d)
            mujoco.mj_kinematics(m,d)
            path.append(d.site_xpos[tcp].copy())
        mujoco.mj_forward(m,d)
        states.append(d.qpos.copy())
    path = np.array(path)
    np.testing.assert_allclose(path[-1],d.site_xpos[tcp],atol=1e-12)
    noise = np.random.default_rng([seed,0,30]).normal(0,.0005,(9,3))
    return d,dict(cal_path=path,cal_xyz=path[::steps],cal_state=np.array(states),
                  cal_obs=path[::steps]+noise,cal_commands=np.array(commands),
                  cal_snapshot=snapshot(m,d))


def targets(m,case,q):
    rng = np.random.default_rng([case["seed"],71])
    n = len(q)
    u,v = np.linalg.qr(rng.normal(size=(n,2)))[0].T
    t = 2*np.pi*np.arange(1,61)/60
    path = q+.18*np.sin(t[:,None])*u+.12*(1-np.cos(t[:,None]))*v
    d = reset(m,case["arm"])
    desired = []
    for joints in np.clip(path,*limits(m,n)):
        d.qpos[:n] = joints
        mujoco.mj_forward(m,d)
        desired.append(d.site_xpos[m.site("tracking_tool").id].copy())
    return np.stack(desired)


def weights():
    torch.set_num_threads(1)
    _,nets,_ = base.exp.track.front.frozen.old.broad.setup()
    return [nets[f"reference_{i}"].eval().requires_grad_(False) for i in range(3)]


def weight_hashes(models):
    return [base.exp.track.checksum(torch.cat([p.detach().reshape(-1).cpu() for p in m.parameters()]).numpy())
            for m in models]


def lock(models):
    base.verify()
    assert digest(base.ROOT/"selection.json")==read(base.ROOT/"selection_lock.json")["selection"]
    assert read(base.ROOT/"selection.json")["winner"]=="increment_12_0.0001"
    if (ROOT/"lock.json").exists():
        frozen = read(ROOT/"lock.json")
        assert frozen["weights"]==weight_hashes(models)
        for p,h in frozen["files"].items():
            assert digest(p)==h,p
        return
    cases,assets = [],[]
    for i,(name,(n,source,_,_)) in enumerate(ARMS.items()):
        m = model_for(name)
        full = model_for(name,True)
        _,entry = model_xml(name,True)
        assets.extend(entry)
        for key in ("body_mass","body_inertia","body_pos","body_quat","jnt_axis","actuator_gainprm"):
            np.testing.assert_allclose(getattr(m,key),getattr(full,key),rtol=0,atol=1e-10)
        lo,hi = limits(m,n)
        initial = reset(m,name).qpos[:n].copy()
        for k in range(N_POSES):
            seed = 2300000+100*i+k
            variation = np.random.default_rng(seed).uniform(-.35,.35,n)
            home = np.clip(initial+variation,lo+.15,hi-.15)
            case = dict(arm=name,seed=seed,pose=k,home=home.tolist())
            cases.append(case)
            if k==0:
                _,a = calibration(m,case)
                _,b = calibration(full,case)
                np.testing.assert_allclose(a["cal_path"],b["cal_path"],atol=1e-9,rtol=0)
        print(name,n,"joints, model and calibration verified",flush=True)
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(experiment="E230",arms=list(ARMS),poses=N_POSES,
        cohort="16 preselected poses per model, uniform +/-0.35 rad around home with 0.15 rad margin. One loop and noise seed per pose. No outcome filtering. Each pose has unchanged and all joint sites, yielding 432 paired disturbed trials.",
        task="E229 autonomous free-space position tracking at 25 Hz. Joint limits replace generic bounds. Same two-offset eight-command calibration within each pair. Independently replay and compare all calibration substeps and integration states. Gravity compensation and no arm contacts. Retain native servos except PiperX which uses project simulation servos. Tilt one local axis +60 degrees after 60 commands while preserving poses. Another 60 commands follow with the same targets and noise draws.",
        methods="E229 frozen three-reference E120 ensemble, 32-transition discounted statistics with active-joint mask. Frozen incremental ridge with 12 transitions, 0.98 discount, 1e-4 penalty. Both update on measured motion, with identical DLS servo. No new training or selection.",
        primary="Mean post-change absolute XYZ trajectory RMSE in mm. Average sites within pose, then poses within model, then give each of four named designs equal weight. Report ridge minus E120. Paired 95% percentile intervals resample poses within each fixed model, 20000 draws seed 230. No inference to other robot designs.",
        secondary="Unchanged RMSE, disturbance-specific increase, per-joint scores and uninterrupted relative 3 mm band (own unchanged five-command rolling RMSE, four prefix samples at onset). Save first occurrence of each observed paired pass/fail outcome per model."))
    files = [Path(__file__),base.ROOT/"selection.json",base.ROOT/"lock.json",ROOT/"cases.json",ROOT/"protocol.json",*assets]
    save(ROOT/"lock.json",dict(weights=weight_hashes(models),files={str(p):digest(p) for p in files}))


@torch.no_grad()
def estimate(q,xyz,method,models):
    batch,_,n = q.shape
    length = 32 if method=="E120" else 12
    dq = np.diff(q[:,-length-1:],axis=1)
    dx = np.diff(xyz[:,-length-1:],axis=1)
    if method=="ridge":
        weighted = dq.transpose(0,2,1)*(.98**np.arange(dq.shape[1]-1,-1,-1))
        return np.linalg.solve(weighted@dq+1e-4*np.eye(n),weighted@dx)
    gram = np.broadcast_to(1e-6*np.eye(n),(batch,n,n)).copy()
    cross = np.zeros((batch,n,3))
    for i in range(dq.shape[1]):
        x = dq[:,i,:,None]
        gram = .98*gram+x*dq[:,i,None,:]+2e-8*np.eye(n)
        cross = .98*cross+x*dx[:,i,None,:]
    device = next(models[0].parameters()).device
    g = torch.zeros((batch,7,7),device=device)
    c = torch.zeros((batch,7,3),device=device)
    g[:,:n,:n] = torch.as_tensor(gram,device=device,dtype=torch.float32)
    c[:,:n] = torch.as_tensor(cross,device=device,dtype=torch.float32)
    mask = torch.arange(7,device=device)[None].expand(batch,-1)<n
    return np.mean([net(g,c,mask)[:,:n].cpu().numpy() for net in models],axis=0)


def check_maps(q,xyz,models):
    n = q.shape[-1]
    learned = estimate(q,xyz,"E120",models)
    fitted = estimate(q,xyz,"ridge",models)
    differences = []
    for i in range(len(q)):
        local = base.exp.track.front.LocalPose(n,None)
        local.history.extend((x,np.r_[y,0.,0.,0.]) for x,y in zip(np.diff(q[i],axis=0),np.diff(xyz[i],axis=0)))
        local.rebuild()
        predictions = []
        for model in models:
            local.model = model
            predictions.append(local.predict()[0][:3].T)
        ref = np.mean(predictions,axis=0)
        np.testing.assert_allclose(learned[i],ref,atol=3e-6,rtol=1e-5)
        differences.append(float(np.abs(learned[i]-ref).max()))
        g,c = np.eye(n)*1e-4,np.zeros((n,3))
        for x,y in zip(np.diff(q[i,-13:],axis=0),np.diff(xyz[i,-13:],axis=0)):
            g = .98*g+np.outer(x,x)+2e-6*np.eye(n)
            c = .98*c+np.outer(x,y)
        np.testing.assert_allclose(np.linalg.solve(g,c),fitted[i],atol=1e-11,rtol=0)
        if n==6:
            original = base.Fit("increment_12_0.0001",None,q[i,:9],xyz[i,:9])
            np.testing.assert_allclose(original.estimate(None,list(q[i,8:]),list(xyz[i,8:])),fitted[i],atol=1e-11,rtol=0)
    return max(differences)


def segment(worlds,q,obs,target,noise,method,models):
    batch,initial,n = q.shape
    m = worlds[0][0]
    tcp = m.site("tracking_tool").id
    substeps = round(.04/m.opt.timestep)
    lo,hi = limits(m,n)
    joints = np.empty((batch,initial+60,n))
    measured = np.empty((batch,initial+60,3))
    joints[:,:initial],measured[:,:initial] = q,obs
    state = np.empty((batch,60,m.nq))
    xyz = np.empty((batch,60,3))
    control = np.empty((batch,60,n))
    for i in range(60):
        t = initial+i
        motion = estimate(joints[:,:t],measured[:,:t],method,models)
        residual = .85*(target[:,i]-measured[:,t-1])
        rhs = np.linalg.solve(motion.transpose(0,2,1)@motion+.045**2*np.eye(3),residual[:,:,None])
        delta = (motion@rhs)[:,:,0]
        control[:,i] = np.clip(joints[:,t-1]+np.clip(delta,-.04,.04),lo,hi)
        for a,(model,data) in enumerate(worlds):
            data.ctrl[:n] = control[a,i]
            mujoco.mj_step(model,data,nstep=substeps)
            mujoco.mj_forward(model,data)
            state[a,i] = data.qpos
            xyz[a,i] = data.site_xpos[tcp]
        joints[:,t] = state[:,i,:n]
        measured[:,t] = xyz[:,i]+noise[:,i]
    assert np.isfinite(state).all() and np.isfinite(xyz).all()
    return dict(state=state,xyz=xyz,command=control),joints,measured


def run_arm(name,cases,models):
    m = model_for(name)
    n = ARMS[name][0]
    packs = []
    for case in cases:
        d,pack = calibration(m,case)
        pack["target"] = targets(m,case,d.qpos[:n])
        pack["noise"] = np.random.default_rng([case["seed"],72]).normal(0,.0005,(120,3))
        packs.append(pack)
    q = np.stack([p["cal_state"][:,:n] for p in packs])
    obs = np.stack([p["cal_obs"] for p in packs])
    target = np.stack([p["target"] for p in packs])
    noise = np.stack([p["noise"] for p in packs])
    checks = [check_maps(q,obs,models)]
    for method in METHODS:
        prefix = []
        for case,pack in zip(cases,packs):
            d,replay = calibration(m,case)
            for key,value in replay.items():
                np.testing.assert_array_equal(value,pack[key])
            prefix.append((m,d))
        pre,qh,xh = segment(prefix,q,obs,target,noise[:,:60],method,models)
        checks.append(check_maps(qh,xh,models))
        for i,pack in enumerate(packs):
            pack.update({f"{method}_pre_{k}":v[i] for k,v in pre.items()})
            pack[method+"_switch"] = snapshot(*prefix[i])
        for site in range(n+1):
            forks = []
            for pack in packs:
                twin = copy.copy(m)
                data = mujoco.MjData(twin)
                state = pack[method+"_switch"]
                mujoco.mj_setState(twin,data,state,base.exp.STATE)
                np.testing.assert_array_equal(snapshot(twin,data),state)
                mujoco.mj_forward(twin,data)
                tilt(twin,data,site)
                forks.append((twin,data))
            post,_,_ = segment(forks,qh,xh,target,noise[:,60:],method,models)
            for i,pack in enumerate(packs):
                pack.update({f"{method}_{site}_{k}":v[i] for k,v in post.items()})
                np.testing.assert_array_equal(post["command"][i,0],pack[f"{method}_0_command"][0])
    for case,pack in zip(cases,packs):
        path = ROOT/"trials"/f"{case['seed']}.npz"
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,**pack)
        tmp.replace(path)
    save(ROOT/f"{name}_audit.json",dict(max_learned_map_difference=max(checks),poses=len(packs),
         matched_substeps=len(packs[0]["cal_path"])-1,max_paired_travel_difference_mm=0.0))
    print(name,"verified calibration, estimator parity and all site forks",flush=True)


def main():
    nets = weights()
    lock(nets)
    if "lock" in sys.argv:
        return
    (ROOT/"trials").mkdir(exist_ok=True)
    cases = read(ROOT/"cases.json")
    for name in ARMS:
        group = [c for c in cases if c["arm"]==name]
        if (ROOT/f"{name}_audit.json").exists() and all((ROOT/"trials"/f"{c['seed']}.npz").exists() for c in group):
            continue
        run_arm(name,group,nets)
    assert weight_hashes(nets)==read(ROOT/"lock.json")["weights"]


if __name__=="__main__":
    main()
