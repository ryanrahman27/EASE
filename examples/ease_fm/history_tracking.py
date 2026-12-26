"""E224. Fit calibration-history models on closed-loop tracking outcomes."""
import hashlib
import itertools
import sys
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from . import commissioning_frontier as front
from . import commissioning_noise as noise
from . import commissioning_axis_shift as shift
from . import arm_pick_place

ROOT = Path("outputs/ease_history_tracking_v2")
WEIGHTS = np.linspace(0, 1, 5)
STEPS = 60
AXIS = dict(X="1 0 0", Y="0 1 0", Z="0 0 1")
NETWORK_SEEDS = (224, 225, 226)


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def lock():
    if (ROOT/"lock.json").exists():
        return verify()
    front.verify()
    archives = sorted(Path("outputs").glob("*/axis_catalog.json")) + [shift.ROOT/"axes.json"]
    known = {tuple(v) for p in archives for v in front.read(p).values()}
    seqs = ["ZY"+"".join(s) for s in itertools.product("XYZ",repeat=4)]
    novel = [s for s in seqs if tuple(AXIS[c] for c in s) not in known]
    rng = np.random.default_rng(224)
    rng.shuffle(novel)
    templates = front.read(front.frozen.ROOT/"bodies.json")
    catalog = front.read(front.frozen.ROOT/"axis_catalog.json")
    familiar = ["".join(next(k for k,v in AXIS.items() if v==axis) for axis in catalog[t["arm"]["family"]])
                for t in templates[::3]]
    groups = dict(train=familiar+novel[:16], held=novel[16:28])
    assert len(set(sum(groups.values(),[]))) == 32
    cases = []
    for split, families in groups.items():
        for f, family in enumerate(families):
            for b in range(4):
                seed = 2240000 + (split=="held")*10000 + 4*f+b
                gen = np.random.default_rng(seed)
                template = templates[gen.integers(len(templates))]
                arm = template["arm"].copy()
                for key in ("lengths","masses"):
                    arm[key] = (np.array(arm[key])*gen.uniform(.88,1.12,6)).tolist()
                for key in ("strength","damping"):
                    arm[key] *= float(gen.uniform(.88,1.12))
                arm.update(family="track_"+family,seed=seed,split=split)
                base = np.clip(np.array(template["ik_start"])+gen.uniform(-.12,.12,6),-2.12,2.12)
                homes = [base]
                for amplitude in (.40,.75):
                    homes.append(np.clip(base+amplitude*gen.choice([-1,1],6)*gen.uniform(.6,1,6),-2.32,2.32))
                cases.append(dict(arm=arm,family=family,split=split,seed=seed,homes=np.asarray(homes).tolist()))
    front.save(ROOT/"cases.json",cases)
    front.save(ROOT/"protocol.json",dict(groups=groups, archive_catalogs=[str(p) for p in archives],
        design="20 training axis families and 12 distinct held-out axis families; four new physical bodies per family and three postures per body. Held axis sequences absent from all archived catalogs audited at lock. Eight E222 commands physically replayed per branch; identical full calibration state and true Cartesian travel required. Fresh XYZ Gaussian observation noise SD 0.5 mm during calibration and tracking. Six-DoF gravity-compensated free-space position tracking with robot collisions disabled. No task/recovery-controller changes.",
        target="60 x 40 ms moving, reachable Cartesian targets generated from a smooth joint-space loop about the post-calibration pose. Identical noisy measurements at calibration and coupled noise draws afterwards. Only current desired Cartesian position is given to servo. No target joint trajectories or target-arm parameters enter estimators.",
        methods="Learned history network ranks five prototype/ridge blends by supervised closed-loop tracking cost. Three fixed seeds averaged. Candidates use the unchanged E222 parameters; the E223 comparator uses cutoff 42.98. Include pure ridge, prototype, training-best constant blend, fixed-calibration E120 reference ensemble, and a privileged exact local Jacobian reference. The primary test isolates the eight-command decision: fixed motion maps, live Cartesian feedback. Also report online E120 with reference ensemble recomputed from the latest 32 measured transitions.",
        inference="Primary endpoint: true XYZ tracking RMSE in mm, equal weights per step, pose, body and family (root taken within episode). Gain = E223 minus learned. 20000 paired whole-family bootstrap draws, positive lower 2.5th percentile, >=0.10 mm and >=10% lower mean error to advance. Secondary pass threshold episode RMSE <=5 mm. Preserve all episodes. No model selection on held families. Show largest gain, largest regression and median paired episode; add missing pass/fail category if observed."))
    files=[Path(__file__),ROOT/"cases.json",ROOT/"protocol.json",front.ROOT/"lock.json",noise.ROOT/"lock.json",
           Path(noise.__file__),Path(shift.__file__),*sorted((front.ROOT/"library").glob("*.npz"))]
    front.save(ROOT/"lock.json",{str(p):front.digest(p) for p in files})


def verify():
    for path,digest in front.read(ROOT/"lock.json").items():
        assert front.digest(path)==digest,path
    front.verify()


def environment(case):
    front.AXES[case["arm"]["family"]] = [AXIS[s] for s in case["family"]]
    arm=front.Arm(**case["arm"])
    tree=ET.fromstring(arm_pick_place.scene(arm,(.35,0.),(.35,.08)))
    base=tree.find(".//body[@name='link0']")
    base.set("pos","0 0 1.4")
    for body in base.iter("body"):
        body.set("gravcomp","1")
    for geom in base.iter("geom"):
        geom.set("contype","0")
        geom.set("conaffinity","0")
    with patch.object(arm_pick_place,"scene",return_value=ET.tostring(tree,encoding="unicode")):
        env=front.PickPlace(arm)
    assert env.model.ngravcomp==sum(1 for _ in base.iter("body"))
    env.reset(case["homes"][0])
    np.testing.assert_allclose(env.data.qfrc_gravcomp[:6],env.data.qfrc_bias[:6],atol=1e-9)
    return env


def targets(env, seed, start_q):
    rng=np.random.default_rng([seed,71])
    u,v=np.linalg.qr(rng.normal(size=(6,2)))[0].T
    t=2*np.pi*np.arange(1,STEPS+1)/STEPS
    joints=np.clip(start_q+.18*np.sin(t[:,None])*u+.12*(1-np.cos(t[:,None]))*v,-2.45,2.45)
    scratch=mujoco.MjData(env.model)
    positions=[]
    for q in joints:
        scratch.qpos[:6]=q
        mujoco.mj_kinematics(env.model,scratch)
        positions.append(scratch.site_xpos[env.site].copy())
    return np.stack(positions)


def features(q, observed, bank, maps, rules):
    x = q-q.mean(axis=0)
    y = observed-observed.mean(axis=0)
    mismatch = np.sum((np.einsum("ti,pij->ptj",x,bank)-y)**2,axis=(1,2))/.0005**2
    ridge,proto = maps[rules["position/zero"]],maps[rules["position/prototype"]]
    diagnostics=np.r_[np.log1p(np.sort(mismatch)[:4]), np.log1p(np.linalg.svd(x,compute_uv=False)*1000),
                      np.linalg.norm(ridge-proto,axis=1),np.linalg.norm(y,axis=1)*1000]
    return np.r_[q[0],np.diff(q,axis=0).ravel()*100,np.diff(observed,axis=0).ravel()*1000,diagnostics], mismatch.min()


def calibrate(env, case, pose, seed):
    q,p,z,states=noise.eight(env,np.array(case["homes"][pose]),seed,0)
    full=np.r_[env.data.qpos,env.data.qvel,env.data.ctrl,env.data.qacc_warmstart,env.data.time]
    return q,p,p+.0005*z,np.array(states),checksum(np.r_[q.ravel(),p.ravel(),full])


def predict_online(history, models):
    state=front.LocalPose(6,None)
    state.history.extend(history[-32:])
    state.rebuild()
    js=[]
    for m in models:
        state.model=m
        js.append(state.predict()[0][:3].T)
    return np.mean(js,axis=0)


def track(env, J, desired, sensor, cal_q, cal_obs, models=(), exact=False):
    history=[(dq,np.r_[dp,0.,0.,0.]) for dq,dp in zip(np.diff(cal_q,axis=0),np.diff(cal_obs,axis=0))]
    actual=[env.data.site_xpos[env.site].copy()]
    states=[env.data.qpos.copy()]
    obs=cal_obs[-1]
    for i,target in enumerate(desired):
        if exact:
            J=env.jacobian()[:3].T
        elif models and i:
            J=predict_online(history,models)
        correction=J@np.linalg.solve(J.T@J+.045**2*np.eye(3),.85*(target-obs))
        q=env.data.qpos[:6].copy()
        env.data.ctrl[:6]=np.clip(q+np.clip(correction,-.04,.04),-2.5,2.5)
        env.data.ctrl[6:]=0
        mujoco.mj_step(env.model,env.data,nstep=20)
        mujoco.mj_forward(env.model,env.data)
        position=env.data.site_xpos[env.site].copy()
        after=position+sensor[i]
        if models:
            history.append((env.data.qpos[:6]-q,np.r_[after-obs,0.,0.,0.]))
        obs=after
        actual.append(position)
        states.append(env.data.qpos.copy())
    distances=1000*np.linalg.norm(np.asarray(actual[1:])-desired,axis=1)
    return float(np.sqrt(np.mean(distances**2))), np.array(actual),np.array(states)


def network(width):
    return torch.nn.Sequential(torch.nn.Linear(width,48),torch.nn.SiLU(),torch.nn.Linear(48,24),
                               torch.nn.SiLU(),torch.nn.Linear(24,5))


def learn():
    verify()
    if (ROOT/"training_lock.json").exists():
        return
    torch.set_num_threads(1)
    files=sorted((ROOT/"train").glob("*.npz"))
    assert len(files)==240
    rows=[dict(np.load(f)) for f in files]
    x=np.stack([r["features"] for r in rows])
    mean,std=x.mean(axis=0),np.maximum(x.std(axis=0),1e-4)
    costs=np.stack([r["costs"] for r in rows])
    # Favor the best action on each history while bounding catastrophic outliers.
    y=np.clip(np.log((costs+.25)/(costs.min(axis=1,keepdims=True)+.25)),0,4)
    xt=torch.tensor(np.clip((x-mean)/std,-5,5),dtype=torch.float32)
    yt=torch.tensor(y,dtype=torch.float32)
    files_out=[]
    for seed in NETWORK_SEEDS:
        torch.manual_seed(seed)
        model=network(x.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        for _ in range(150):
            loss=torch.nn.functional.smooth_l1_loss(model(xt),yt,beta=.2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        path=ROOT/f"history_{seed}.pt"
        torch.save(model.state_dict(),path)
        files_out.append(path)
    transform=ROOT/"transform.json"
    front.save(transform,dict(mean=mean.tolist(),std=std.tolist(),constant=int(costs.mean(axis=0).argmin())))
    front.save(ROOT/"training_lock.json",{str(p):front.digest(p) for p in [transform,*files_out,*files]})


def score_network(feat, transform, nets):
    x=np.clip((feat-transform["mean"])/transform["std"],-5,5)
    with torch.no_grad():
        predictions=[m(torch.tensor(x,dtype=torch.float32)).numpy() for m in nets]
    return int(np.mean(predictions,axis=0).argmin())


def run(split):
    verify()
    torch.set_num_threads(1)
    references,nets=[],[]
    transform=None
    if split=="held":
        for file,h in front.read(ROOT/"training_lock.json").items():
            assert front.digest(file)==h,file
        transform=front.read(ROOT/"transform.json")
        for seed in NETWORK_SEEDS:
            net=network(len(transform["mean"]))
            net.load_state_dict(torch.load(ROOT/f"history_{seed}.pt",weights_only=True))
            nets.append(net.eval())
        _,models,_=front.frozen.old.broad.setup()
        references=[models[f"reference_{i}"] for i in range(3)]
    bank=noise.library()
    rules=front.read(noise.ROOT/"lock.json")["rules"]
    folder=ROOT/split
    folder.mkdir(exist_ok=True)
    for case in front.read(ROOT/"cases.json"):
        if case["split"]!=split:continue
        env=environment(case)
        for pose in range(3):
            seed=case["seed"]*10+pose
            path=folder/f"{seed}.npz"
            if path.exists():continue
            q,p,obs,cal_states,stamp=calibrate(env,case,pose,seed)
            desired=targets(env,seed,q[-1])
            sensor=np.random.default_rng([seed,72]).normal(0,.0005,(STEPS,3))
            maps=noise.methods(q,obs,bank,references)
            feat,mismatch=features(q,obs,bank,maps,rules)
            ridge,proto=maps[rules["position/zero"]],maps[rules["position/prototype"]]
            blends=[(1-w)*ridge+w*proto for w in WEIGHTS]
            if split=="train":
                methods={str(i):j for i,j in enumerate(blends)}
            else:
                choice=score_network(feat,transform,nets)
                methods=dict(learned=blends[choice],reuse=ridge if mismatch>shift.CUTOFF else proto,
                             E120=maps["E120"],online_E120=maps["E120"],ridge=ridge,prototype=proto,
                             constant=blends[transform["constant"]],exact=None)
            pack=dict(features=feat,calibration_hash=stamp,calibration_xyz=p,calibration_qpos=cal_states,
                      travel_mm=1000*np.linalg.norm(np.diff(p,axis=0),axis=1).sum(),family=case["family"],
                      body=case["seed"],pose=pose,mismatch=mismatch,target=desired)
            costs=[]
            for name,model in methods.items():
                *_,repeat_stamp=calibrate(env,case,pose,seed)
                assert stamp==repeat_stamp
                cost,actual,states=track(env,model,desired,sensor,q,obs,
                    references if name=="online_E120" else (),exact=name=="exact")
                assert np.isfinite(cost)
                costs.append(cost)
                if split=="held":
                    pack["xyz_"+name]=actual
                    pack["qpos_"+name]=states
            if split=="held":
                pack.update(choice=choice,methods=list(methods))
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,costs=costs,**pack)
            tmp.replace(path)
    print(split,"finished",len(list(folder.glob("*.npz"))),flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="lock":lock()
    elif action=="fit":learn()
    elif action in ("train","held"):run(action)
