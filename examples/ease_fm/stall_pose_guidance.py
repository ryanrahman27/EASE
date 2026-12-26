"""E205. Single privileged posture-guidance test with frozen E120 recovery."""
import ast
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch
import mujoco
import numpy as np
from types import SimpleNamespace
from scipy.optimize import least_squares
from . import prospective_calibration_panel as original
from .grasp_divergence_replay import PANELS,stem,read,save,digest

ROOT=Path("outputs/ease_stall_pose_guidance_v1")
AT=48
MIN_ERROR=.015


def prepare():
    if (ROOT/"lock.json").is_file():
        assert all(digest(p)==h for p,h in read(ROOT/"lock.json").items());return
    save(ROOT/"protocol.json",dict(study="E205",design="Privileged dynamic diagnostic. Selected after E202 found nominal static witnesses on all 29 no-grasp failures. All original placements retained. Outcomes already characterized; this is development.",
         rule="At the start of descent command 49 only, with 3D nominal target error above 15 mm, no original recovery route, and cube within 8 mm of original XY, solve a vertical-axis IK target at original XY, 244 mm height. Prespecified starts: actual posture, four signed 0.4 rad perturbations, eight deterministic joint-limit-box draws. No trajectory from an outcome used as input. Check open-hand joint interpolation for forbidden contact at <=2 degrees per sample. Reject displacements over 1.2 rad in any joint.",
         control="If a witness is found, move along its joint displacement using at most 0.035 rad per step plus frozen estimated command bias, clipped to the existing action limit. Only during remaining descent. Original planner takes precedence; if no witness, keep E120. Budget, calibration, cube, other targets, close/recovery/protection logic are unchanged. Uses exact simulator geometry and Jacobian, not a learned policy.",
         scoring="Full matched panel successes, grasps, collisions, paired gains/losses and rescue rate on 29. Any gain must replicate on both panels and avoid an increase in collision episodes on either to justify advancement as a diagnostic. Report per arm. Baselines with no possible intervention are reused and labeled."))
    files=[ROOT/"protocol.json",Path(os.path.relpath(__file__)),Path("outputs/ease_grasp_divergence_v1/pose_feasibility/summary.json"),
           *(b/"lock.json" for b in PANELS.values())]
    save(ROOT/"lock.json",{f.as_posix():digest(f) for f in files})


def witness(env):
    m=env.model;d=mujoco.MjData(m)
    q=np.array(env.data.qpos[:6]);d.qpos[:]=env.data.qpos;d.qvel[:]=0
    target=np.r_[env.xy,.244];up=np.array([0.,0.,1.]);site=env.site
    low,high=m.jnt_range[:6].T
    def put(x):
        d.qpos[:6]=x;mujoco.mj_forward(m,d)
    def residual(x):
        put(x)
        return np.r_[d.site_xpos[site]-target,.15*(d.site_xmat[site].reshape(3,3)[:,2]-up)]
    def jac(x):
        put(x);jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,d,jp,jr,site)
        return np.vstack([jp[:,:6],.15*np.cross(jr[:,:6].T,d.site_xmat[site].reshape(3,3)[:,2]).T])
    rng=np.random.default_rng(205)
    starts=[q,*[q+rng.choice([-1,1],6)*.4 for _ in range(4)],*rng.uniform(-2.25,2.25,(8,6))]
    for start in starts:
        v=least_squares(residual,np.clip(start,low,high),jac=jac,bounds=(low,high),max_nfev=100).x
        err=residual(v)
        if np.linalg.norm(err[:2])>.004 or abs(err[2])>.005 or np.linalg.norm(err[3:])/.15>.045 or max(abs(v-q))>1.2:continue
        for joint in np.linspace(q,v,int(np.ceil(max(abs(v-q))/np.deg2rad(2)))+1):
            put(joint)
            if any(c.dist<=0 and {int(c.geom1),int(c.geom2)}!={env.gids["table"],env.gids["cube"]} for c in d.contact[:d.ncon]):break
        else:return v
    return None


def simulate_panel(tasks,simulate,panel,offset,shards,audit):
    for task in tasks[offset::shards]:
        i=task["case"];name=stem(i);base=PANELS[panel]/"online";folder=ROOT/panel/f"case_{i}"
        dest=folder/"result.json"
        if dest.exists():continue
        b=read(base/"trials"/(name+".json"));tr=b["trace"]
        idx=[j for j,v in enumerate(tr) if v["phase"]=="descend"];audit.clear();audit.update(issued=0,solved=False,attempt=False)
        possible=len(idx)>AT and np.linalg.norm(np.subtract(tr[idx[AT]-1]["position"],np.r_[task["xy"],.24]))>MIN_ERROR
        alias=not possible
        if alias:t=b
        else:
            k=idx[AT]
            with np.load(base/"states"/(name+".npz")) as packed:
                prefix_state=packed["states"][k-1]
            model=mujoco.MjModel.from_xml_path(str(base/"states"/(name+".xml")))
            data=mujoco.MjData(model);data.qpos[:]=prefix_state[:model.nq];data.qvel[:]=prefix_state[model.nq:]
            mujoco.mj_forward(model,data)
            design=SimpleNamespace(model=model,data=data,site=model.site("grasp_center").id,xy=task["xy"],
                gids={key:model.geom(key).id for key in ("cube","table")})
            planned=witness(design)
            audit["_prefix"]=data.qpos.copy()
            audit["_guide"]=planned
            t=simulate(task,"witness",folder,10**9)
            audit.pop("_prefix");audit.pop("_guide")
            assert t["calibration"]==b["calibration"] and t["initial_estimator"]==b["initial_estimator"]
            k=idx[AT];assert t["trace"][:k]==tr[:k]
            if not audit["issued"]:assert t["trace"]==tr
        keys=("success","grasped","lifted","collision")
        save(dest,dict(case=i,body=task["arm"]["seed"],panel=panel,alias=alias,audit=audit.copy(),
            native={k:b[k] for k in keys},candidate={k:t[k] for k in keys}))
        print(panel,i,flush=True)


def run(offset,shards):
    prepare()
    from . import descent_history_switch as study
    factory=study.controller_factory;audit={}
    def wrapped():
        build=factory()
        def make(folder,targets,logs):
            arm,go,roll=build(folder,targets,logs)
            class Guided(arm):
                def step(self,action,aperture):
                    c=getattr(self,"clearance_controller",None)
                    if c is not None and self.phase=="descend":
                        if not hasattr(self,"witness_clock"):
                            self.witness_clock=0;self.witness_q=None
                        if self.witness_clock==AT and self.route is None:
                            before=self.observe()
                            err=np.linalg.norm(before["position"]-np.r_[self.xy,.24])
                            drift=np.linalg.norm(self.data.xpos[self.obj,:2]-self.xy)
                            if err>MIN_ERROR and drift<=.008:
                                audit["attempt"]=True
                                np.testing.assert_array_equal(self.data.qpos,audit["_prefix"])
                                self.witness_q=audit["_guide"]
                                audit["solved"]=self.witness_q is not None
                                if self.witness_q is not None:audit["witness_q"]=self.witness_q.tolist()
                        self.witness_clock+=1
                        if self.witness_q is not None and self.route is None:
                            delta=self.witness_q-self.data.qpos[:6]
                            action=np.clip(delta*min(1,.035/max(1e-12,np.max(abs(delta))))+c.bias,-.04,.04)
                            audit["issued"]+=1
                    return super().step(action,aperture)
            return Guided,go,roll
        return make
    fn=ast.parse(inspect.getsource(original.run)).body[0]
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body=fn.body[:stop]+ast.parse("simulate_panel(tasks,simulate,panel,offset,shards,audit)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E205 frozen E120 simulator>","exec")
    with patch.object(study,"controller_factory",wrapped):
        for panel,base in PANELS.items():
            original.ROOT=base;sc=dict(vars(original),ROOT=base,simulate_panel=simulate_panel,panel=panel,audit=audit)
            exec(code,sc);sc["run"](offset,shards)


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else run(int(sys.argv[2]),int(sys.argv[3]))

