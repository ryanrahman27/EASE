"""E208. Instrument the frozen controller on the two E204 endpoints for pair 100."""
import ast
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.optimize import linprog, minimize

from . import descent_history_switch as study
from . import fresh_recovery as controller
from . import prospective_calibration_panel as frozen
from .grasp_divergence_replay import read, save, stem

ROOT = Path("outputs/ease_joint4_descent_v1")
PAIR_FILE = Path("outputs/ease_grasp_boundary_v1/paired_results.json")
PAIR = next(p for p in read(PAIR_FILE) if p["panel"] == "E198" and p["failure"] == 100)
WINDOW = 17
SIDES = ("failed_endpoint", "grasp_endpoint")
BASE = "baseline"


def preview(env,u,check_clearance=True):
    """Privileged one-step simulation. Every candidate starts from the live pre-step state."""
    m = env.model
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d,m,env.data)
    d.ctrl[:6] = np.clip(d.qpos[:6]+u,-2.5,2.5)
    d.ctrl[6:] = 0.
    minimum = np.full(9,np.inf)
    contacts = False
    ground = {env.gids["cube"],env.gids["table"]}
    for _ in range(20):
        mujoco.mj_step(m,d)
        if check_clearance:
            minimum = np.minimum(minimum,controller.distances(m,d,env.geom_ids,env.table_id))
            contacts |= any({int(c.geom1),int(c.geom2)}!=ground for c in d.contact[:d.ncon])
    mujoco.mj_forward(m,d)
    if check_clearance:
        minimum = np.minimum(minimum,controller.distances(m,d,env.geom_ids,env.table_id))
    return d.site_xpos[env.site].copy(),minimum,contacts


def correction(env,mode,native,q,g,rhs,detail):
    goal = np.asarray(env.goal)
    original,minimum,_ = preview(env,native)
    original_xy = np.linalg.norm(original[:2]-goal[:2])
    lo,hi = np.maximum(-.04,-2.5-q),np.minimum(.04,2.5-q)
    free = np.array([0,1,2,4,5])
    coupled = mode=="dual_progress"
    if mode in ("balanced","constrained","dual_progress"):
        jac = np.stack([(preview(env,native+v,False)[0]-preview(env,native-v,False)[0])/.0006
                        for v in .0003*np.eye(6)],axis=1)
    best = native
    best_z = original[2]-.00005
    for delta in (-.006,-.004,-.002,.002,.004,.006):
        change = np.zeros(6)
        change[3] = delta
        if mode=="balanced":
            j = jac[:2,free]
            change[free] = np.clip(-j.T@np.linalg.solve(j@j.T+.01**2*np.eye(2),jac[:2,3]*delta),-.003,.003)
        if mode in ("constrained","dual_progress"):
            envelope = np.full(6,.003)
            envelope[3] = .006
            lower,upper = np.maximum(lo-native,-envelope),np.minimum(hi-native,envelope)
            lower[3] = upper[3] = np.clip(delta,lower[3],upper[3])
            radial = (original[:2]-goal[:2])/max(original_xy,1e-12)
            # For dual progress, require radial error reduction at least as large as the extra descent.
            radial_constraint = radial@jac[:2] - (jac[2] if coupled else 0)
            fit = linprog(jac[2],A_ub=np.vstack([-g,radial_constraint]),
                          b_ub=np.r_[g@native-rhs+1e-9,-.00002],bounds=list(zip(lower,upper)))
            if not fit.success:
                detail["candidates"].append(dict(request_j4_mrad=1000*delta,decision="no_feasible_linear_solution"))
                continue
            change = fit.x
        u = np.clip(native+change,lo,hi)
        row = dict(request_j4_mrad=1000*delta,offset_mrad=(1000*(u-native)).tolist())
        detail["candidates"].append(row)
        if min(g@u-rhs)<-1e-7:
            row["decision"]="linear_clearance"
            continue
        pos,dist,touch = preview(env,u)
        xy = np.linalg.norm(pos[:2]-goal[:2])
        row.update(extra_descent_mm=float(1000*(original[2]-pos[2])),
                   extra_xy_error_mm=float(1000*(xy-original_xy)))
        if touch or np.any(dist<np.minimum(minimum,.003)-1e-9):
            row["decision"]="physical_clearance"
        elif xy-original_xy+(max(0.,original[2]-pos[2]) if coupled else 0)>1e-12:
            row["decision"]="horizontal_alignment"
        elif pos[2]>original[2]-.00005 or pos[2]<goal[2]:
            row["decision"]="descent"
        else:
            row["decision"]="eligible"
            if pos[2]<best_z:
                best,best_z = u,pos[2]
    detail["correction_mrad"] = (1000*(best-native)).tolist()
    return best


def bounds_only(target,q,metric):
    lo,hi = np.maximum(-.04,-2.5-q),np.minimum(.04,2.5-q)
    h = metric/(np.trace(metric)/len(q))
    if np.all((target>=lo)&(target<=hi)):
        return target
    result = minimize(lambda u: .5*(u-target)@h@(u-target),np.clip(target,lo,hi),
                      jac=lambda u:h@(u-target),bounds=list(zip(lo,hi)),method="SLSQP",
                      options=dict(maxiter=60,ftol=1e-12))
    assert result.success
    return result.x


def build_factory(original,mode):
    def factory():
        build = original()
        def wrapped(folder,targets,logs):
            arm,go,roll = build(folder,targets,logs)
            class Traced(arm):
                def step(self,action,aperture):
                    if getattr(self,"clearance_controller",None) is None or self.phase!="descend":
                        return super().step(action,aperture)
                    k = len(self.descent_errors)+1
                    if k>WINDOW:
                        return super().step(action,aperture)
                    detail = dict(command=k,candidates=[],correction_mrad=[0.]*6)
                    project = controller.prior.project
                    def observed(target,bias,q,d,g,metric):
                        native,solve,rhs = project(target,bias,q,d,g,metric)
                        box = bounds_only(target,q,metric)
                        detail.update(bounds_only=box.tolist(),original_projected=native.tolist(),
                                      native_solve=solve)
                        selected = native
                        enabled = mode!=BASE and (mode!="pulse17" or k==WINDOW)
                        if enabled and self.route is None and solve["solver_success"]:
                            rule = "dual_progress" if mode=="pulse17" else mode
                            selected = correction(self,rule,native,q,g,rhs,detail)
                        return selected,solve,rhs
                    with patch.object(controller.prior,"project",observed):
                        result = super().step(action,aperture)
                    entry = logs[-1]
                    detail["clearance"] = entry
                    if k==1:
                        self.audit = []
                    self.audit.append(detail)
                    if k==WINDOW:
                        save(folder/"clearance_trace.json",self.audit)
                    return result
            return Traced,go,roll
        return wrapped
    return factory


def episodes(tasks,simulate,mode):
    for side in SIDES:
        e = PAIR[side]
        t = tasks[e["case"]]
        weight = e["weight"]
        start,end = tasks[PAIR["failure"]],tasks[PAIR["control"]]
        def interp(key):
            a,b = np.array(start[key]),np.array(end[key])
            return (a+weight*(b-a)).tolist() if weight!=1 else b.tolist()
        task = dict(t,xy=interp("xy"),target=interp("target"),calibration_seed=PAIR["seed"])
        folder = ROOT/mode/side
        result = simulate(task,"e120_ensemble",folder,10**9)
        name = stem(e["case"])
        archived = Path(e["folder"])
        ref = read(archived/"trials"/(name+".json"))
        for key in ("calibration","initial_estimator"):
            assert ref[key]==result[key]
        assert ref["initial_estimator"]["bias"]==result["final_estimator"]["bias"]
        if mode==BASE:
            assert result["trace"]==ref["trace"]
            with np.load(archived/"states"/(name+".npz")) as a,np.load(folder/"states"/(name+".npz")) as b:
                np.testing.assert_array_equal(a["states"],b["states"])
        save(folder/"outcome.json",{k:result[k] for k in ("steps","collision","grasped","lifted","success")})
        print(mode,side,result["success"],flush=True)


def run(mode):
    fn = ast.parse(inspect.getsource(frozen.run)).body[0]
    stop = next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body = fn.body[:stop]+ast.parse("episodes(tasks,simulate,mode)").body
    code = compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E198 simulator>","exec")
    scope = dict(vars(frozen),episodes=episodes,mode=mode)
    with patch.object(study,"controller_factory",build_factory(study.controller_factory,mode)):
        exec(code,scope)
        scope["run"](0,1)


if __name__=="__main__":
    assert sys.argv[1] in (BASE,"joint4","balanced","constrained","dual_progress","pulse17")
    run(sys.argv[1])
