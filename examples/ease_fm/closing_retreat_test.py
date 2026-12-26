"""E215. Independent privileged control interventions on E214's paired replays."""
import ast
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from . import fresh_failure_audit as audit
from . import fresh_recovery as control

ROOT = Path("outputs/ease_closing_retreat_v1")
read, save = audit.read, audit.save


def pose(env, data):
    return np.r_[data.site_xpos[env.site], data.site_xmat[env.site].reshape(3, 3)[:, 2]]


def alignment(env, *, height_weight=1.0):
    """Differentiate one real servo interval on independent copies of the simulator."""
    m, d, n = env.model, env.data, env.n
    scratch = mujoco.MjData(m)
    q = d.qpos[:n].copy()
    bias = env.clearance_controller.bias.copy()
    goal = np.r_[env.xy, .24, 0., 0., 1.]
    tolerances = np.array([.008, .008, .012, .08, .08, .08])
    tolerances[2] /= height_weight

    def endpoint(u):
        mujoco.mj_copyData(scratch, m, d)
        scratch.ctrl[:n] = q + u
        scratch.ctrl[n:] = 0.
        mujoco.mj_step(m, scratch, nstep=20)
        mujoco.mj_forward(m, scratch)
        return pose(env, scratch)

    center = endpoint(bias)
    delta = .0005 * np.eye(n)
    jac = np.column_stack([(endpoint(bias + h) - endpoint(bias - h)) / .001 for h in delta])
    jac /= tolerances[:, None]
    matrix = np.vstack((jac, 1.5 * np.eye(n)))
    target = np.r_[.6 * (goal - center) / tolerances + jac @ bias, 1.5 * bias]
    lo, hi = np.maximum(-.04, -2.5-q), np.minimum(.04, 2.5-q)
    feasible = lsq_linear(matrix, target, bounds=(lo, hi)).x
    return feasible, np.linalg.lstsq(matrix, target, rcond=None)[0], matrix.T @ matrix


def self_constraints(env):
    m, d, n = env.model, env.data, env.n
    scratch = mujoco.MjData(m)
    mujoco.mj_copyData(scratch, m, d)
    pairs = [(m.geom(pad).id, link) for pad in ("gripper_left_pad", "gripper_right_pad","gripper_palm")
             for link in env.geom_ids[:4]]

    def gaps():
        return np.array([mujoco.mj_geomDistance(m, scratch, a, b, .1, None) for a, b in pairs])

    current = gaps()
    grad = np.zeros((len(pairs), n))
    for k in range(n):
        for sign in (1, -1):
            scratch.qpos[k] = d.qpos[k] + sign * .0001
            mujoco.mj_forward(m, scratch)
            grad[:, k] += sign * gaps() / .0002
        scratch.qpos[k] = d.qpos[k]
    # Native table barrier uses its own margin. Move these new self-pair barriers
    # out to 7 mm and account for 20 ms of incoming joint velocity.
    effective = current - (.007 - control.prior.MARGIN) + np.minimum(0., grad @ d.qvel[:n] * .02)
    return effective, grad, current


def instrument(original, mode):
    def factory():
        build = original()
        def wrap(folder, targets, logs):
            arm, goals, rollout = build(folder, targets, logs)
            changes = []
            class Intervention(arm):
                def step(self, action, aperture):
                    if getattr(self, "clearance_controller", None) is None:
                        return super().step(action, aperture)
                    projector = control.prior.project
                    early = mode == "descent_align" and self.phase == "descend" and len(self.descent_errors) >= 20
                    retry = mode in ("align","descent_align") and self.phase == "close"
                    if (early or retry) and self.route is None and not self.close_ready and not self.reject_locked:
                        obs = self.observe()
                        gap = obs["position"] - np.r_[self.xy, .24]
                        err = np.linalg.norm(obs["rotation"][:, 2] - [0, 0, 1])
                        drift = np.linalg.norm(self.data.xpos[self.obj, :2] - self.xy)
                        ready = np.linalg.norm(gap[:2]) <= .008 and abs(gap[2]) <= .012 and err < .08
                        if not ready and drift <= .008 and (self.last_phase != "close" or self.align_steps < 12):
                            proposed, unconstrained, metric = alignment(self)
                            def project(u,b,q,d,g,h):
                                if early and self.route is not None:
                                    return projector(u,b,q,d,g,h)
                                return projector(unconstrained,b,q,d,g,metric)
                            with patch.object(control.prior, "project", project):
                                result = super().step(proposed, aperture)
                            assert (early or logs[-1]["aligning"]) and logs[-1]["aperture"] == 0
                            changes.append(dict(index=len(logs)-1, phase=self.phase, xy_mm=1000*np.linalg.norm(gap[:2]), height_mm=1000*gap[2], axis=err))
                            return result
                    if mode == "retreat" and self.phase in ("retreat","settle"):
                        dself, gself, raw = self_constraints(self)
                        if min(raw) < .04:
                            # Handle both native projection and commands outside its activation band.
                            def project(u,b,q,d,g,h):
                                v, status, rhs = projector(u,b,q,np.r_[d,dself],np.vstack((g,gself)),h)
                                return v, status, rhs[:len(d)]
                            q = self.data.qpos[:self.n].copy()
                            c = self.clearance_controller
                            j = c.predict()[0]
                            metric = j.T@j + .015**2*np.eye(self.n)
                            # The native projector receives the original nominal if it is active.
                            def joint_project(u,b,q,d,g,h):
                                return project(action,b,q,d,g,h)
                            proposed, status, _ = projector(action,c.bias,q,dself,gself,metric)
                            with patch.object(control.prior, "project", joint_project):
                                result = super().step(proposed, aperture)
                            changes.append(dict(index=len(logs)-1, minimum_mm=1000*min(raw), fallback=logs[-1]["solve"]["fallback"] if logs[-1]["eligible"] else status["fallback"]))
                            return result
                    return super().step(action, aperture)
            def record(env,home,c,**kwargs):
                result = rollout(env,home,c,**kwargs)
                save(folder/"interventions.json",changes)
                save(folder/"handoff.json",[{k:l[k] for k in ("phase","close_ready","aperture","end_pads","aligning","q_before","final_action")} for l in logs])
                return result
            return Intervention, goals, record
        return wrap
    return factory


def jobs():
    alignment = [("fresh",i) for i in range(12)] + [("old",i) for i in (0,2,4)]
    if "early" in sys.argv[3:]:
        return [("descent_align",g,i) for g,i in alignment]
    return [("retreat","fresh",3)] + [("align",g,i) for g,i in alignment]


def work(simulate, mode, offset, shards):
    for m,group,i in jobs()[offset::shards]:
        if mode != m: continue
        folder = ROOT/m/group/f"case_{i:02d}"
        if (folder/"result.json").exists(): continue
        task = read(audit.FRESH/"fresh_cases.json" if group=="fresh" else audit.OLD/"cases.json")[i]
        t = simulate(task,"e120_ensemble",folder,10**9)
        ref = audit.folder(group,"native",i)
        stem = audit.rule.prev.stem(i)
        baseline = read(ref/"trials"/(stem+".json"))
        changes = read(folder/"interventions.json")
        prefix = changes[0]["index"] if changes else len(t["trace"])
        assert t["calibration"] == baseline["calibration"] and t["initial_estimator"] == baseline["initial_estimator"]
        assert t["final_estimator"]["bias"] == t["initial_estimator"]["bias"]
        assert t["trace"][:prefix] == baseline["trace"][:prefix]
        with np.load(ref/"states"/(stem+".npz")) as a,np.load(folder/"states"/(stem+".npz")) as b:
            np.testing.assert_array_equal(a["states"][:prefix],b["states"][:prefix])
            if not changes: np.testing.assert_array_equal(a["states"], b["states"])
        if mode=="retreat":
            assert prefix >= next(k for k,r in enumerate(t["trace"]) if r["phase"]=="retreat")
        ctl = read(folder/"handoff.json")
        row=dict(mode=m,group=group,case=i,verified_prefix=prefix,interventions=len(changes),
                 commanded_close=any(r["phase"]=="close" and r["aperture"]>0 for r in ctl),
                 final_xy_mm=1000*np.linalg.norm(np.subtract(t["final_object"][:2],task["target"])),
                 final_height_mm=1000*t["final_object"][2],**{k:t[k] for k in ("success","grasped","lifted","collision","phases")})
        save(folder/"result.json",row)
        print(m,group,i,row["success"],row["grasped"],row["collision"],flush=True)


def run(offset,shards):
    fn=ast.parse(inspect.getsource(audit.base.run)).body[0]
    stop=next(i for i,node in enumerate(fn.body) if isinstance(node,ast.For))
    fn.body=fn.body[:stop]+ast.parse("work(simulate,mode,offset,shards)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<frozen simulator>","exec")
    study=audit.rule.prev.study
    for mode in sorted({m for m,g,i in jobs()[offset::shards]},reverse=True):
        with patch.object(study,"controller_factory",instrument(study.controller_factory,mode)):
            scope=dict(vars(audit.base),work=work,mode=mode)
            exec(code,scope)
            scope["run"](offset,shards)


if __name__=="__main__":
    run(int(sys.argv[1]),int(sys.argv[2]))
