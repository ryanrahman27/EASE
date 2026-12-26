"""E216. Independent height and descent-clearance ablations on the E215 arm."""
import ast
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import closing_retreat_test as prev

ROOT = Path("outputs/ease_descent_height_clearance_v1")
read, save, audit = prev.read, prev.save, prev.audit
HEIGHT = [("fresh", i) for i in (0, 2, 4, 5, 9, 11)]
CONTROLS = [("fresh", i) for i in (3, 6, 10)] + [("old", i) for i in (0, 2, 4)]
TARGET = ("fresh", 7)
COHORT = {"base": [TARGET, *HEIGHT, *CONTROLS], "height": [*HEIGHT, *CONTROLS],
          "sustained": [*HEIGHT, *CONTROLS],
          "clearance": [TARGET, *CONTROLS]}


def folder(mode, group, i):
    return ROOT/mode/group/f"case_{i:02d}"


def controller(original, mode, *, base_factory=None, event_file="e216_events.json"):
    if base_factory is None:
        base_factory = prev.instrument(prev.instrument(original, "retreat"), "descent_align")
    def factory():
        build = base_factory()
        def wrap(dest, targets, logs):
            arm, goals, rollout = build(dest, targets, logs)
            events = []
            z_history = []
            standard_alignment = prev.alignment
            projector = prev.control.prior.project
            class Arm(arm):
                def step(self, action, aperture):
                    if getattr(self,"clearance_controller",None) is None or self.phase != "descend":
                        return super().step(action,aperture)
                    z = self.data.site_xpos[self.site,2]
                    z_history.append(float(z))
                    # Absolute height and recent progress are measured on the live trajectory.
                    stalled = len(z_history)>=21 and z-.24>.024 and z_history[-9]-z<.002
                    if mode in ("height","sustained") and (stalled or (mode=="sustained" and events)):
                        def weighted(env):
                            events.append(dict(index=len(logs),phase=self.phase,z_mm=1000*z,
                                               drop_over_eight_mm=1000*(z_history[-9]-z)))
                            return standard_alignment(env,height_weight=4.)
                        with patch.object(prev,"alignment",weighted):
                            return super().step(action,aperture)
                    if mode=="clearance":
                        effective, gradients, raw = prev.self_constraints(self)
                        if min(raw)<.04:
                            def project(u,b,q,d,g,h):
                                v, status, rhs = projector(u,b,q,np.r_[d,effective],np.vstack((g,gradients)),h)
                                events.append(dict(index=len(logs),phase=self.phase, min_mm=float(1000*min(raw)),
                                                   fallback=status["fallback"]))
                                return v,status,rhs[:len(d)]
                            # Even outside the table activation band, project both sets
                            # of barriers once using the selected E215 nominal and metric.
                            with (patch.object(prev.control.prior,"project",project),
                                  patch.object(prev.control.prior,"ACTIVATION",np.inf)):
                                return super().step(action,aperture)
                    return super().step(action,aperture)
            def record(env,home,c,**kwargs):
                trial=rollout(env,home,c,**kwargs)
                save(dest/event_file,events)
                return trial
            return Arm,goals,record
        return wrap
    return factory


def work(simulate, mode, offset, shards):
    for group,i in COHORT[mode][offset::shards]:
        dest=folder(mode,group,i)
        if (dest/"result.json").exists(): continue
        task=read(audit.FRESH/"fresh_cases.json" if group=="fresh" else audit.OLD/"cases.json")[i]
        trial=simulate(task,"e120_ensemble",dest,10**9)
        events=read(dest/"e216_events.json")
        assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
        row=dict(mode=mode,group=group,case=i,changes=len(events),
                 **{k:trial[k] for k in ("success","grasped","lifted","collision")})
        save(dest/"result.json",row)
        print(row,flush=True)


def run(mode,offset,shards):
    study=audit.rule.prev.study
    fn=ast.parse(inspect.getsource(audit.base.run)).body[0]
    stop=next(i for i,node in enumerate(fn.body) if isinstance(node,ast.For))
    fn.body=fn.body[:stop]+ast.parse("work(simulate,mode,offset,shards)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<frozen simulator>","exec")
    with patch.object(study,"controller_factory",controller(study.controller_factory,mode)):
        scope=dict(vars(audit.base),work=work,mode=mode)
        exec(code,scope)
        scope["run"](offset,shards)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
