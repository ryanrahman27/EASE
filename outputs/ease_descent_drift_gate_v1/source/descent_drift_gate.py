"""E213. Decide once, after eight native descent commands, using only observed tool travel."""
import ast
from contextlib import nullcontext
from datetime import datetime,timezone
import inspect
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import joint5_fresh_placements as panel

base,rule=panel.base,panel.rule
ROOT=Path("outputs/ease_descent_drift_gate_v1")
MODES=("native","excitation","gate")


def measurements(start,end):
    delta=1000*(np.asarray(end)-start)
    lateral=float(np.linalg.norm(delta[:2]))
    down=float(-delta[2])
    return dict(lateral_mm=lateral,down_mm=down,scale=bool(3*lateral>max(1.,down)))


def prepare():
    if (ROOT/"lock.json").exists():
        confirm()
        return
    panel.confirm()
    assert not ROOT.exists() or not any(ROOT.iterdir())
    cases=base.read(panel.ROOT/"cases.json")
    task=cases[4]
    assert task["arm"]==cases[6]["arm"] and task["home"]==cases[6]["home"]
    rng=np.random.default_rng([213,task["arm"]["seed"]])
    n=12
    coords=[.245,-.16]+np.column_stack([(rng.permutation(n)+rng.random(n))/n for _ in range(2)])*[.210,.32]
    fresh=[dict(task,case=i,xy=[x,y],target=[x,y+(.06 if y<.08 else -.06)],calibration_seed=213000+i)
           for i,(x,y) in enumerate(coords)]
    old=cases+base.read(base.ROOT/"cases.json")+base.read(base.FIT/"cases.json")
    assert not {tuple(t["xy"]) for t in old}&{tuple(t["xy"]) for t in fresh}
    base.save(ROOT/"fresh_cases.json",fresh)
    base.save(ROOT/"protocol.json",dict(study="E213",design="Exploratory gate motivated by the known E212 discordances on placements 4 and 6. Also apply to every archived E212 case; these cases are development evidence. Prospectively run all three conditions on 12 new same-arm placements, with no exclusions or changes after seeing outcomes.",
        gate="At the start of descent command 9 compare gripper position to its position at descent entry. If three times net horizontal travel exceeds max(1 mm, downward travel), enable frozen E211 excitation scaling for the rest of descent, including routes. Otherwise keep native E120. Only gripper history, phase clock and the existing E211 features enter the gate. No cube position, case ID, other trajectory, oracle dynamics or outcome. Short descents stay native.",
        conditions="Native, unconditional E211 own-history scaling, latched gate. E120, recovery, original protections, phase budgets and scoring are frozen.",
        replay="Compare native vs both E212 scaling variants on cases 4 and 6 at all shared descent commands. Report first command delta >1e-6 mrad, first gripper displacement difference >1e-6 mm and first cumulative gripper separation >=1 mm. Intervene with the live gate on both cases.",
        evaluation="Full placements, grasp/lift/collision, gains/losses by placement, and retrospective E212 branch selection separate from the fresh comparison. Each live gate must match its selected native or excitation trajectory throughout. Save matched success and failure replays, including both diagnostic cases."))
    files=[ROOT/"fresh_cases.json",ROOT/"protocol.json",Path(__file__),Path(rule.__file__),panel.ROOT/"lock.json",panel.ROOT/"result_hashes.json"]
    base.save(ROOT/"lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs={str(p):base.digest(p) for p in files}))
    confirm()
    print("Locked 12 placements",base.digest(ROOT/"fresh_cases.json"),flush=True)


def confirm():
    panel.confirm()
    for p,h in base.read(ROOT/"lock.json")["inputs"].items():
        assert base.digest(p)==h,p


def gated_factory(original):
    build=rule.factory(original,"excitation")
    def factory():
        make=build()
        def gate(folder,targets,logs):
            arm,go,roll=make(folder,targets,logs)
            class Gated(arm):
                def step(self,act,aperture):
                    if getattr(self,"clearance_controller",None) is None or self.phase!="descend":
                        return super().step(act,aperture)
                    k=getattr(self,"gate_count",0)+1
                    self.gate_count=k
                    if k==1:
                        self.gate_start=self.observe()["position"].copy()
                    if k==9:
                        self.gate_decision=measurements(self.gate_start,self.observe()["position"])
                        base.save(folder/"gate.json",self.gate_decision)
                    if k<9 or self.gate_decision["scale"]:
                        return super().step(act,aperture)
                    choose=rule.select
                    def native(mode,native,analytical,motions,errors):
                        _,_,frac,loss=choose(mode,native,analytical,motions,errors)
                        return native,"native",frac,loss
                    with patch.object(rule,"select",native):
                        return super().step(act,aperture)
            return Gated,go,roll
        return gate
    return factory


def work(simulate,mode,group,offset,shards):
    tasks=base.read(ROOT/"fresh_cases.json") if group=="fresh" else [t for t in base.read(panel.ROOT/"cases.json") if t["case"] in (4,6)]
    for t in tasks[offset::shards]:
        i=t["case"]
        folder=ROOT/group/mode/f"case_{i:02d}"
        if (folder/"outcome.json").is_file():
            continue
        trial=simulate(t,"e120_ensemble",folder,10**9)
        assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
        base.save(folder/"outcome.json",{k:trial[k] for k in ("success","grasped","lifted","collision","steps")})
        print(group,mode,i,trial["success"],flush=True)


def run(group,offset,shards):
    confirm()
    fn=ast.parse(inspect.getsource(base.run)).body[0]
    stop=next(i for i,node in enumerate(fn.body) if isinstance(node,ast.For))
    fn.body=fn.body[:stop]+ast.parse("work(simulate,mode,group,offset,shards)").body
    program=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E198 native simulator>","exec")
    study=rule.prev.study
    for mode in MODES if group=="fresh" else ("gate",):
        factory=study.controller_factory
        context=(nullcontext() if mode=="native" else patch.object(study,"controller_factory",
                 gated_factory(factory) if mode=="gate" else rule.factory(factory,"excitation")))
        with context:
            scope=dict(vars(base),mode=mode,work=work,group=group)
            exec(program,scope)
            scope["run"](offset,shards)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
