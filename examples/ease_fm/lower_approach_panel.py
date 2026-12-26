"""E203 single approach-height intervention on E198 and E199 full panels."""
import ast
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import prospective_calibration_panel as frozen

ROOT=Path("outputs/ease_lower_approach_v1")
PANELS={"E198":Path("outputs/ease_calibration_prospective_v1"),"E199":Path("outputs/ease_calibration_variants_v1")}
read,save,digest=frozen.read,frozen.save,frozen.digest


def prepare():
    if (ROOT/"lock.json").exists():
        assert all(digest(p)==h for p,h in read(ROOT/"lock.json").items())
        return
    save(ROOT/"protocol.json",dict(study="E203",design="Exploratory intervention chosen from archived E202 pre-close geometry. Both panels' original outcomes already known. Frozen specification before new treatment outcomes.",
        treatment="Move only the approach target from nominal 0.330 m to 0.300 m. Same XY, all subsequent waypoints, budgets, gripper sequence, calibration, E120, controller and bounded recovery. No new sensing, privileged planner or parameters. This tests a shorter final descent without modifying any grasp checks.",
        evaluation="All 168 placements from E198 and E199. Count paired grasps, complete pick-and-place, collisions, rescued no-grasp cases and lost prior successes, including body and panel splits. Candidate requires positive net full task gains on BOTH panels and no increase in collisions on either before promotion. Fixed comparison; save failures regardless of outcome."))
    paths=[ROOT/"protocol.json",Path(os.path.relpath(__file__)),*(b/"lock.json" for b in PANELS.values()),Path("outputs/ease_grasp_divergence_v1/pairs.json")]
    save(ROOT/"lock.json",{p.as_posix():digest(p) for p in paths})


def run(offset,shards):
    prepare()
    from . import descent_history_switch as study
    factory=study.controller_factory
    def lower_factory():
        build=factory()
        def setup(folder,targets,logs):
            def adjusted(xy,target):
                for name,goal,aperture,budget in targets(xy,target):
                    if name=="approach":
                        assert abs(goal[2]-.33)<1e-12
                        goal=goal.copy();goal[2]=.30
                    yield name,goal,aperture,budget
            return build(folder,adjusted,logs)
        return setup
    fn=ast.parse(inspect.getsource(frozen.run)).body[0]
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body=fn.body[:stop]+ast.parse("""
for task in tasks[offset::shards]:
    case=task["case"];folder=output/f"case_{case}"
    if (folder/"result.json").exists():continue
    t=simulate(task,"lower_approach",folder,10**9)
    baseline=read(ROOT/"online/trials"/f"{case}_e120_ensemble_frozen_bias.json")
    assert t["initial_estimator"]==baseline["initial_estimator"] and t["calibration"]==baseline["calibration"]
    assert t["final_estimator"]["bias"]==baseline["final_estimator"]["bias"]
    first=t["trace"][0]
    assert first["phase"]=="approach"
    np.testing.assert_allclose(first["position_error"],np.linalg.norm(np.r_[task["xy"],.30]-first["position"]),atol=1e-10,rtol=0)
    assert (folder/"states"/f"{case}_lower_approach_frozen_bias.xml").read_bytes()==(ROOT/"online/states"/f"{case}_e120_ensemble_frozen_bias.xml").read_bytes()
    keys=("grasped","success","lifted","collision")
    save(folder/"result.json",dict(case=case,body=t["body"],panel=panel,native={k:baseline[k] for k in keys},lower={k:t[k] for k in keys}))
    print(panel,case,flush=True)
""").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E203 frozen E120 simulator>","exec")
    with patch.object(study,"controller_factory",lower_factory):
        for panel,root in PANELS.items():
            frozen.ROOT=root;sc=dict(vars(frozen),ROOT=root,output=ROOT/panel,panel=panel)
            exec(code,sc);sc["run"](offset,shards)


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else run(int(sys.argv[2]),int(sys.argv[3]))

