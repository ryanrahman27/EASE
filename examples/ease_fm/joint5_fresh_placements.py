"""E212 prospective replication of the two frozen E211 clearance-metric variants."""
import ast
from contextlib import nullcontext
import inspect
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import joint5_own_history as rule
from . import prospective_calibration_panel as base

ROOT=Path("outputs/ease_joint5_fresh_placements_v1")
MODES=("native","excitation","half")
SOURCE=Path(__file__).resolve().parent


def confirm():
    for path,expected in base.read(ROOT/"lock.json")["inputs"].items():
        assert base.digest(path)==expected,path
    base.verify()


def prepare():
    if (ROOT/"lock.json").exists():
        confirm()
        return
    assert not ROOT.exists() or not any(ROOT.iterdir())
    base.verify()
    old=base.read(base.ROOT/"cases.json")
    prior=base.read(rule.ROOT/"hashes.json")
    assert base.digest(SOURCE/"joint5_own_history.py")==prior["source/joint5_own_history.py"]
    study_arm=old[100]["arm"]["seed"]
    bodies={r["arm"]["seed"]:r for r in old}
    others=np.random.default_rng(212).choice(sorted(set(bodies)-{study_arm}),2,replace=False)
    ids=[study_arm,*map(int,others)]
    cases=[]
    for arm,count in zip(ids,(8,4,4)):
        rng=np.random.default_rng([212,arm])
        xy=np.array([.245,-.16])+np.column_stack([(rng.permutation(count)+rng.random(count))/count for _ in range(2)])*[.210,.32]
        for x,y in xy:
            i=len(cases)
            cases.append(dict(case=i,arm=bodies[arm]["arm"],home=bodies[arm]["home"],xy=[x,y],
                target=[x,y+(.06 if y<.08 else -.06)],calibration_seed=212000+i,validation=False))
    old_xy={tuple(t["xy"]) for t in old+base.read(base.FIT/"cases.json")}
    from .grasp_divergence_replay import PANELS
    for folder in PANELS.values():
        old_xy.update(tuple(t["xy"]) for t in base.read(folder/"cases.json"))
    for row in base.read(rule.prev.PAIR_FILE):
        for side in ("near_failure","near_grasp"):
            if row.get(side):old_xy.add(tuple(row[side]["xy_m"]))
    assert len(old_xy.intersection(tuple(t["xy"]) for t in cases))==0
    assert len({tuple(t["xy"]) for t in cases})==16
    base.save(ROOT/"cases.json",cases)
    base.save(ROOT/"protocol.json",dict(study="E212",population="Fresh simulated placements on existing six-joint fitting arms. Eight on the case 100 body and four each on two other E198 arms drawn without replacement with seed 212.",
        sampling="One Latin hypercube per arm over original E198 XY range and same placement-target convention. RNG [212,arm]. Unique calibration seed per placement, identical across conditions. No exclusion or replacement based on outcomes.",
        conditions=list(MODES),frozen="Native E120 and E211 excitation and half rules verbatim, starting at descent command 9, with original baseline recovery, guards, probe, controller and scoring.",
        endpoint="Complete placement success on all 16 starts per condition. Report per arm, common outcomes, gains/losses in all three pairwise contrasts, grasps, lifts and forbidden collisions. No tuning or early stopping for outcomes.",
        videos="For each unordered method pair render one triplet of outcomes via two-panel comparisons: first case by ID of each observed success/failure combination (00,01,10,11). Preserve complete states for every run.",
        verification="Within-case identical calibration, initial estimator, action/trace/state prefix through descent command 8 (or all if never eligible), baseline nominal request at first intervention and frozen bias. Replay E211 choices from past observed motion."))
    locked=[ROOT/"cases.json",ROOT/"protocol.json",Path(__file__),SOURCE/"joint5_own_history.py",SOURCE/"joint4_descent.py",base.ROOT/"lock.json",rule.ROOT/"hashes.json"]
    inputs=base.read(base.ROOT/"lock.json")|{str(p):base.digest(p) for p in locked}
    base.save(ROOT/"lock.json",dict(locked_utc=datetime.now(timezone.utc).isoformat(),inputs=inputs))
    print("Locked",ids,base.digest(ROOT/"cases.json"),flush=True)


def execute(simulate,mode,offset,shards):
    for task in base.read(ROOT/"cases.json")[offset::shards]:
        case=task["case"]
        folder=ROOT/mode/f"case_{case:02d}"
        if (folder/"outcome.json").exists():
            continue
        t=simulate(task,"e120_ensemble",folder,10**9)
        assert t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
        base.save(folder/"outcome.json",dict(case=case,arm=task["arm"]["seed"],mode=mode,
            **{k:t[k] for k in ("success","grasped","lifted","collision","steps")}))
        print(mode,case,t["success"],flush=True)


def run(offset,shards):
    confirm()
    fn=ast.parse(inspect.getsource(base.run)).body[0]
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body=fn.body[:stop]+ast.parse("execute(simulate,mode,offset,shards)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<frozen E198 simulator>","exec")
    study=rule.prev.study
    for mode in MODES:
        context=nullcontext() if mode=="native" else patch.object(study,"controller_factory",rule.factory(study.controller_factory,mode))
        with context:
            scope=dict(vars(base),mode=mode,execute=execute)
            exec(code,scope)
            scope["run"](offset,shards)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        run(int(sys.argv[1]),int(sys.argv[2]))
