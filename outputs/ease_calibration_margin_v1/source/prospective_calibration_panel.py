"""E198 prospective calibration panel. Run as python -m examples.ease_fm.prospective_calibration_panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path("outputs/ease_calibration_prospective_v1")
OLD = Path("outputs/ease_calibration_switch_prediction_v1")
FIT = Path("outputs/ease_push_cohort_v1")
SOURCE = Path(__file__).resolve().parent
EXCLUDED = {1850102,1850103,1850110}
N = 8


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p,value):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,p)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    lock=read(ROOT/"lock.json")
    for p,h in lock.items():
        if digest(p)!=h:
            raise ValueError(f"Frozen input changed: {p}")


def prepare():
    if (ROOT/"lock.json").exists():
        verify()
        return
    if ROOT.exists():
        raise FileExistsError(ROOT)
    archive=read(OLD/"result_hashes.json")
    weights=read(OLD/"protocol.json")["frozen"]
    for name in ["folds.json","protocol.json","source/calibration_switch_prediction.py","source/three_way_switch.py"]:
        assert digest(OLD/name)==archive[name]
    for p,h in weights.items():
        assert digest(p)==h
    folds={f["held_arm"]:f for f in read(OLD/"folds.json") if f["model"]=="calibration"}
    bodies=sorted((b for b in read(FIT/"bodies.json") if b["arm"]["seed"] not in EXCLUDED),key=lambda b:b["arm"]["seed"])
    assert len(bodies)==13
    tasks=[]
    for b in bodies:
        arm=b["arm"]["seed"]
        assert arm in folds and arm not in folds[arm]["train_arms"] and len(folds[arm]["train_arms"])==15
        for panel in range(2):
            # Independent 4-point Latin hypercubes within each arm and block.
            rng=np.random.default_rng([198,arm,panel])
            uv=np.column_stack([(rng.permutation(N//2)+rng.random(N//2))/(N//2) for _ in range(2)])
            for x,y in np.array([.245,-.16])+uv*np.array([.210,.32]):
                i=len(tasks)
                tasks.append(dict(case=i,arm=b["arm"],home=b["home"],xy=[x,y],target=[x,y+(.06 if y<.08 else -.06)],
                                  validation=False,block=panel,calibration_seed=198000+i))
    old={(t["arm"]["seed"],*t["xy"]) for t in read(FIT/"cases.json")}
    pairs={(t["arm"]["seed"],*t["xy"]) for t in tasks}
    assert len(pairs)==len(tasks)==104 and not old.intersection(pairs)
    save(ROOT/"cases.json",tasks)
    save(ROOT/"folds.json",{a:folds[a] for a in sorted(folds) if a not in EXCLUDED})
    save(ROOT/"protocol.json",dict(study="E198",design="Prospective placements on 13 existing six-joint fitting bodies outside the E187/E195 follow-up. Every evaluation body excluded from its own saved E197 fit.",
        panels="Two independent precommitted four-placement Latin hypercubes per arm. Finish both regardless of results. No replacement or outcome filtering. Track all starts.",
        rule="Original 24 calibration features, fold scaler and two ridge outputs, strict margin 0.05, ties at passing margin favor 3. No parameter fitting.",
        primary="Paired completed pick-and-place tasks across all 104 starts, selected continuation versus E120 throughout. Report both blocks and each arm. Invalid decision opportunities fall back to E120.",
        eligibility="As in E195: three completed consecutive descent commands, still descending with no earlier pad/cube contact, and descent continues through the six-command opportunity for a three-way comparison. Report all fallback reasons and eligible-only contrast.",
        controls="E120, always switch at 3, always switch at 6 on eligible opportunities. Simulate matched alternatives from identical calibration; no extra probes. Score paired rescues and losses.",
        evidence="More completions in both fixed blocks, with gains distributed across arms, would support replication. Retain flat or negative results and do not tune on this panel.",
        versions=dict(frozen_rule="E197",recovery="E180 bounded alignment",baseline="E120 frozen bias ensemble"),
        features=read(OLD/"protocol.json")["primary_inputs"],frozen=weights))
    protected=[Path(__file__),ROOT/"cases.json",ROOT/"folds.json",ROOT/"protocol.json",OLD/"source/calibration_switch_prediction.py",
               OLD/"source/three_way_switch.py",SOURCE/"descent_history_switch.py",SOURCE/"case25_switch.py",
               SOURCE/"fresh_recovery.py",SOURCE/"fresh_recovery_core.py",SOURCE/"bounded_history_correction.py",
               SOURCE/"training_estimator_core.py",SOURCE/"pick_place_control.py"]
    protected=[Path(os.path.relpath(p)) for p in protected]
    save(ROOT/"lock.json",{**weights,**{p.as_posix():digest(p) for p in protected}})
    verify()
    print("Locked",len(tasks),"placements on",len(bodies),"fitting arms",flush=True)


def choose(c,fold,columns):
    import sys
    sys.path.insert(0,str((OLD/"source").resolve()))
    from calibration_switch_prediction import calibration_features
    values=calibration_features(c)
    x=np.asarray([values[k] for k in columns])
    z=(x-fold["mean"])/fold["scale"]
    scores=np.asarray(fold["coefficients"])@z+fold["intercept"]
    assert np.all(np.isfinite(scores))
    return (("a3","a6")[np.argmax(scores)] if max(scores)>.05 else "baseline"),scores.tolist()


def run(offset,shards):
    os.environ.setdefault("MUJOCO_GL","glfw" if os.name=="nt" else "egl")
    from . import descent_history_switch as study
    from . import training_estimator_core as core
    import torch
    verify()
    tasks=read(ROOT/"cases.json")
    folds=read(ROOT/"folds.json")
    columns=read(ROOT/"protocol.json")["features"]
    study.control.AXES.update(read(study.control.ROOT/"axis_catalog.json"))
    _,models,_=study.control.old.broad.setup()
    torch.set_num_threads(1)
    bounded=study.control.old.broad.previous
    build=study.controller_factory()
    original_calibrate=core.calibrate
    predict_native=core.LocalPose.predict

    def simulate(task,method,folder,switch):
        case=task["case"]
        for sub in ("trials","states","actions","planning"):
            (folder/sub).mkdir(parents=True,exist_ok=True)
        cache={}
        clock={}
        logs=[]
        arm,targets,rollout=build(folder,core.targets,logs)
        def initialize(env,home,c,**kwargs):
            clock.update(env=env,offset=env.steps)
            return rollout(env,home,c,**kwargs)
        def calibrate(env,home,c,seed):
            assert seed==38000+case
            return original_calibrate(env,home,c,task["calibration_seed"])
        def predict(c):
            if clock["env"].steps-clock["offset"] >= switch:
                return np.linalg.solve(c.gram,c.cross).T,c.bias
            role="correction" if c.model is models["correction_0"] else "reference"
            key=(c.gram.tobytes(),c.cross.tobytes())
            if role not in cache or cache[role][0]!=key:
                active=c.model
                try:
                    predictions=[]
                    for seed in range(3):
                        c.model=models[f"{role}_{seed}"]
                        predictions.append(predict_native(c)[0])
                    cache[role]=(key,np.mean(predictions,axis=0))
                finally:
                    c.model=active
            return cache[role][1].copy(),c.bias
        with (patch.object(core,"ROOT",folder),patch.object(bounded,"ROOT",folder),
              patch.object(core,"PickPlace",arm),patch.object(core,"targets",targets),
              patch.object(core,"calibrate",calibrate),patch.object(core,"probe_rollout",initialize),
              patch.object(core.LocalPose,"predict",predict)):
            trial,_=bounded.evaluate(case,task,method,models["reference_0"],models["correction_0"],"bounded",save=True)
        return trial
    for task in tasks[offset::shards]:
        case=task["case"]; out=ROOT/f"case_{case}"
        if (out/"outcome.json").exists():
            continue
        baseline=simulate(task,"e120_ensemble",ROOT/"online",10**9)
        trace=baseline["trace"]
        lo=next((i for i,r in enumerate(trace) if r["phase"]=="descend"),None)
        why=None
        if lo is None or lo<1 or lo+6>=len(trace) or any(r["phase"]!="descend" for r in trace[lo:lo+7]):
            why="incomplete_descent_window"
        elif any(r["pads"] or any("cube" in pair for pair in r["bad"]) for r in trace[:lo+3]):
            why="early_contact"
        decision,scores=choose(baseline["calibration"],folds[str(task["arm"]["seed"])],columns)
        selected=decision if why is None else "baseline"
        trials={"baseline":baseline}
        for n in (3,6):
            if why is not None:
                trials[f"a{n}"]=baseline
                continue
            alt=simulate(task,f"after_{n}",out/f"after_{n}",lo+n)
            assert alt["trace"][:lo+n]==trace[:lo+n] and alt["calibration"]==baseline["calibration"]
            with np.load(ROOT/"online/states"/f"{case}_e120_ensemble_frozen_bias.npz") as first, np.load(out/f"after_{n}/states"/f"{case}_after_{n}_frozen_bias.npz") as other:
                np.testing.assert_array_equal(first["states"][:lo+n],other["states"][:lo+n])
            trials[f"a{n}"]=alt
        success={k:t["success"] for k,t in trials.items()}
        save(out/"outcome.json",dict(case=case,body=task["arm"]["seed"],block=task["block"],eligible=why is None,
             fallback=why,raw_choice=decision,choice=selected,scores=scores,success=success,chosen_success=success[selected],
             collision={k:t["collision"] for k,t in trials.items()},k3=None if lo is None else lo+3,k6=None if lo is None else lo+6))
        print(f"case {case} saved",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["prepare","run"])
    parser.add_argument("offset",type=int,nargs="?",default=0)
    parser.add_argument("shards",type=int,nargs="?",default=1)
    args=parser.parse_args()
    prepare() if args.mode=="prepare" else run(args.offset,args.shards)


