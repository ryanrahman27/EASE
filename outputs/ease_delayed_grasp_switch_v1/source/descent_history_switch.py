"""E184 fitting-only paired switch continuations and causal kinematic features."""
from pathlib import Path
import sys
import shutil
from unittest.mock import patch
import numpy as np
from .case25_switch import controller_factory
from . import fresh_recovery as control
from .fresh_recovery import read, save, fingerprint

ROOT=Path("outputs/ease_descent_history_switch_v1")
FIT=Path("outputs/ease_readiness_recovery_v1")
BASE=FIT/"bounded_alignment"
CHECKS=(3,6)
FEATURES=("online_rmse_mm","analytical_rmse_mm","model_disagreement_mm","lateral_travel_mm","downward_travel_mm","rms_joint_travel_rad")


def prepare():
    ROOT.mkdir(exist_ok=False)
    (ROOT/"source").mkdir()
    for p,h in {**read(FIT/"frozen.json"),**read(FIT/"protocol.json")["checkpoints"]}.items():assert fingerprint(p)==h
    save(ROOT/"protocol.json",dict(experiment="E184",source=str(BASE),cases=48,checkpoints=CHECKS,features=FEATURES,
        rule="After 3 and 6 completed descent commands, if still descending, switch permanently if predicted paired utility gain >0.10, else continue online. Separate fixed ridge fits with lambda 10 per checkpoint, features standardized on training body, intercept unpenalized. Two leave-one-body-out folds. Also fit secondary risk score with same regression for baseline peak drift >1mm. No outcome-based tuning.",
        utility="2*task success - collision + successful placement with peak preclose drift <=1mm. Prefer task success and compare observed peak drift, early timing and ordinal utility. Already moved cases retained. Diagnostic before-motion cutoff 1e-6 mm on sampled XY displacement from original placement.",
        evaluation="Reconstruct sequential rule by selecting an exactly replayed complete branch, with fallback to E180 online. Comparators never switch, always switch at either checkpoint, and retrospective best of available branches.",
        weights=read(FIT/"protocol.json")["checkpoints"]))
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)


def outcome(trial,xy):
    close=next(i for i,r in enumerate(trial["trace"]) if r["phase"]=="close")
    drift=np.linalg.norm(np.asarray([r["object"][:2] for r in trial["trace"][:close]])-xy,axis=1)*1000
    return dict(success=trial["success"],collision=trial["collision"],peak_mm=float(max(drift)),steps=trial["steps"])


def features(logs,trial,lo,hi):
    # Each increment ends before the decision. The next pre-action q equals the
    # preceding post-action q. End-effector positions are measured observations.
    increments=[]
    for i in range(lo,hi):
        l=logs[i]
        dq=np.subtract(logs[i+1]["q_before"],l["q_before"])
        dx=np.subtract(trial["trace"][i]["position"],trial["trace"][i-1]["position"])
        online=np.asarray(l["estimator_jacobian"])[:3]@dq
        analytic=np.linalg.solve(l["estimator_gram"],l["estimator_cross"]).T[:3]@dq
        increments.append([np.linalg.norm(online-dx),np.linalg.norm(analytic-dx),
                           np.linalg.norm(online-analytic),np.linalg.norm(dx[:2]),-dx[2],np.linalg.norm(dq)])
    a=np.asarray(increments)
    return [*list(1000*np.sqrt(np.mean(a[:,:3]**2,axis=0))),1000*sum(a[:,3]),1000*sum(a[:,4]),float(np.sqrt(np.mean(a[:,5]**2)))]


def worker(offset,shards):
    control.AXES.update(read(control.ROOT/"axis_catalog.json"))
    tasks=read(FIT/"cases.json")
    _,models,_=control.old.broad.setup()
    bounded=control.old.broad.previous
    core=bounded.core
    build=controller_factory()
    for rec in read(BASE/"records.json")[offset::shards]:
        case=rec["case"]; task=tasks[case]; assert not task["validation"]
        stem=f"{case}_e120_ensemble_frozen_bias"
        original=read(BASE/"trials"/f"{stem}.json")
        reference=np.load(BASE/"states"/f"{stem}.npz")["states"]
        history=read(BASE/"clearance"/f"{stem}.json")
        lo=next(i for i,r in enumerate(history) if r["phase"]=="descend")
        assert lo>0
        xy=np.array(task["xy"])
        for count in CHECKS:
            folder=ROOT/f"case_{case}"/f"after_{count}"
            if (folder/"result.json").exists():continue
            folder.mkdir(parents=True,exist_ok=True)
            switch=lo+count
            row=dict(case=case,body=rec["body"],checkpoint=count,switch=switch,baseline=outcome(original,xy),eligible=history[switch]["phase"]=="descend")
            if not row["eligible"]:
                save(folder/"result.json",row)
                continue
            row["x"]=features(history,original,lo,switch)
            row["pre_peak_mm"]=float(1000*max(np.linalg.norm(np.asarray(r["object"][:2])-xy) for r in original["trace"][:switch]))
            for sub in ("planning","actions","states","trials"):(folder/sub).mkdir(exist_ok=True)
            logs=[]
            arm,targets,rollout=build(folder,core.targets,logs)
            saved_predict=core.LocalPose.predict
            clock={};cache={}
            def initialize(env,home,c,**kwargs):
                clock.update(env=env,offset=env.steps)
                return rollout(env,home,c,**kwargs)
            def predict(c):
                if clock["env"].steps-clock["offset"]>=switch:
                    return np.linalg.solve(c.gram,c.cross).T,c.bias
                role="correction" if c.model is models["correction_0"] else "reference"
                key=(c.gram.tobytes(),c.cross.tobytes())
                if role not in cache or cache[role][0]!=key:
                    active=c.model
                    try:
                        predictions=[]
                        for seed in range(3):
                            c.model=models[f"{role}_{seed}"]
                            predictions.append(saved_predict(c)[0])
                        cache[role]=(key,np.mean(predictions,axis=0))
                    finally:c.model=active
                return cache[role][1].copy(),c.bias
            method=f"after_{count}"
            with (patch.object(core,"ROOT",folder),patch.object(bounded,"ROOT",folder),
                  patch.object(core,"PickPlace",arm),patch.object(core,"targets",targets),
                  patch.object(core,"probe_rollout",initialize),patch.object(core.LocalPose,"predict",predict)):
                trial,_=bounded.evaluate(case,task,method,models["reference_0"],models["correction_0"],"bounded",save=True)
            states=np.load(folder/"states"/f"{case}_{method}_frozen_bias.npz")["states"]
            np.testing.assert_array_equal(states[:switch],reference[:switch])
            assert original["trace"][:switch]==trial["trace"][:switch] and original["calibration"]==trial["calibration"]
            assert logs[switch]["phase"]=="descend"
            row["switched"]=outcome(trial,xy)
            save(folder/"controller.json",logs)
            save(folder/"result.json",row)
        print(case,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:worker(int(sys.argv[1]),int(sys.argv[2]))
