"""E195 follow-up. Lock a scalar gap rule before collecting fresh placements."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from . import push_cohort as runner, training_estimator_core as core
from .rescue_timing import ROOT,previous,read,save,digest

FRESH=ROOT/"fresh"


def prepare():
    if (FRESH/"lock.json").exists():return
    for sub in ("states","trials","actions","planning","clearance"):
        (FRESH/"online"/sub).mkdir(parents=True,exist_ok=True)
    old=read(ROOT/"rows.json"); events=read(ROOT/"exclusive_rescues.json")
    folds={}
    for arm in sorted({r["body"] for r in old}):
        train=[r for r in old if r["cohort"]=="E185" and r["body"]!=arm and r["timing"]!="other"]
        med=[float(np.median([r["features"]["gap_xy"] for r in train if r["timing"]==g])) for g in ("early_only","late_only")]
        folds[str(arm)]=dict(early_cut_mm=sum(med)/2,training_medians=med,train_cases=[r["case"] for r in train])
    cases=read(previous.ARCHIVES["E187"]/"cases.json");tasks=[];records=[]
    existing={(t["arm"]["seed"],*t["xy"]) for base in previous.ARCHIVES.values() for t in read(base/"cases.json")}
    runner.AXES.update(read(runner.study.control.ROOT/"axis_catalog.json"))
    for arm in sorted({r["body"] for r in events if r["cohort"]=="E187"}):
        rng=np.random.default_rng([195,arm])
        for tag in ("early_only","late_only"):
            group=[r["case"] for r in events if r["body"]==arm and r["cohort"]=="E187" and r["timing"]==tag]
            anchors=rng.permutation(group)
            for j in range(12):
                anchor=int(anchors[j%len(anchors)]);t=cases[anchor]
                for _ in range(1000):
                    xy=np.array(t["xy"])+rng.normal(0,(.002,.005,.010)[j%3],2)
                    if np.any(xy< [.235,-.17]) or np.any(xy>[.465,.17]) or (arm,*xy) in existing:continue
                    target=xy+[0,.06 if xy[1]<.08 else -.06]
                    env=runner.PickPlace(runner.Arm(**t["arm"]),xy,target);env.reset(t["home"])
                    if not env.contacts()[1]:break
                else:raise RuntimeError("Placement generation exhausted")
                existing.add((arm,*xy));i=len(tasks)
                tasks.append(t|dict(xy=xy.tolist(),target=target.tolist(),round=0,anchors=[f"E187-{anchor}"],region=tag))
                records.append(dict(case=i,body=arm))
    save(FRESH/"cases.json",tasks);save(FRESH/"round_0.json",dict(first=0,end=len(tasks),tasks=tasks))
    save(FRESH/"online/records.json",records);save(FRESH/"gap_folds.json",folds)
    save(FRESH/"protocol.json",dict(weights=read(previous.ARCHIVES["E187"]/"protocol.json")["weights"],
        selection="Exploratory gap feature identified from archived cohorts. Frozen before fresh outcomes: 72 new fitting placements on three arms, 12 jittered placements per historical rescue direction per arm. New calibration seeds 58000+case. No outcome-based early stopping.",
        rule="At the third command switch early if horizontal distance to commanded goal is at least the midpoint of the two other-arm E185 class medians; otherwise switch at six. Also apply the unchanged E195 multivariate gripper score. Evaluate initial contact-free eligible cases and count all exclusions."))
    locked=read(previous.ROOT/"protocol.json")["frozen"]|{str(p):digest(p) for p in (FRESH/"gap_folds.json",FRESH/"cases.json",FRESH/"protocol.json",ROOT/"folds.json",Path(__file__))}
    save(FRESH/"locked.json",locked);save(FRESH/"lock.json",dict(ready=True,n=len(tasks)))


def simulate(shard):
    calibrate=core.calibrate
    def calibrated(env,home,c,seed):
        return calibrate(env,home,c,seed+20000)
    with (patch.object(runner,"ROOT",FRESH),patch.object(runner,"BASE",FRESH/"online"),
          patch.object(runner,"SHARDS",6),patch.object(runner.study,"CHECKS",(3,6)),patch.object(core,"calibrate",calibrated)):
        runner.worker(shard,0)


if __name__=="__main__":
    prepare()
    if sys.argv[1]=="run":
        with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(simulate,range(6)))
