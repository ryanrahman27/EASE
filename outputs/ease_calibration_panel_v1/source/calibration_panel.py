"""E190. Reciprocal calibration-component interventions at fixed fitting placements."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
from time import time_ns
from unittest.mock import patch

import numpy as np

from . import push_cohort as cohort
from . import training_estimator_core as core
from .calibration_components import snapshot
from .contact_reversal import archives, read, save, digest
from .same_arm_switch import ROOT as E187

ROOT=Path("outputs/ease_calibration_panel_v1")
# One broad and one previously discordant fitting placement per axis family.
PLACEMENTS=(16,144,32,162,80,208,120,250)
PAIRS=((47,142),(1901,1902))
SWAPS=("native","motion","bias","both")
SEEDS=tuple(seed for pair in PAIRS for seed in pair)
BASE=cohort.ROOT


def donor(seed):
    return next(q for pair in PAIRS if seed in pair for q in pair if q!=seed)


def directory(case,seed,swap):
    return ROOT/"runs"/f"p{case}_s{seed}_{swap}"


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def prepare():
    ROOT.mkdir(exist_ok=False)
    for name in ("runs","videos","source"):(ROOT/name).mkdir()
    tasks=read(BASE/"cases.json"); selected={str(i):tasks[i] for i in PLACEMENTS}
    assert len({t["arm"]["seed"] for t in selected.values()})==4 and len({t["arm"]["family"] for t in selected.values()})==4
    frozen=read(E187/"locked.json")|read(E187/"protocol.json")["weights"]
    for f,h in frozen.items():assert digest(Path(f))==h
    save(ROOT/"placements.json",selected)
    save(ROOT/"protocol.json",dict(study="E190",source=str(BASE),placements=PLACEMENTS,
        selection="Four existing simulated six-joint fitting arms, one per axis family, excluding E189's arm. Each contributes its first E185 broad placement and a historical E185 case where the two controllers differed. Selection uses the earlier outcomes. No new-seed outcome selection.",
        calibration_id_pairs=PAIRS,rng_offset=38000,swaps=SWAPS,
        design="At each fixed placement test four physical 32-probe calibration sequences. Pair 47 with 142 and 1901 with 1902; transplant the paired donor's initial motion matrices, six-joint bias, or both. Native control and all swaps retain recipient history, joint state and velocity. Motion updates continue. Compare online E120 with a permanent switch after three descent commands under frozen recovery and identical budgets.",
        endpoints="Directional E189 pattern = both components reverse the sole native winner while neither single swap does. Reciprocal replication = pattern in both directions for a placement/seed pair. Report ties, all eligible denominators, native seed sensitivity and successes, and the within-state factorial interaction on binary completion (both - motion - bias + native) for each branch. These are dependent deterministic contrasts.",
        videos="Archive paired replays at each arm for available examples of E120-only, switch-only, both-success and both-failure outcomes. For any placement exhibiting a joint-only reversal also show its four conditions for the first such physical calibration.",frozen=frozen))
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)
    save(ROOT/"lock.json",{str(p):digest(p) for p in [ROOT/"protocol.json",ROOT/"placements.json",ROOT/"source"/Path(__file__).name]})


def run_cell(case,seed,swap,*,check=False):
    root=directory(case,seed,swap)
    if (root/"audit.json").exists():return
    if root.exists():
        root.rename(root.with_name(f"incomplete_{root.name}_{time_ns()}"))
    task=read(ROOT/"placements.json")[str(case)]
    other=donor(seed) if not check else 47
    for sub in ("states","trials","actions","planning","clearance"):(root/"online"/sub).mkdir(parents=True,exist_ok=True)
    tasks=[None]*case+[task]
    save(root/"cases.json",tasks);save(root/"round_0.json",dict(first=0,end=len(tasks),tasks=tasks))
    save(root/"online/records.json",[dict(case=case,body=task["arm"]["seed"])])
    save(root/"locked.json",read(ROOT/"lock.json"))
    save(root/"protocol.json",dict(weights=read(E187/"protocol.json")["weights"]))
    calibrate=core.calibrate
    assert core is cohort.study.control.old.broad.previous.core
    logs=[]
    def calibrated(env,home,c,original_seed):
        assert original_seed==38000+case and not c.local
        records=calibrate(env,home,c,38000+seed)
        native=snapshot(c)
        scratch=cohort.PickPlace(env.arm,env.xy,env.target)
        alt=core.LocalPose(env.n,c.model)
        alt_records=calibrate(scratch,home,alt,38000+other)
        alternate=snapshot(alt)
        assert all(native[k]!=alternate[k] for k in native)
        expected=native.copy()
        if swap in ("motion","both"):
            for name in ("gram","cross"):
                setattr(c,name,getattr(alt,name).copy());expected[name]=alternate[name]
        if swap in ("bias","both"):
            c.bias=alt.bias.copy();expected["bias"]=alternate["bias"]
        assert snapshot(c)==expected and not c.local and c.history.maxlen==32
        logs.append(dict(native=signature(native),donor=signature(alternate),assigned=signature(expected),
                         native_records=signature(records),donor_records=signature(alt_records),
                         initial={k:signature(v) for k,v in expected.items()}))
        return records
    with (patch.object(core,"calibrate",calibrated),patch.object(cohort,"ROOT",root),patch.object(cohort,"BASE",root/"online"),
          patch.object(cohort,"SHARDS",1),patch.object(cohort.study,"CHECKS",(3,))):
        cohort.worker(0,0)
    res=read(root/f"case_{case}/after_3/result.json")
    assert len(logs)==(2 if res["eligible"] else 1) and all(z==logs[0] for z in logs)
    physical_states=[];stats={}
    for method in (("E120","switch") if res["eligible"] else ("E120",)):
        f,stem,lf=archives(root,case,method)
        t=read(f/"trials"/f"{stem}.json");ll=read(lf)
        for k in ("gram","cross","bias"):assert signature(t["initial_estimator"][k])==logs[0]["initial"][k]
        assert signature(t["calibration"])==logs[0]["native_records"] and t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
        physical_states.append(signature([ll[0]["full_qpos_before"],ll[0]["full_qvel_before"]]))
        stats[method]=dict(first_contact_phase=next((r["phase"] for r in t["trace"] if r["pads"]),None),
                           recovery_used=any(r["route_active"] for r in ll),grasped=t["grasped"],lifted=t["lifted"])
        if check:
            bf,bs,bl=archives(BASE,case,method)
            assert t==read(bf/"trials"/f"{bs}.json") and ll==read(bl)
            np.testing.assert_array_equal(np.load(f/"states"/f"{stem}.npz")["states"],np.load(bf/"states"/f"{bs}.npz")["states"])
    assert len(set(physical_states))==1
    row=dict(case=case,body=task["arm"]["seed"],family=task["arm"]["family"],seed=seed,donor=other,swap=swap,
             physical_state=physical_states[0],calibration=logs[0],eligible=res["eligible"],switch_step=res["switch"],
             E120=res["baseline"],switch=res.get("switched",res["baseline"]),task_details=stats,archive_replication=check)
    save(root/"audit.json",row)


def block(args):
    case,seed=args
    for swap in SWAPS:run_cell(case,seed,swap)
    print(f"Completed placement {case}, calibration {seed}",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="check":run_cell(144,144,"native",check=True)
    elif sys.argv[1]=="batch":
        with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(block,product(PLACEMENTS,SEEDS)))
