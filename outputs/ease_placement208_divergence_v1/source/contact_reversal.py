"""E188: frozen-controller replay with read-only, native-substep contact logging."""
import gzip
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import mujoco
import numpy as np

from . import arm_pick_place, push_cohort
from .candidate_action_audit import read, save, digest
from .same_arm_switch import ROOT as SOURCE

ROOT=Path("outputs/ease_contact_reversal_v1")
CASES=(47,142)


def scene_dir(xy,cal):
    return ROOT/f"xy_{xy}_cal_{cal}"


def archives(root,i,method):
    if method=="E120":
        folder=root/"online";stem=f"{i}_e120_ensemble_frozen_bias"
        log=folder/"clearance"/f"{stem}.json"
    else:
        folder=root/f"case_{i}"/"after_3";stem=f"{i}_after_3_frozen_bias";log=folder/"controller.json"
    return folder,stem,log


def prepare():
    ROOT.mkdir(exist_ok=False);(ROOT/"source").mkdir();(ROOT/"videos").mkdir()
    original=read(SOURCE/"cases.json")
    assert original[47]["home"]==original[142]["home"] and original[47]["arm"]==original[142]["arm"]
    frozen=read(SOURCE/"locked.json")
    for f,h in frozen.items():assert digest(Path(f))==h
    for xy in CASES:
        for cal in CASES:
            folder=scene_dir(xy,cal)
            for sub in ("online/states","online/trials","online/actions","online/planning","online/clearance"):
                (folder/sub).mkdir(parents=True)
            # The original evaluator uses the case number to seed calibration.
            # Keep that identity and substitute only the placement/task.
            tasks=[None]*(cal+1);tasks[cal]=original[xy]
            save(folder/"cases.json",tasks)
            save(folder/"online/records.json",[dict(case=cal,body=tasks[cal]["arm"]["seed"])])
            save(folder/"round_0.json",dict(first=0,end=len(tasks),tasks=tasks))
            save(folder/"protocol.json",dict(weights=read(SOURCE/"protocol.json")["weights"]))
            save(folder/"locked.json",frozen)
    save(ROOT/"design.json",dict(source=str(SOURCE),placements=CASES,calibration_ids=CASES,
        calibration_seed_offset=38000,decisions=["E120","permanent analytical after three descent commands"],
        purpose="Two original replays and two crossed placement/calibration conditions. Full trajectories in both branches. No additional task interactions or changes to controller, planner, weights or limits.",
        timing="Action zero follows calibration. Substeps 1-20, 2 ms each. Contact geometry/force is from mj_step's solve; cube translation is from the resulting integrated free joint. Ignore resting table/cube support for first robot contact.",
        frozen=frozen))
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)


def run(xy,cal,diagnostic_root=None):
    root=scene_dir(xy,cal) if diagnostic_root is None else diagnostic_root
    current=None; segments=[]; last_env=None
    original_step=arm_pick_place.PickPlace.step; original_contacts=arm_pick_place.PickPlace.contacts
    def step(env,action,aperture):
        nonlocal current,last_env
        if getattr(env,"clearance_controller",None) is None:return original_step(env,action,aperture)
        if env is not last_env:
            last_env=env;segments.append([])
        current=dict(phase=env.phase,substeps=[])
        try:
            result=original_step(env,action,aperture)
            assert len(current["substeps"])==20
            segments[-1].append(current)
            return result
        finally:current=None
    def contacts(env):
        if current is not None:
            m,d=env.model,env.data
            pairs=[]
            for idx,c in enumerate(d.contact[:d.ncon]):
                ids=[int(c.geom1),int(c.geom2)]
                if env.gids["cube"] not in ids or env.gids["table"] in ids:continue
                other=ids[1-ids.index(env.gids["cube"])]
                f=np.zeros(6);mujoco.mj_contactForce(m,d,idx,f)
                pairs.append(dict(geom=m.geom(other).name,normal_N=float(f[0]),pos_m=c.pos.tolist(),dist_m=float(c.dist)))
            addr=m.jnt_qposadr[env.oj]
            current["substeps"].append(dict(cube=d.qpos[addr:addr+3].tolist(),contacts=pairs))
        return original_contacts(env)
    with (patch.object(arm_pick_place.PickPlace,"step",step),patch.object(arm_pick_place.PickPlace,"contacts",contacts),
          patch.object(push_cohort,"ROOT",root),patch.object(push_cohort,"BASE",root/"online"),patch.object(push_cohort,"SHARDS",1),
          patch.object(push_cohort.study,"CHECKS",(3,))):
        push_cohort.worker(0,0)
    assert len(segments)==2
    for method,segment in zip(("E120","switch"),segments):
        folder,stem,_=archives(root,cal,method)
        trial=read(folder/"trials"/(stem+".json"))
        states=np.load(folder/"states"/(stem+".npz"))["states"]
        assert len(segment)==len(states)==len(trial["trace"])
        assert [z["phase"] for z in segment]==[z["phase"] for z in trial["trace"]]
        for z,t in zip(segment,trial["trace"]):
            np.testing.assert_allclose(z["substeps"][-1]["cube"],t["object"],rtol=0,atol=1e-12)
        if xy==cal and diagnostic_root is None:
            ref,refstem,reflog=archives(SOURCE,cal,method)
            assert trial==read(ref/"trials"/(refstem+".json"))
            np.testing.assert_array_equal(states,np.load(ref/"states"/(refstem+".npz"))["states"])
            assert read(archives(root,cal,method)[2])==read(reflog)
        with gzip.open(root/f"{method}_substeps.json.gz","wt",encoding="utf8") as f:json.dump(segment,f,separators=(",",":"))
    save(root/"verified.json",dict(original=xy==cal and diagnostic_root is None,states_checked=[len(s) for s in segments],substeps=20*sum(map(len,segments))))


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run(*map(int,sys.argv[1:]))
