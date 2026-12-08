"""E189: exchange calibration components on fixed placement 142."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from . import contact_reversal as replay
from . import training_estimator_core as core
from .contact_reversal import archives, scene_dir, read, save, digest

ROOT=Path("outputs/ease_calibration_components_v1")
SEEDS=(47,142)
METHODS=("E120","switch")
CONDITIONS=list(product(SEEDS,repeat=4))  # physical state, history, motion, bias


def folder_for(physical,history,motion,bias):
    return ROOT/f"state{physical}_history{history}_motion{motion}_bias{bias}"


def full_control(physical,memory):
    return scene_dir(142,physical) if physical==memory else replay.ROOT/f"xy_142_state_{physical}_memory_{memory}"


def prepare():
    ROOT.mkdir(exist_ok=False);(ROOT/"source").mkdir();(ROOT/"videos").mkdir()
    frozen=read(replay.ROOT/"design.json")["frozen"]
    for f,h in frozen.items():assert digest(Path(f))==h
    save(ROOT/"design.json",dict(placement=142,body=1850103,seeds=SEEDS,
         components=dict(history="Ordered finite buffer of 32 measured (joint increment, tool-pose increment) pairs.",
                         motion="Gram and cross sufficient-statistic matrices used by the frozen learned and analytical motion estimators.",
                         bias="Six-dimensional joint-command bias; retained during post-calibration updates."),
         design="Cross all three sources at each calibration-end physical state. Primary contrasts replace exactly one component of the recipient's native memory. Reciprocal comparisons from the full-donor control check interactions. Full-task success of both alternatives defines a winner reversal; both succeed and both fail are ties. No fitting.",
         branches="E120 throughout or E120 followed by analytical after three completed descent commands. Identical protected controller and interaction limits.",frozen=frozen))
    for condition in CONDITIONS:
        physical=condition[0];out=folder_for(*condition);ref=scene_dir(142,physical)
        for sub in ("states","trials","actions","planning","clearance"):(out/"online"/sub).mkdir(parents=True)
        for f in ("protocol.json","locked.json","cases.json","round_0.json","online/records.json"):shutil.copy2(ref/f,out/f)
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)


def snapshot(c):
    return dict(history=[[dq.tolist(),dx.tolist()] for dq,dx in c.history],gram=c.gram.tolist(),cross=c.cross.tolist(),bias=c.bias.tolist())


def run(physical,history,motion,bias):
    out=folder_for(physical,history,motion,bias)
    assert core is replay.push_cohort.study.control.old.broad.previous.core
    calibrate=core.calibrate; rebuild=core.LocalPose.rebuild
    other=189-physical
    refs={}
    for seed in SEEDS:
        f,stem,_=archives(scene_dir(142,seed),seed,"E120")
        refs[seed]=read(f/"trials"/f"{stem}.json")
    audits=[]; active={}
    def transplant(env,home,c,seed):
        nonlocal active
        assert seed==38000+physical
        active={}
        records=calibrate(env,home,c,seed)
        scratch=replay.arm_pick_place.PickPlace(env.arm,env.xy,env.target)
        donor=core.LocalPose(env.n,c.model)
        assert calibrate(scratch,home,donor,38000+other)==refs[other]["calibration"]
        assert records==refs[physical]["calibration"] and not c.local and not donor.local
        sources={physical:c,other:donor}
        full={s:snapshot(v) for s,v in sources.items()}
        for s in SEEDS:
            for name in ("gram","cross","bias"):assert full[s][name]==refs[s]["initial_estimator"][name]
        assert all(full[physical][k]!=full[other][k] for k in ("history","gram","cross","bias"))
        assignment=dict(history=history,gram=motion,cross=motion,bias=bias)
        for name,source in assignment.items():
            if source!=physical:setattr(c,name,deepcopy(getattr(donor,name)))
        expected={name:full[s][name] for name,s in assignment.items()}
        assert snapshot(c)==expected and c.history.maxlen==32
        item=dict(initial=expected,component_sources=assignment,rebuild=None)
        audits.append(item)
        # Retain references to track original buffer entries by identity, without
        # modifying their values or extending the controller's own history.
        active=dict(c=c,env=env,original=list(c.history),start=env.steps,item=item)
        return records
    def observe_rebuild(c):
        if c is active.get("c") and active["item"]["rebuild"] is None:
            original_ids={id(entry) for entry in active["original"]}
            active["item"]["rebuild"]=dict(post_calibration_steps=active["env"].steps-active["start"],
                original_entries=sum(id(entry) in original_ids for entry in c.history),entries=len(c.history))
        return rebuild(c)
    with patch.object(core,"calibrate",transplant),patch.object(core.LocalPose,"rebuild",observe_rebuild):
        replay.run(142,physical,out)
    assert len(audits)==2 and audits[0]["initial"]==audits[1]["initial"]
    audits[1].pop("initial")
    for j,method in enumerate(METHODS):
        f,stem,logs=archives(out,physical,method)
        trial=read(f/"trials"/f"{stem}.json")
        original,refstem,ref_logs=archives(scene_dir(142,physical),physical,method)
        row=read(logs)[0]; refrow=read(ref_logs)[0]
        for k in ("full_qpos_before","full_qvel_before"):np.testing.assert_array_equal(row[k],refrow[k])
        assert trial["calibration"]==refs[physical]["calibration"]
        for k in ("gram","cross","bias"):assert trial["initial_estimator"][k]==audits[0]["initial"][k]
        assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
        assert audits[j]["rebuild"] is not None
        if history==motion==bias:
            old=full_control(physical,history);f0,s0,l0=archives(old,physical,method)
            assert trial==read(f0/"trials"/f"{s0}.json") and read(logs)==read(l0)
            np.testing.assert_array_equal(np.load(f/"states"/f"{stem}.npz")["states"],np.load(f0/"states"/f"{s0}.npz")["states"])
    save(out/"component_audit.json",dict(physical=physical,history=history,motion=motion,bias=bias,
         branches=audits,exact_E188_control=history==motion==bias))
    result=read(out/f"case_{physical}/after_3/result.json")
    print(out.name,[(result[key]["success"],round(result[key]["peak_mm"],2)) for key in ("baseline","switched")],flush=True)


def launch(condition):
    subprocess.run([sys.executable,"-m",__spec__.name,"run",*map(str,condition)],check=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="run":run(*map(int,sys.argv[2:]))
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,CONDITIONS))
