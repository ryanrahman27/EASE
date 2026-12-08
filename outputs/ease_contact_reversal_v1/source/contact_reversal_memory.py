"""Post hoc calibration attribution at a fixed placement with frozen weights."""
from copy import deepcopy
import shutil
import sys
from unittest.mock import patch

import numpy as np

from . import contact_reversal as replay
from . import training_estimator_core as core
from .contact_reversal import ROOT, archives, scene_dir, read, save


def run(physical,donor):
    xy=142
    original=scene_dir(xy,physical); memroot=ROOT/f"xy_142_state_{physical}_memory_{donor}"
    memroot.mkdir(exist_ok=False)
    for d in ("states","trials","actions","planning","clearance"):
        (memroot/"online"/d).mkdir(parents=True)
    for f in ("protocol.json","locked.json","cases.json","round_0.json","online/records.json"):
        shutil.copy2(original/f,memroot/f)
    calibrate=core.calibrate
    assert core is replay.push_cohort.study.control.old.broad.previous.core
    donor_tr,donor_stem,_=archives(scene_dir(xy,donor),donor,"E120")
    reference=read(donor_tr/"trials"/f"{donor_stem}.json")
    def swap_memory(env,home,c,seed):
        assert seed==38000+physical
        records=calibrate(env,home,c,seed)
        scratch=replay.arm_pick_place.PickPlace(env.arm,env.xy,env.target)
        alt=core.LocalPose(env.n,c.model)
        donor_records=calibrate(scratch,home,alt,38000+donor)
        assert donor_records==reference["calibration"]
        assert set(vars(alt))==set(vars(c))=={"n","model","gram","cross","bias","history","local"}
        for name in ("gram","cross","bias","history","local"):
            setattr(c,name,deepcopy(getattr(alt,name)))
        return records
    with patch.object(core,"calibrate",swap_memory):
        replay.run(xy,physical,memroot)
    for method in ("E120","switch"):
        folder,stem,log=archives(memroot,physical,method)
        trial=read(folder/"trials"/f"{stem}.json")
        ref,st,rl=archives(original,physical,method)
        assert trial["calibration"]==read(ref/"trials"/f"{st}.json")["calibration"]
        assert trial["initial_estimator"]==reference["initial_estimator"]
        a,b=read(log)[0],read(rl)[0]
        for k in ("full_qpos_before","full_qvel_before"):np.testing.assert_array_equal(a[k],b[k])
    outcome=read(memroot/f"case_{physical}/after_3/result.json")
    save(memroot/"memory_audit.json",dict(physical=physical,memory=donor,physical_state_verified=True,
        donor_estimator_verified=True,donor_history_count=len(reference["calibration"]),baseline=outcome["baseline"],switched=outcome["switched"]))
    print(outcome["baseline"],outcome["switched"])


if __name__=="__main__":run(*map(int,sys.argv[1:]))
