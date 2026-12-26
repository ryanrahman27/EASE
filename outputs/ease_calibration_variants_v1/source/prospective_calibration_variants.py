"""E199 prospective repetition on eight new variants in the four fitting families."""
import copy
import os
import sys
from pathlib import Path

import numpy as np

from . import prospective_calibration_panel as panel

ROOT = Path("outputs/ease_calibration_variants_v1")
FIRST = panel.ROOT


def prepare():
    if (ROOT/"lock.json").exists():
        panel.ROOT=ROOT
        panel.verify()
        return
    if ROOT.exists():
        raise FileExistsError(ROOT)
    parents=panel.read(panel.FIT/"bodies.json")
    folds=panel.read(FIRST/"folds.json")
    spec=panel.read(FIRST/"protocol.json")
    families=sorted({p["arm"]["family"] for p in parents})
    assert len(families)==4
    xy_blocks=[]
    for block in (0,1):
        rng=np.random.default_rng([199,block])
        uv=np.column_stack([(rng.permutation(4)+rng.random(4))/4 for _ in range(2)])
        xy_blocks.append(np.array([.245,-.16])+uv*np.array([.210,.32]))
    tasks=[];rules={};bodies=[]
    for f,family in enumerate(families):
        pool=sorted((p for p in parents if p["arm"]["family"]==family and str(p["arm"]["seed"]) in folds),
                    key=lambda p:p["arm"]["seed"])
        for j,parent in enumerate(pool[:2]):
            pid=parent["arm"]["seed"];seed=1990100+2*f+j
            rng=np.random.default_rng(seed)
            a=copy.deepcopy(parent["arm"])
            for key in ("lengths","masses"):
                a[key]=(np.array(a[key])*rng.uniform(.90,1.10,6)).tolist()
            for key in ("strength","damping"):
                a[key]*=rng.uniform(.90,1.10)
            a.update(seed=seed,split="fit_e199")
            rules[seed]=folds[str(pid)]
            assert rules[seed]["held_arm"]==pid and pid not in rules[seed]["train_arms"]
            bodies.append(dict(body=seed,parent=pid,family=family,arm=a,home=parent["home"]))
            for block,points in enumerate(xy_blocks):
                for x,y in points:
                    i=len(tasks)
                    tasks.append(dict(case=i,arm=a,home=parent["home"],xy=[x,y],target=[x,y+(.06 if y<.08 else -.06)],
                                      validation=False,block=block,calibration_seed=199000+i,parent=pid))
    assert len(tasks)==64 and len(rules)==8 and len({tuple(t["xy"]) for t in tasks})==8
    spec.update(study="E199",design="Eight previously unevaluated six-joint variants from four fitting axis families. Each inherits the unchanged calibration-only fold excluding its design parent. No new coefficients, score averaging or rule selection.",
                panels="Two preselected parents per family, ascending eligible parent seed. Perturb lengths, masses, strength and damping independently by +/-10%. Preserve the parent's start posture. Identical eight preselected XY placements across arms in two four-point blocks. Record all starts.",
                primary="Paired full-task completion over all 64 new body/placement pairs; report each arm and block. Same E198 eligibility and fallback.",
                evidence="Independent arm variants within known families. Cross-check the direction of the E198 effect. Parent-fold assignment is a predeclared evaluation convention for new bodies with known design parents.")
    panel.save(ROOT/"cases.json",tasks);panel.save(ROOT/"folds.json",rules)
    panel.save(ROOT/"bodies.json",bodies);panel.save(ROOT/"protocol.json",spec)
    files=[ROOT/f for f in ("cases.json","folds.json","bodies.json","protocol.json")]
    files.extend([Path(__file__),Path(panel.__file__)])
    inherited=panel.read(FIRST/"lock.json")
    panel.save(ROOT/"lock.json",{**inherited,**{Path(os.path.relpath(p)).as_posix():panel.digest(p) for p in files}})
    panel.ROOT=ROOT;panel.verify()
    print("Locked eight fitting-family arm variants and 64 placements")


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        panel.ROOT=ROOT
        panel.run(int(sys.argv[2]),int(sys.argv[3]))

