"""E219. One phase-aware controller, nine regression cases and a locked placement panel."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import calibration_table_guard as prev

e217=prev.e217
e216=e217.e216
audit=e216.audit
read,save=prev.read,prev.save
ROOT=Path("outputs/ease_combined_pick_place_v1")
KNOWN=[("fresh",7),("fresh",2),("fresh",5),*e216.CONTROLS]
MODES=("combined_mirror","pads_mirror","release_mirror")


def parent(group,i):
    return "release_mirror" if (group,i)==("fresh",7) else "pads_mirror"


def folder(mode,group,i):
    return ROOT/mode/group/f"case_{i:02d}"


def prepare():
    if (ROOT/"lock.json").exists():
        verify()
        return
    fresh=read(audit.FRESH/"fresh_cases.json")
    old=read(audit.OLD/"cases.json")
    tasks={g:[dict(t) for t in (fresh if g=="fresh" else old) if (g,t["case"]) in KNOWN] for g in ("old","fresh")}
    template=fresh[7]
    n=16
    rng=np.random.default_rng([219,template["arm"]["seed"]])
    xy=[.245,-.160]+np.column_stack([(rng.permutation(n)+rng.random(n))/n for _ in range(2)])*[.210,.32]
    tasks["new"]=[dict(template,case=i,xy=[x,y],target=[x,y+(.06 if y<.08 else -.06)],calibration_seed=219000+i) for i,(x,y) in enumerate(xy)]
    previous=fresh+old+read(audit.base.ROOT/"cases.json")+read(audit.base.FIT/"cases.json")
    assert not {tuple(t["xy"]) for t in tasks["new"]}&{tuple(t["xy"]) for t in previous}
    assert not {t["calibration_seed"] for t in tasks["new"]}&{t.get("calibration_seed") for t in previous}
    assert all(t["arm"]==template["arm"] and t["home"]==template["home"] for group in tasks.values() for t in group)
    save(ROOT/"cases.json",tasks)
    save(ROOT/"protocol.json",dict(experiment="E219",known=KNOWN,
        controller="E218 mirrored calibration; E215 alignment plus E216 sustained height and E216 proximal link self-clearance during descent; E217 close/lift pad-table preview and release self-clearance; existing E215 retreat guard. Height objective is projected against table and self constraints together. No placement IDs or controller selection by episode.",
        prospective="16 stratified XY placements sampled with E213's same bounds and target rule before any E219 rollout, on the same six-joint fitting arm. Unique calibration seed per placement, paired across combined, E218 pad and E218 release parents. Run all placements without exclusions, including calibration contacts.",
        comparisons="Run combined on all nine known successes before unsealing fresh evaluations. Archive all outcomes even if a regression occurs. The two parent controllers provide paired fresh comparisons. No tuning on fresh results.",modes=MODES))
    files=[ROOT/"cases.json",ROOT/"protocol.json",Path(__file__),Path(prev.__file__),Path(e217.__file__),Path(e216.__file__),Path(e216.prev.__file__),Path(e216.prev.control.__file__)]
    save(ROOT/"lock.json",{str(f):audit.base.digest(f) for f in files})
    verify()


def verify():
    audit.base.verify()
    for p,h in read(ROOT/"lock.json").items(): assert audit.base.digest(p)==h,p


def run(stage,mode,offset,shards):
    verify()
    tasks=read(ROOT/"cases.json")
    if stage=="known":
        assert mode=="combined_mirror"
        jobs=KNOWN
    elif stage=="new":
        assert all((folder("combined_mirror",g,i)/"result.json").exists() for g,i in KNOWN)
        jobs=[("new",t["case"]) for t in tasks["new"]]
    else: raise ValueError(stage)
    assert mode in MODES
    def work(simulate,mode,offset,shards):
        for g,i in jobs[offset::shards]:
            dst=folder(mode,g,i)
            if (dst/"result.json").is_file(): continue
            task=next(t for t in tasks[g] if t["case"]==i)
            t=simulate(task,"e120_ensemble",dst,10**9)
            assert t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
            assert t["steps"]==len(t["trace"])+32
            cal=read(dst/"calibration_guard.json")
            assert [r["executed"] for r in cal]==[r["command"] for r in t["calibration"]]
            if stage=="known":
                baseline=read(prev.folder(parent(g,i),g,i)/"trials"/(audit.rule.prev.stem(i)+".json"))
                assert baseline["success"] and t["calibration"]==baseline["calibration"] and t["initial_estimator"]==baseline["initial_estimator"]
            row=dict(mode=mode,group=g,case=i,**{k:t[k] for k in ("success","grasped","lifted","collision","final_object")})
            save(dst/"result.json",row)
            print(mode,g,i,t["success"],t["grasped"],t["collision"],flush=True)
    with patch.object(e216,"controller",prev.controller),patch.object(e216,"work",work):
        e216.run(mode,offset,shards)


if __name__=="__main__":
    if sys.argv[1]=="prepare": prepare()
    else: run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
