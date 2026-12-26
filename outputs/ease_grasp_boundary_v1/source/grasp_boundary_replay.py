"""E204. Narrow opposite grasp outcomes along a fixed-arm, fixed-calibration placement line."""
import ast
import inspect
import os
from pathlib import Path
import sys

import numpy as np
from . import prospective_calibration_panel as frozen
from .grasp_divergence_replay import ROOT as MATCH,PANELS,jobpath,stem,read,save,digest

ROOT=Path("outputs/ease_grasp_boundary_v1")
TOLERANCE=.010


def prepare():
    if (ROOT/"lock.json").exists():
        assert all(digest(p)==v for p,v in read(ROOT/"lock.json").items())
        return
    save(ROOT/"protocol.json",dict(study="E204",selection="All 29 matched pairs. Prefer the native failure seed if moving to the successful XY rescues grasp. Else use the control seed if moving it to failure XY loses the grasp. Otherwise record no fixed-seed bracket.",
        intervention="For a bracket retain one observed failure and one observed grasp at each iteration. Simulate their XY midpoint, linearly interpolating the original transport target as well. Use the same home, body, calibrated seed, E120 and recovery. Replace the endpoint with the same observed grasp label. Stop at Euclidean separation <=10 mm or six bisections. This finds one local pair with opposite outcomes and assumes no global monotonicity.",
        diagnostic="Recompute the E202 phase-aligned divergence and pre-close geometry at the final bracket. Verify equal measured calibration and initial estimator for both endpoints. Outcome-guided diagnostics do not estimate population success. Save every midpoint and final success/failure video."))
    paths=[ROOT/"protocol.json",MATCH/"pairs.json",MATCH/"lock.json",Path(os.path.relpath(__file__)),Path(os.path.relpath(frozen.__file__))]
    save(ROOT/"lock.json",{p.as_posix():digest(p) for p in paths})


def endpoint(case,seed,panel,weight):
    d=jobpath(panel,case,seed);result=read(d/"result.json")
    return dict(weight=weight,case=case,folder=d.as_posix(),stem=stem(case),grasped=result["grasped"],success=result["success"])


def panel_work(tasks,simulate,panel,offset,shards):
    pairs=[r for r in read(MATCH/"pairs.json") if r["panel"]==panel]
    for pair in pairs[offset::shards]:
        i=pair["failure"];j=pair["control"];folder=ROOT/panel/f"pair_{i}"
        if (folder/"result.json").exists():continue
        xy0=np.array(tasks[i]["xy"]);xy1=np.array(tasks[j]["xy"]);d=np.linalg.norm(xy1-xy0)
        dest0=np.array(tasks[i]["target"]);dest1=np.array(tasks[j]["target"])
        if endpoint(j,i,panel,1.)["grasped"]:seed=i
        elif not endpoint(i,j,panel,0.)["grasped"]:seed=j
        else:
            save(folder/"result.json",dict(pair,bracket=False,reason="Neither seed has opposite endpoint grasps"));continue
        lo=endpoint(i,seed,panel,0.);hi=endpoint(j,seed,panel,1.)
        ref=read(Path(lo["folder"])/"trials"/(lo["stem"]+".json"))
        other=read(Path(hi["folder"])/"trials"/(hi["stem"]+".json"))
        cal_equal=ref["calibration"]==other["calibration"] and ref["initial_estimator"]==other["initial_estimator"]
        assert not lo["grasped"] and hi["grasped"]
        mids=[]
        for k in range(6):
            if (hi["weight"]-lo["weight"])*d<=TOLERANCE:break
            w=(lo["weight"]+hi["weight"])/2
            task=dict(tasks[i],xy=(xy0+w*(xy1-xy0)).tolist(),target=(dest0+w*(dest1-dest0)).tolist(),calibration_seed=tasks[seed]["calibration_seed"])
            mid=folder/f"mid_{k}"
            if (mid/"outcome.json").exists():
                cell=read(mid/"outcome.json");assert cell["weight"]==w
            else:
                t=simulate(task,"e120_ensemble",mid,10**9)
                cell=dict(weight=w,case=i,folder=mid.as_posix(),stem=stem(i),grasped=t["grasped"],success=t["success"],
                    calibration_equal=t["calibration"]==ref["calibration"] and t["initial_estimator"]==ref["initial_estimator"])
                save(mid/"outcome.json",cell)
            cal_equal &= cell["calibration_equal"]
            mids.append(cell)
            if cell["grasped"]:hi=cell
            else:lo=cell
        distance=(hi["weight"]-lo["weight"])*d*1000
        assert distance<=10+1e-9 and not lo["grasped"] and hi["grasped"]
        save(folder/"result.json",dict(pair,bracket=True,seed_case=seed,seed=tasks[seed]["calibration_seed"],
              same_measured_calibration=cal_equal,final_mm=distance,original_mm=d*1000,midpoints=mids,failed_endpoint=lo,grasp_endpoint=hi))
        print(panel,i,distance,flush=True)


def run(offset,shards):
    prepare()
    fn=ast.parse(inspect.getsource(frozen.run)).body[0]
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body=fn.body[:stop]+ast.parse("panel_work(tasks,simulate,panel,offset,shards)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E204 frozen E120 simulator>","exec")
    for panel,p in PANELS.items():
        frozen.ROOT=p
        scope=dict(vars(frozen),ROOT=p,panel_work=panel_work,panel=panel)
        exec(code,scope);scope["run"](offset,shards)


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else run(int(sys.argv[2]),int(sys.argv[3]))

