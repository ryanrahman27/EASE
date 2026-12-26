"""E202 matched E120 grasp diagnostics and placement-by-calibration replays."""
import ast
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import prospective_calibration_panel as frozen

ROOT=Path("outputs/ease_grasp_divergence_v1")
PANELS={"E198":frozen.ROOT,"E199":Path("outputs/ease_calibration_variants_v1")}
STAGES=Path("outputs/ease_calibration_start_v1/failure_stages.json")
read,save,digest=frozen.read,frozen.save,frozen.digest


def stem(case):
    return f"{case}_e120_ensemble_frozen_bias"


def prepare():
    if (ROOT/"lock.json").exists():
        for p,h in read(ROOT/"lock.json").items():assert digest(p)==h
        return
    study=read(STAGES)
    pairs=[];jobs=set();sources={}
    for panel,base in PANELS.items():
        tasks=read(base/"cases.json")
        trials={}
        for t in tasks:
            i=t["case"];p=base/"online/trials"/(stem(i)+".json")
            trials[i]=read(p);sources[p.as_posix()]=digest(p)
        for fail in [r for r in study["all_four_failed"] if r["panel"]==panel and r["furthest_stage"]=="no grasp"]:
            i=fail["case"]; task=tasks[i]
            assert not trials[i]["grasped"]
            controls=[t["case"] for t in tasks if t["arm"]==task["arm"] and trials[t["case"]]["grasped"]]
            controls.sort(key=lambda j:(np.linalg.norm(np.subtract(task["xy"],tasks[j]["xy"])),j))
            j=controls[0]
            pairs.append(dict(panel=panel,arm=task["arm"]["seed"],failure=i,control=j,controls=controls,
                distance_mm=float(np.linalg.norm(np.subtract(task["xy"],tasks[j]["xy"]))*1000),
                control_completed=trials[j]["success"]))
            jobs.update((panel,xy,seed) for xy in (i,j) for seed in (i,j))
    assert len(pairs)==29
    save(ROOT/"pairs.json",pairs)
    save(ROOT/"jobs.json",[dict(panel=p,placement=i,seed_case=j) for p,i,j in sorted(jobs)])
    spec=dict(study="E202",design="All E201 no-grasp failures, paired with nearest XY placement on identical arm and panel where native E120 achieved simulator grasp. Ties lower case ID; reuse allowed. Control eligibility includes grasp without full placement.",
        intervention="Frozen E120 throughout. Repeat both original cells and cross the two calibration seeds at fixed physical task placement, home, arm, target and interaction budget. Retain crossed failures. Record passive per-step readiness and actual aperture, and contact on 2 ms physics steps. Repeated native states and traces must match the original.",
        definition="Grasp = simultaneous two pad/cube contacts at one physics substep. Positive association is not necessarily a cause. Different placements have different starting distances; match by phase and elapsed command, normalize XY progress to initial gap.",
        divergence="First three common commands in a phase with failure at least 8 mm worse in XY and at least 0.20 worse in normalized remaining XY (approach), or 8 mm worse XY/12 mm worse height at descent/probe/close, or 0.08 worse axis error. Also test phase-end exceedances when durations differ, cube displacement excess 8 mm, and first phase-aligned pad-contact separation. Report earliest detected event and raw values. Sensitivity at half and double margins, plus other successful controls. Thresholds descriptive. Record starting post-calibration separation separately.",
        primary="Pair-wise evidence and first divergence, actual finger contacts, closing aperture and geometry around close entry. Counterfactual grasp and full-task outcomes in each of the four cells; quantify within-placement seed rescues, counterpart regressions and consistency. The placement intervention includes the specified transport target but grasp precedes transport.")
    save(ROOT/"protocol.json",spec)
    paths=[ROOT/f for f in ("pairs.json","jobs.json","protocol.json")]+[STAGES,Path(os.path.relpath(__file__)),Path(os.path.relpath(frozen.__file__))]
    for b in PANELS.values():paths.extend((b/"lock.json",b/"cases.json"))
    save(ROOT/"lock.json",sources|{p.as_posix():digest(p) for p in paths})
    print(len(pairs),"pairs;",len(jobs),"distinct replays")


def jobpath(p,i,j):
    return ROOT/p/f"xy_{i}_seed_{j}"


def run(offset,shards):
    prepare()
    from . import descent_history_switch as study
    factory=study.controller_factory
    taps={}
    def observed_factory():
        build=factory()
        def observed(root,targets,logs):
            arm,go,roll=build(root,targets,logs)
            taps.clear();taps.update(logs=logs,events=[])
            class Recorded(arm):
                def contacts(self):
                    pads,bad=super().contacts()
                    if getattr(self,"audit_on",False) and (pads or bad):
                        tick=round((self.data.time-self.audit_origin)/self.model.opt.timestep)
                        if tick>0:
                            event=dict(tick=tick,phase=self.phase,pads=sorted(pads),bad=sorted(set(tuple(sorted(x)) for x in bad)))
                            if not taps["events"] or event!=taps["events"][-1]:taps["events"].append(event)
                    return pads,bad
            def start(env,home,c,**kwargs):
                env.audit_origin=env.data.time;env.audit_on=True
                return roll(env,home,c,**kwargs)
            return Recorded,go,start
        return observed
    fn=ast.parse(inspect.getsource(frozen.run)).body[0]
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    fn.body=fn.body[:stop]+ast.parse("""
for job in jobs[offset::shards]:
    i=job["placement"];j=job["seed_case"]
    task=dict(tasks[i],calibration_seed=tasks[j]["calibration_seed"])
    folder=jobpath(panel,i,j)
    if (folder/"result.json").exists():continue
    assert tasks[i]["arm"]==tasks[j]["arm"] and tasks[i]["home"]==tasks[j]["home"]
    trial=simulate(task,"e120_ensemble",folder,10**9)
    name=stem(i)
    native=read(ROOT/"online/trials"/(name+".json"))
    donor=read(ROOT/"online/trials"/(stem(j)+".json"))
    assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
    if i==j:
        assert trial["trace"]==native["trace"] and trial["calibration"]==native["calibration"]
        assert all(trial[k]==native[k] for k in ("success","grasped","lifted","collision"))
        with np.load(folder/"states"/(name+".npz")) as a,np.load(ROOT/"online/states"/(name+".npz")) as b:
            np.testing.assert_array_equal(a["states"],b["states"])
    assert len(taps["logs"])==len(trial["trace"])
    events=taps["events"]
    assert any(len(e["pads"])==2 for e in events)==trial["grasped"]
    keep=("phase","aperture","requested_aperture","close_ready","aborted","aligning","route_active","trigger_reason","goal","pick_goal","q_before","optimization_target","final_action","nominal_action")
    save(folder/"controller.json",[{k:v[k] for k in keep} for v in taps["logs"]])
    save(folder/"contacts.json",events)
    save(folder/"result.json",dict(job,**{k:trial[k] for k in ("grasped","success","lifted","collision")},same_donor_calibration=trial["calibration"]==donor["calibration"],exact_native_verified=i==j))
    print(panel,i,j,flush=True)
""").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<frozen E120 grasp replay>","exec")
    jobs=read(ROOT/"jobs.json")
    with patch.object(study,"controller_factory",observed_factory):
        for panel,base in PANELS.items():
            frozen.ROOT=base
            scope=dict(vars(frozen),ROOT=base,jobs=[v for v in jobs if v["panel"]==panel],taps=taps,jobpath=jobpath,stem=stem,panel=panel)
            exec(code,scope);scope["run"](offset,shards)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run(int(sys.argv[2]),int(sys.argv[3]))

