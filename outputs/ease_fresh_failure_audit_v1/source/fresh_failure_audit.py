"""E214: reproduce the E213 failures and successful E212 controls with passive contact logging."""
import ast
import csv
import inspect
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np
from . import descent_drift_gate as earlier

base,rule=earlier.base,earlier.rule
ROOT=Path("outputs/ease_fresh_failure_audit_v1")
FRESH=earlier.ROOT
OLD=earlier.panel.ROOT
read,save=base.read,base.save


def archive(group,mode,i):
    return (FRESH/"fresh" if group=="fresh" else OLD)/mode/f"case_{i:02d}"


def folder(group,mode,i):
    return ROOT/group/mode/f"case_{i:02d}"


def prepare():
    earlier.confirm()
    fresh=read(FRESH/"fresh_cases.json")
    old=read(OLD/"cases.json")
    known={group:{} for group in ("fresh","old")}
    with (FRESH/"decisions.csv").open() as f:
        for r in csv.DictReader(f):
            known["old" if r["group"]=="E212" else "fresh"][int(r["case"])]=r["scale"]=="True"
    pairs=[]
    jobs=set()
    for t in fresh:
        i=t["case"]
        for mode in ("native","excitation","gate"):
            def branch(group,n):
                return ("excitation" if known[group][n] else "native") if mode=="gate" else mode
            source=branch("fresh",i)
            controls=[]
            for o in old:
                n=o["case"]
                if o["arm"]==t["arm"] and o["home"]==t["home"]:
                    m=branch("old",n)
                    outcome=read(archive("old",m,n)/"outcome.json")
                    if outcome["success"] and outcome["grasped"]:
                        controls.append(dict(case=n,branch=m,distance_mm=float(1000*np.linalg.norm(np.subtract(t["xy"],o["xy"])))))
                        jobs.add(("old",m,n))
            controls.sort(key=lambda c:(c["distance_mm"],c["case"]))
            assert controls
            jobs.add(("fresh",source,i))
            pairs.append(dict(case=i,mode=mode,branch=source,control=controls[0],controls=controls))
    save(ROOT/"pairs.json",pairs)
    save(ROOT/"jobs.json",sorted(jobs))
    save(ROOT/"protocol.json",dict(study="E214",selection="All 12 E213 fresh placements under each policy, matched to the nearest initial XY among E212 full successes on the identical arm and home under that policy; ties by ID. All alternative eligible controls used for sensitivity. Different placements and calibration seeds; descriptive comparisons.",
        scoring="Use original E202 directional three-command motion thresholds and unequal phase endpoints. Also compare pad identity and forbidden contact on common 2 ms phase-relative substeps. Log close readiness, requested and executed aperture, geometry and outcome. Trace every placement scoring criterion on the lifted cube.",
        gate="E213 verified complete live gate trajectories identical to selected native or excitation branch; recheck state and trace for each fresh gate case. No controller intervention."))
    print(len(jobs),"unique exact replays",flush=True)


def instrument(original,mode):
    inner=original if mode=="native" else rule.factory(original,"excitation")
    def factory():
        make=inner()
        def wrap(dest,targets,logs):
            arm,go,roll=make(dest,targets,logs)
            masks,table,bads,coords=[],[],[],[]
            class Audit(arm):
                def contacts(self):
                    pads,bad=super().contacts()
                    if getattr(self,"audit_active",False):
                        tick=round((self.data.time-self.audit_origin)/self.model.opt.timestep)
                        if tick==len(masks)+1:
                            masks.append(int("gripper_left_pad" in pads)+2*int("gripper_right_pad" in pads))
                            tab={self.gids["table"],self.gids["cube"]}
                            table.append(any({int(c.geom1),int(c.geom2)}==tab for c in self.data.contact[:self.data.ncon]))
                            coords.append(self.data.xpos[self.obj].copy())
                            if bad:
                                bads.append(dict(tick=tick,pairs=sorted(set(tuple(sorted(p)) for p in bad))))
                    return pads,bad
            def start(env,home,c,**kwargs):
                env.audit_active=True
                env.audit_origin=env.data.time
                result=roll(env,home,c,**kwargs)
                env.audit_active=False
                assert len(masks)==20*len(logs),(len(masks),len(logs))
                np.savez_compressed(dest/"contacts.npz",pad_mask=np.uint8(masks),table=np.bool_(table),object_xyz=np.array(coords))
                save(dest/"forbidden.json",bads)
                names={str(i):dict(geom=mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,i),
                                  body=env.model.body(int(env.model.geom_bodyid[i])).name) for i in range(env.model.ngeom)}
                save(dest/"geometry.json",names)
                keep=("phase","aperture","requested_aperture","close_ready","close_good","end_pads","aborted","aligning","route_active","pick_goal","goal","trigger_reason")
                save(dest/"controller.json",[{k:l[k] for k in keep} for l in logs])
                return result
            return Audit,go,start
        return wrap
    return factory


def work(simulate,mode,offset,shards):
    tasks=dict(old=read(OLD/"cases.json"),fresh=read(FRESH/"fresh_cases.json"))
    for group,m,i in read(ROOT/"jobs.json")[offset::shards]:
        if m!=mode:continue
        dest=folder(group,m,i)
        if (dest/"verified.json").is_file():continue
        t=simulate(tasks[group][i],"e120_ensemble",dest,10**9)
        ref=archive(group,m,i)
        name=rule.prev.stem(i)
        prev=read(ref/"trials"/(name+".json"))
        for k in ("calibration","initial_estimator","final_estimator","trace","success","grasped","lifted","collision"):
            assert t[k]==prev[k],(group,m,i,k)
        with np.load(ref/"states"/(name+".npz")) as a,np.load(dest/"states"/(name+".npz")) as b:
            np.testing.assert_array_equal(a["states"],b["states"])
        with np.load(dest/"contacts.npz") as f:
            mask=f["pad_mask"].reshape(-1,20)
            union=np.bitwise_or.reduce(mask,axis=1)
            assert [int(v).bit_count() for v in union]==[r["pads"] for r in t["trace"]]
            assert bool((mask==3).any())==t["grasped"]
        bad=read(dest/"forbidden.json")
        assert bool(bad)==t["collision"]
        save(dest/"verified.json",dict(steps=len(mask),substeps=20*len(mask),exact_state_and_trace=True))
        print(group,m,i,flush=True)


def run(offset,shards):
    fn=ast.parse(inspect.getsource(base.run)).body[0]
    stop=next(i for i,node in enumerate(fn.body) if isinstance(node,ast.For))
    fn.body=fn.body[:stop]+ast.parse("work(simulate,mode,offset,shards)").body
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<E198 simulator>","exec")
    study=rule.prev.study
    for mode in ("native","excitation"):
        with patch.object(study,"controller_factory",instrument(study.controller_factory,mode)):
            scope=dict(vars(base),work=work,mode=mode)
            exec(code,scope)
            scope["run"](offset,shards)


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else run(int(sys.argv[1]),int(sys.argv[2]))
