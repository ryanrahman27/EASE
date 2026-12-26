"""E217. Contact guards for E216's sustained-height and descent-clearance branches."""
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import descent_height_clearance as e216

ROOT = Path("outputs/ease_contact_phase_guards_v1")
read, save = e216.read, e216.save
prior = e216.prev.control.prior
inherited = e216.controller
PARENTS = {"pads":"sustained", "release":"clearance"}
COHORT = {"pads":[("fresh",2),("fresh",5),*e216.CONTROLS],
          "release":[("fresh",7),*e216.CONTROLS]}


def folder(mode,g,i):
    return ROOT/mode/g/f"case_{i:02d}"


def preview(env, cmd, aperture, scratch):
    """Return minimum and terminal pad clearance across the real servo interval."""
    m=env.model
    mujoco.mj_copyData(scratch,m,env.data)
    scratch.ctrl[:env.n]=np.clip(env.data.qpos[:env.n]+np.clip(cmd,-.04,.04),-2.5,2.5)
    scratch.ctrl[env.n:]=aperture
    pads=env.geom_ids[-2:]
    top=scratch.geom_xpos[env.table_id,2]+m.geom_size[env.table_id,2]
    def minimum():
        vertical=scratch.geom_xmat[pads].reshape(2,3,3)[:,2,:]
        return float(np.min(scratch.geom_xpos[pads,2]-np.sum(np.abs(vertical)*m.geom_size[pads],axis=1)-top))
    smallest=float("inf")
    for _ in range(20):
        mujoco.mj_step(m,scratch)
        smallest=min(smallest,minimum())
    mujoco.mj_forward(m,scratch)
    end=minimum()
    return min(smallest,end),end


def controller(original,mode):
    if mode=="combined":
        height=inherited(original,"sustained",event_file="height_events.json")
        base=inherited(original,"clearance",base_factory=height,event_file="descent_clearance_events.json")
    else:
        base=inherited(original,PARENTS[mode])
    def factory():
        make=base()
        def wrap(dest,targets,logs):
            arm,go,roll=make(dest,targets,logs)
            events=[]
            class Arm(arm):
                def step(self,action,aperture):
                    if getattr(self,"clearance_controller",None) is None:
                        return super().step(action,aperture)
                    native=prior.project
                    if mode in ("release","combined") and self.phase=="release":
                        dself,gself,raw=e216.prev.self_constraints(self)
                        if min(raw)<.04:
                            def joined(u,b,q,d,g,h):
                                v,solve,rhs=native(u,b,q,np.r_[d,dself],np.vstack((g,gself)),h)
                                events.append(dict(index=len(logs),phase=self.phase,min_gap_mm=float(1000*min(raw)),fallback=solve["fallback"]))
                                return v,solve,rhs[:len(d)]
                            with patch.object(prior,"project",joined),patch.object(prior,"ACTIVATION",np.inf):
                                return super().step(action,aperture)
                    if mode in ("pads","combined") and self.phase in ("close","lift"):
                        def guarded(u,b,q,d,g,h):
                            v,solve,rhs=native(u,b,q,d,g,h)
                            if min(d[-2:])>.025:
                                return v,solve,rhs
                            actual=0. if self.aborted or (self.phase=="close" and not self.close_ready) else aperture
                            scratch=mujoco.MjData(self.model)
                            nominal=preview(self,v,actual,scratch)
                            if nominal[0]>=.001 and nominal[1]>=.0015:
                                return v,solve,rhs
                            best=(v,solve,rhs)
                            score=nominal
                            selected=0.
                            for margin in (.006,.009,.013,.020,.030):
                                effective=d.copy()
                                effective[-2:] -= margin-prior.MARGIN
                                candidate=native(u,b,q,effective,g,h)
                                if candidate[1]["fallback"]: continue
                                trial=preview(self,candidate[0],actual,scratch)
                                if trial>score:
                                    best,score,selected=candidate,trial,margin
                                if trial[0]>=.001 and trial[1]>=.0015: break
                            events.append(dict(index=len(logs),phase=self.phase,aperture=float(actual),
                                               predicted_native_mm=[1000*x for x in nominal],
                                               predicted_selected_mm=[1000*x for x in score],margin_mm=1000*selected))
                            return best
                        with patch.object(prior,"project",guarded):
                            return super().step(action,aperture)
                    return super().step(action,aperture)
            def record(env,home,c,**kwargs):
                result=roll(env,home,c,**kwargs)
                assert all(l["aperture"]==v["aperture"] for v in events if "aperture" in v for l in [logs[v["index"]]])
                save(dest/"guard_events.json",events)
                return result
            return Arm,go,record
        return wrap
    return factory


def work(simulate,mode,offset,shards):
    for g,i in COHORT[mode][offset::shards]:
        dest=folder(mode,g,i)
        if (dest/"result.json").is_file(): continue
        task=read(e216.audit.FRESH/"fresh_cases.json" if g=="fresh" else e216.audit.OLD/"cases.json")[i]
        trial=simulate(task,"e120_ensemble",dest,10**9)
        row=dict(mode=mode,group=g,case=i,events=len(read(dest/"guard_events.json")),
                 **{k:trial[k] for k in ("success","grasped","lifted","collision")})
        save(dest/"result.json",row)
        print(row,flush=True)


if __name__=="__main__":
    with patch.object(e216,"controller",controller),patch.object(e216,"work",work):
        e216.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
