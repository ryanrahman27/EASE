"""E218. Preview physical calibration commands before feeding their real responses to E120."""
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import contact_phase_guards as e217

ROOT = Path("outputs/ease_calibration_table_guard_v1")
read,save=e217.read,e217.save
COHORT=e217.COHORT


def folder(mode,group,i):
    return ROOT/mode/group/f"case_{i:02d}"


def guard(env, action, aperture, intervals=1, end_gap=.0001, home=None):
    m, d, n = env.model, env.data, env.n
    scratch=mujoco.MjData(m)
    links=[int(m.body(f"link{i}").geomadr[0]) for i in range(n)]
    table=m.geom("table").id
    def gaps():
        return np.array([mujoco.mj_geomDistance(m,scratch,k,table,.2,None) for k in links])
    def preview(u):
        mujoco.mj_copyData(scratch,m,d)
        scratch.ctrl[:n]=np.clip(d.qpos[:n]+np.clip(u,-.04,.04),-2.5,2.5)
        scratch.ctrl[n:]=aperture
        low=np.full(n,np.inf)
        touched=False
        for tick in range(20*intervals):
            if tick and tick%20==0:
                mujoco.mj_forward(m,scratch)
                desired=d.qpos[:n]+u
                scratch.ctrl[:n]=np.clip(scratch.qpos[:n]+np.clip(desired-scratch.qpos[:n],-.04,.04),-2.5,2.5)
            mujoco.mj_step(m,scratch)
            low=np.minimum(low,gaps())
            for c in scratch.contact[:scratch.ncon]:
                if ((c.geom1==table and c.geom2 in links) or
                    (c.geom2==table and c.geom1 in links)): touched=True
        mujoco.mj_forward(m,scratch)
        end=gaps()
        low=np.minimum(low,end)
        return touched,float(low.min()),float(end.min()),int(low.argmin())
    native=preview(action)
    info=dict(native_contact=native[0],native_min_mm=1000*native[1],native_end_mm=1000*native[2])
    if not native[0] and native[1]>0.:
        return action,dict(info,changed=False,selected_min_mm=1000*native[1])
    if home is not None:
        # Mirror the four-command probe about the calibration home. A safe
        # mirrored probe retains the original joint-space excitation amplitude.
        target=d.qpos[:n]+action
        mirrored=np.clip(2*home-target,-2.5,2.5)-d.qpos[:n]
        if np.max(np.abs(mirrored))<=.04:
            score=preview(mirrored)
            if not score[0] and score[1]>0. and score[2]>=end_gap:
                return mirrored,dict(info,changed=True,mirrored=True,selected_min_mm=1000*score[1],
                                     selected_end_mm=1000*score[2],selected_contact=False,
                                     delta_mrad=float(1000*np.linalg.norm(mirrored-action)))
    mujoco.mj_copyData(scratch,m,d)
    gradient=np.zeros(n)
    active=native[3]
    for k in range(n):
        for sign in (1,-1):
            scratch.qpos[k]=d.qpos[k]+sign*1e-5
            mujoco.mj_forward(m,scratch)
            gradient[k]+=sign*gaps()[active]/2e-5
        scratch.qpos[k]=d.qpos[k]
    direction=gradient/max(1e-12,np.linalg.norm(gradient))
    def candidate(size):
        q=d.qpos[:n]
        return np.clip(action+size*direction,np.maximum(-.04,-2.5-q),np.minimum(.04,2.5-q))
    def safe(score):
        return not score[0] and score[1]>0 and score[2]>=end_gap
    best,score=action,native
    lo=0.
    for hi in (.0005,.001,.002,.004,.008,.016,.032,.064,.128):
        u=candidate(hi)
        s=preview(u)
        if safe(s):
            for _ in range(10):
                mid=(lo+hi)/2
                if safe(preview(candidate(mid))): hi=mid
                else: lo=mid
            best=candidate(hi)
            score=preview(best)
            break
        if (not s[0],s[1],s[2])>(not score[0],score[1],score[2]):
            best,score=u,s
        lo=hi
    return best,dict(info,changed=bool(np.any(best!=action)),selected_min_mm=1000*score[1],
                     selected_end_mm=1000*score[2],selected_contact=score[0],
                     delta_mrad=float(1000*np.linalg.norm(best-action)))


def controller(original,mode):
    branch,_,variant=mode.partition("_")
    archived=e217.controller(original,branch)
    def factory():
        build=archived()
        def wrap(dest,targets,logs):
            arm,go,roll=build(dest,targets,logs)
            calibration=[]
            class Arm(arm):
                def step(self,action,aperture):
                    if getattr(self,"clearance_controller",None) is not None:
                        return super().step(action,aperture)
                    if not calibration:
                        self.calibration_home=self.data.qpos[:self.n].copy()
                    whole_probe=variant in ("block","mirror")
                    if whole_probe and len(calibration)%4:
                        command=action+self.calibration_offset
                        event=dict(changed=bool(np.any(command!=action)),held_offset=True)
                    else:
                        command,event=guard(self,action,aperture,4 if whole_probe else 1,
                                            .00001 if variant=="minimal" else .0001,
                                            self.calibration_home if variant=="mirror" else None)
                        self.calibration_offset=command-action
                    result=super().step(command,aperture)
                    calibration.append(dict(event,command=len(calibration)+1,nominal=np.asarray(action).tolist(),
                                            executed=result[1].tolist(),bad=result[2]["bad"]))
                    return result
            def record(env,home,c,**kwargs):
                assert len(calibration)==32
                save(dest/"calibration_guard.json",calibration)
                return roll(env,home,c,**kwargs)
            return Arm,go,record
        return wrap
    return factory


def work(simulate,mode,offset,shards):
    for group,i in COHORT[mode.split("_")[0]][offset::shards]:
        dest=folder(mode,group,i)
        if (dest/"result.json").is_file(): continue
        audit=e217.e216.audit
        task=read(audit.FRESH/"fresh_cases.json" if group=="fresh" else audit.OLD/"cases.json")[i]
        trial=simulate(task,"e120_ensemble",dest,10**9)
        log=read(dest/"calibration_guard.json")
        assert [r["command"] for r in trial["calibration"]]==[r["executed"] for r in log]
        assert trial["initial_estimator"]["bias"]==trial["final_estimator"]["bias"]
        row=dict(mode=mode,group=group,case=i,changed=[r["command"] for r in log if r["changed"]],
                 calibration_contacts=[r["command"] for r in log if r["bad"]],
                 **{k:trial[k] for k in ("success","grasped","lifted","collision")})
        save(dest/"result.json",row)
        print(row,flush=True)


if __name__=="__main__":
    with patch.object(e217.e216,"controller",controller),patch.object(e217.e216,"work",work):
        e217.e216.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
