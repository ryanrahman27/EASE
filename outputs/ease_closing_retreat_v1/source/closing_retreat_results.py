"""Paired outcome summaries and state-verified videos for E215."""
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import closing_retreat_test as exp

ROOT, read, save = exp.ROOT, exp.read, exp.save


def load(group, i, mode):
    native = mode == "native"
    path = exp.audit.folder(group,"native",i) if native else ROOT/mode/group/f"case_{i:02d}"
    stem = exp.audit.rule.prev.stem(i)
    t = read(path/"trials"/(stem+".json"))
    h = read(path/("controller.json" if native else "handoff.json"))
    task = read(exp.audit.FRESH/"fresh_cases.json" if group=="fresh" else exp.audit.OLD/"cases.json")[i]
    m = mujoco.MjModel.from_xml_path(str(path/"states"/(stem+".xml")))
    d = mujoco.MjData(m)
    with np.load(path/"states"/(stem+".npz")) as buf:
        states = buf["states"]
    def restore(k):
        d.qpos[:],d.qvel[:] = states[k,:m.nq],states[k,m.nq:]
        mujoco.mj_forward(m,d)
    close = [k for k,r in enumerate(h) if r["phase"]=="close"]
    gates=[]
    for k in close:
        restore(k-1)
        gap=d.site("grasp_center").xpos-np.r_[task["xy"],.24]
        axis=np.linalg.norm(d.site("grasp_center").xmat.reshape(3,3)[:,2]-[0,0,1])
        drift=1000*np.linalg.norm(d.body("object").xpos[:2]-task["xy"])
        errors=[1000*np.linalg.norm(gap[:2]),1000*abs(gap[2]),axis,drift]
        ratio=max(np.divide(errors,[8.,12.,.08,8.]))
        gates.append(dict(command=k-close[0]+1,xy_mm=errors[0],height_mm=errors[1],axis=axis,cube_drift_mm=drift,ratio=ratio))
        if not h[k]["aligning"]: break
    restore(-1)
    obj=d.body("object").xpos
    addr=m.jnt_dofadr[m.joint("object_free").id]
    cube=m.geom("cube").id
    pads={m.geom(n).id for n in ("gripper_left_pad","gripper_right_pad")}
    released=not any(cube in (s.geom1,s.geom2) and pads.intersection((s.geom1,s.geom2)) for s in d.contact[:d.ncon])
    xy=float(1000*np.linalg.norm(obj[:2]-task["target"]))
    speed=float(np.linalg.norm(d.qvel[addr:addr+6]))
    assert t["success"] == bool(t["grasped"] and t["lifted"] and not t["collision"] and xy<25 and abs(1000*obj[2]-215)<5 and speed<.02 and released)
    return dict(group=group,case=i,mode=mode,arm=task["arm"]["seed"],readiness_on_entry=gates[0],
                best_gate=min(gates,key=lambda r:r["ratio"]),commanded_close=any(h[k]["aperture"]>0 for k in close),
                success=t["success"],grasped=t["grasped"],lifted=t["lifted"],collision=t["collision"],
                forbidden=[dict(index=k,phase=r["phase"],pairs=r["bad"]) for k,r in enumerate(t["trace"]) if r["bad"]],
                released=released,xy_mm=xy,height_mm=1000*obj[2],speed=speed,phases=t["phases"],
                final_tool_error_mm=1000*t["trace"][-1]["position_error"])


def video(mode, group, i, clips):
    from .grasp_comparison_videos import render
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    fn=f"{group}_{i:02d}_{mode}"
    meta=folder/(fn+".json")
    if not meta.exists():
        p=ROOT/mode/group/f"case_{i:02d}"
        stem=exp.audit.rule.prev.stem(i)
        native=exp.audit.folder(group,"native",i)
        labels=dict(retreat="Retreat clearance",align="Pre-close alignment",descent_align="Descent + pre-close")
        baseline=read(native/"trials"/(stem+".json"))
        alt=read(p/"result.json")
        def outcome(r):
            return "placed" if r["success"] else ("lifted, task failed" if r["lifted"] else ("grasped, task failed" if r["grasped"] else "missed grasp"))
        title=f"E215  /  {group.title()} placement {i}  /  {labels[mode]}"
        marks={"retreat":[("retreat",1,"native self-contact")],"align":[("close",0,"readiness check")],
               "descent_align":[("descend",20,"alignment eligible"),("close",0,"readiness check")]}
        data=render(folder/(fn+".mp4"),title,[("Native E120",native,stem),(labels[mode],p,stem)],marks[mode],True)
        data["caption"]=f"{group.title()} {i} · {labels[mode]} · native {outcome(baseline)} / intervention {outcome(alt)}"
        save(meta,data)
    clips.append(read(meta))


def videos(mode):
    from .grasp_comparison_videos import gallery
    clips=[]
    if mode=="gallery":
        for f in sorted((ROOT/"videos").glob("*_*.json")): clips.append(read(f))
        assert len(clips) == len({c["file"] for c in clips}) == 31
        gallery(ROOT/"videos","E215 · Alignment and retreat","Phase-synchronized full episodes. Each left-hand replay uses native E120.",clips)
        return
    for group,i in ([("fresh",3)] if mode=="retreat" else [("fresh",i) for i in range(12)]+[("old",i) for i in (0,2,4)]):
        video(mode,group,i,clips)


def summarize():
    exp.audit.base.verify()
    groups=[("fresh",i) for i in range(12)]+[("old",i) for i in (0,2,4)]
    data=[load(g,i,m) for g,i in groups for m in ("native","align","descent_align")]
    data.append(load("fresh",3,"retreat"))
    save(ROOT/"paired_outcomes.json",data)
    for row in data:
        if row["mode"]=="native": continue
        i,g,m=row["case"],row["group"],row["mode"]
        ref=exp.audit.folder(g,"native",i)
        folder=ROOT/m/g/f"case_{i:02d}"
        prefix=read(folder/"result.json")["verified_prefix"]
        name=exp.audit.rule.prev.stem(i)+".json"
        assert read(folder/"actions"/name)[:prefix] == read(ref/"actions"/name)[:prefix]
        a,b=read(folder/"handoff.json"),read(ref/"controller.json")
        assert all(p["phase"]==q["phase"] and p["aperture"]==q["aperture"] for p,q in zip(a[:prefix],b[:prefix]))
    for mode in ("native","align","descent_align","retreat"):
        for group,subset in (("11 misses",lambda r:r["group"]=="fresh" and r["case"]!=3),
                             ("placement 3",lambda r:r["group"]=="fresh" and r["case"]==3),
                             ("controls",lambda r:r["group"]=="old")):
            rows=[r for r in data if r["mode"]==mode and subset(r)]
            if rows: print(mode,group,*[sum(r[k] for r in rows) for k in ("commanded_close","grasped","lifted","success","collision")])
    for r in data:
        if r["mode"]=="native" and r["group"]=="fresh":print(r["case"],[round(s["best_gate"]["ratio"],2) for s in data if s["case"]==r["case"] and s["group"]=="fresh"])


if __name__=="__main__":
    summarize() if sys.argv[1]=="summarize" else videos(sys.argv[1])
