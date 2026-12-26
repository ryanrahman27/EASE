"""E218 paired measurements and regression checks from recorded rollouts."""
import sys
from collections import Counter
from unittest.mock import patch

import mujoco
import numpy as np

from . import calibration_table_guard as study
from . import closing_retreat_results as metrics

ROOT,read,save=study.ROOT,study.read,study.save
VARIANTS={"":"Single command, 0.10 mm","_minimal":"Single command, 0.01 mm",
          "_block":"Four-command offset","_mirror":"Mirrored four-command probe"}


def trial_at(p,stem):
    return read(p/"trials"/(stem+".json"))


def calibrate_replay(p,stem,home,frame=None):
    tr=trial_at(p,stem)
    m=mujoco.MjModel.from_xml_path(str(p/"states"/(stem+".xml")))
    d=mujoco.MjData(m)
    mujoco.mj_resetData(m,d)
    d.qpos[:6]=home;d.ctrl[:6]=home
    mujoco.mj_forward(m,d)
    table=m.geom("table").id
    links=[int(m.body(f"link{i}").geomadr[0]) for i in range(6)]
    records=[]
    for k,rec in enumerate(tr["calibration"],1):
        d.ctrl[:6]=d.qpos[:6]+rec["command"]
        gap=float("inf")
        hit=set()
        for j in range(20):
            mujoco.mj_step(m,d)
            distances=[mujoco.mj_geomDistance(m,d,l,table,.2,None) for l in links]
            gap=min(gap,min(distances))
            contacts={l for c in d.contact[:d.ncon] for l in links if {c.geom1,c.geom2}=={table,l}}
            hit.update(contacts)
            if frame and (j+1)%5==0: frame(m,d,k,j+1,hit,1000*gap)
        mujoco.mj_forward(m,d)
        gap=min(gap,*(mujoco.mj_geomDistance(m,d,l,table,.2,None) for l in links))
        np.testing.assert_allclose(d.site("grasp_center").xpos,rec["position"],atol=1e-9,rtol=0)
        assert hit=={l for pair in rec["bad"] for l in links if set(pair)=={str(l),"table"}}
        records.append(dict(command=k,min_mm=1000*gap,touched=sorted(hit),target_q_rad=d.ctrl[:6].tolist()))
    return records


def summarize():
    study.e217.e216.audit.base.verify()
    rows=[]
    target_replays={}
    for suffix,label in VARIANTS.items():
        for branch,cohort in study.COHORT.items():
            mode=branch+suffix
            for g,i in cohort:
                p=study.folder(mode,g,i);ref=study.e217.folder(branch,g,i)
                stem=study.e217.e216.audit.rule.prev.stem(i)
                b=trial_at(ref,stem);t=trial_at(p,stem)
                events=read(p/"calibration_guard.json");changes=read(p/"result.json")["changed"]
                assert len(events)==len(t["calibration"])==len(b["calibration"])==32
                n=changes[0]-1 if changes else 32
                assert t["calibration"][:n]==b["calibration"][:n]
                assert len(t["trace"])+32==t["steps"]
                assert t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
                if not changes:
                    assert t==b
                    assert read(p/"actions"/(stem+".json"))==read(ref/"actions"/(stem+".json"))
                    with np.load(p/"states"/(stem+".npz")) as a,np.load(ref/"states"/(stem+".npz")) as c:
                        np.testing.assert_array_equal(a["states"],c["states"])
                def measure(root,m,tr):
                    with patch.object(metrics,"ROOT",root): r=metrics.load(g,i,m)
                    cal=[j for j,v in enumerate(tr["calibration"],1) if v["bad"]]
                    counts=dict(Counter(x["phase"] for x in r["forbidden"]))
                    assert bool(cal or counts)==r["collision"]
                    return dict(calibration_contact_commands=cal,task_contact_counts=counts,**r)
                rows.append(dict(branch=branch,variant=mode,rule=label,group=g,case=i,changed_commands=changes,
                                 identical_full_replay=not changes,matched_calibration_prefix=n,
                                 baseline=measure(study.e217.ROOT,branch,b),guard=measure(ROOT,mode,t)))
                if (g,i)==("fresh",7):
                    task=read(study.e217.e216.audit.FRESH/"fresh_cases.json")[i]
                    if "E217" not in target_replays:
                        target_replays["E217"]=calibrate_replay(ref,stem,task["home"])
                    target_replays[mode]=calibrate_replay(p,stem,task["home"])
                    if suffix=="_mirror":
                        original=np.array([r["target_q_rad"] for r in target_replays["E217"]])
                        guarded=np.array([r["target_q_rad"] for r in target_replays[mode]])
                        expected=original.copy()
                        expected[12:16]=2*np.array(task["home"])-original[12:16]
                        np.testing.assert_allclose(guarded,expected,atol=1e-12,rtol=0)
    save(ROOT/"calibration_replays.json",target_replays)
    save(ROOT/"paired_outcomes.json",rows)
    write_report(rows,target_replays)
    return rows


def write_report(rows,replays):
    target=[r for r in rows if (r["group"],r["case"])==("fresh",7)]
    lines=["# E218 · Calibration link clearance and complete pick-and-place","",
           "**Fresh placement 7 passed the full task with a mirrored calibration probe.** A four-command preview detected the unsafe movement before command 13. Reflecting the target about the calibration home retained the original probe amplitude and changed commands 13–16. Command 17 then cleared the table on its normal feedback command. E120 received the measured responses of the modified trajectory.","",
           "## Placement 7","",
           "| Calibration rule | Changed commands | Commands with calibration contact | Minimum calibration gap | Later commands with forbidden contact | Final cube XY error | Strict score |",
           "|---|---|---:|---:|---|---:|---|"]
    def table_row(label,changes,r,gaps):
        phases=", ".join(f"{v} {k}" for k,v in r["task_contact_counts"].items()) or "None"
        return (f'| {label} | {changes} | {len(r["calibration_contact_commands"])} | '
                f'{min(x["min_mm"] for x in gaps):.3f} mm | {phases} | {r["xy_mm"]:.2f} mm | '
                f'{"Pass" if r["success"] else "Fail"} |')
    lines.append(table_row("E217 parent","—",target[0]["baseline"],replays["E217"]))
    for r in target:
        lines.append(table_row(r["rule"],", ".join(map(str,r["changed_commands"])),r["guard"],replays[r["variant"]]))
    lines+=["","The minimum signed gap is taken over all six arm links and all 32 calibration intervals at 2 ms resolution. Negative values indicate penetration. The archived episode contacted the tabletop with links 1 and 2 during commands 14–17. Every guard removed those contacts. The first three variants later registered forbidden contacts and retained a failure under the original scorer. The mirrored variant grasped, lifted and released the cube, which settled at 214.928 mm height. Its final XY error was 1.28 mm (25 mm tolerance).","",
            "## Previous successes","",
            "The two archived E217 task controllers remain distinct. The pad branch previously placed fresh 2 and 5 plus the six earlier controls. The release branch previously placed the same six controls. Each guard was run on both branches wherever an earlier success existed.","",
            "| Guard | Pad branch retained | Release branch retained | Distinct previous successes retained | Entire control replays exactly matched |","|---|---:|---:|---:|---:|"]
    for label in VARIANTS.values():
        group=[r for r in rows if r["rule"]==label and (r["group"],r["case"])!=("fresh",7)]
        assert all(r["baseline"]["success"] for r in group)
        unique={(r["group"],r["case"]) for r in group}
        retained=sum(all(v["guard"]["success"] for v in group if (v["group"],v["case"])==key) for key in unique)
        counts=[sum(r["guard"]["success"] for r in group if r["branch"]==branch) for branch in ("pads","release")]
        lines.append(f'| {label} | {counts[0]}/8 | {counts[1]}/6 | {retained}/8 | {sum(r["identical_full_replay"] for r in group)}/14 |')
    lines+=["","The eight placements are fresh 2, 3, 5, 6 and 10, and historical 0, 2 and 4. Tests reused archived seeds, task budgets, E120 weights and recovery behavior. The calibrated estimate and bias were recomputed from the executed physical calibration; the bias remained frozen throughout the task. The replay audit checks the complete trial, commands and saved states on every unchanged control.","",
            "## Interpretation","",
            "This was an exploratory comparison on one known six-joint fitting arm. Preventing calibration contact was sufficient to remove the original failure event. The downstream score also depended on which safe excitation was used. Mirroring retained the prescribed excitation amplitude and led to collision-free task execution on this placement. These trials do not establish that preserving amplitude alone caused the improvement or that the guard transfers to a new arm.","",
            "[Protocol](protocol.json) · [Paired outcomes](paired_outcomes.json) · [Calibration measurements](calibration_replays.json) · [Videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def videos():
    from .grasp_comparison_videos import render,gallery
    vid=ROOT/"videos";vid.mkdir(exist_ok=True)
    clips=[]; reuse={};index=[]
    for r in read(ROOT/"paired_outcomes.json"):
        mode,branch,g,i=r["variant"],r["branch"],r["group"],r["case"]
        stem=study.e217.e216.audit.rule.prev.stem(i)
        p=study.folder(mode,g,i);ref=study.e217.folder(branch,g,i)
        cachekey=(branch,g,i)
        if r["identical_full_replay"] and cachekey in reuse:
            index.append(dict(mode=mode,group=g,case=i,file=reuse[cachekey]));continue
        fn=f"{mode}_{g}_{i:02d}.mp4"
        flags=r["guard"]["forbidden"]
        tr=trial_at(p,stem)["trace"]
        marks=[]
        if flags:
            h=flags[0];marks=[(h["phase"],sum(x["phase"]==h["phase"] for x in tr[:h["index"]]),"first task contact")]
        clip=render(vid/fn,f"E218   /   {g.title()} {i}   /   {r['rule']}",
                    [("E217 / "+branch,ref,stem),("Calibration guard",p,stem)],marks,True)
        description="Prior success, identical trajectory" if r["identical_full_replay"] else r["rule"]
        clip["caption"]=f"{g.title()} {i} · {description} · {branch} · "+("full success" if r["guard"]["success"] else "episode failed")
        if r["identical_full_replay"]: reuse[cachekey]=fn
        clips.append(clip);index.append(dict(mode=mode,group=g,case=i,file=fn))
    calibration_manifest=vid/"calibration_manifest.json"
    if not calibration_manifest.exists(): calibration_videos()
    clips.extend(read(calibration_manifest))
    highlights=["release_mirror_case07_calibration.mp4","release_mirror_fresh_07.mp4"]
    clips.sort(key=lambda c:highlights.index(c["file"]) if c["file"] in highlights else 2)
    save(vid/"episode_index.json",index)
    gallery(vid,"E218 · Calibration clearance","Each guarded run is compared against its matching E217 branch. Verified identical control trajectories share a video. The calibration clips replay the 32 physical commands separately.",clips)


def calibration_videos():
    import cv2
    import imageio.v2 as imageio
    from .grasp_comparison_videos import digest
    vid=ROOT/"videos";vid.mkdir(exist_ok=True)
    clips=[]
    task=read(study.e217.e216.audit.FRESH/"fresh_cases.json")[7]
    stem=study.e217.e216.audit.rule.prev.stem(7)
    def calibration_frames(p,label):
        frames=[];renderer=None
        def frame(m,d,k,j,touched,gap):
            nonlocal renderer
            if renderer is None: renderer=mujoco.Renderer(m,width=320,height=240)
            cam=mujoco.MjvCamera();cam.lookat[:]=np.mean(d.geom_xpos[[3,4]],axis=0)
            cam.azimuth,cam.elevation,cam.distance=130,-15,.67
            colors=m.geom_rgba[[3,4]].copy()
            if touched: m.geom_rgba[list(touched)]=[1,.14,.06,1]
            renderer.update_scene(d,cam)
            im=np.full((320,320,3),25,np.uint8);im[36:276]=renderer.render();m.geom_rgba[[3,4]]=colors
            for msg,y in ((label,23),(f"Calibration {k:02d}/32    {j*2} ms",295),(f"Min link gap {gap:.3f} mm",314)):
                cv2.putText(im,msg,(6,y),cv2.FONT_HERSHEY_SIMPLEX,.49,(238,238,238),1,cv2.LINE_AA)
            frames.append(im)
        try: calibrate_replay(p,stem,task["home"],frame)
        finally:
            if renderer is not None: renderer.close()
        return frames
    old=calibration_frames(study.e217.folder("release","fresh",7),"Archived E217")
    for suffix,label in VARIANTS.items():
        mode="release"+suffix;new=calibration_frames(study.folder(mode,"fresh",7),label)
        path=vid/f"{mode}_case07_calibration.mp4"
        with imageio.get_writer(path,fps=20,codec="libx264",quality=7,macro_block_size=16) as out:
            for a,b in zip(old,new,strict=True):out.append_data(np.hstack((a,b)))
        with imageio.get_reader(path) as stream:
            assert stream.count_frames()==128 and stream.get_data(127).shape==(320,640,3)
        clips.append(dict(file=path.name,caption="Fresh 7 · calibration · "+label,frames=128,sha256=digest(path)))
    save(vid/"calibration_manifest.json",clips)


if __name__=="__main__":
    {"summarize":summarize,"videos":videos,"calibration_videos":calibration_videos}[sys.argv[1]]()
