"""Compare E217 against its archived E216 parents and render verified replays."""
import sys
from collections import Counter
from unittest.mock import patch

from . import contact_phase_guards as study
from . import closing_retreat_results as metrics
from .descent_height_results import compare_prefix

ROOT,read,save=study.ROOT,study.read,study.save


def pair(mode,g,i):
    parent=study.PARENTS[mode]
    src=study.e216.folder(parent,g,i)
    dst=study.folder(mode,g,i)
    stem=study.e216.audit.rule.prev.stem(i)
    a,b=[read(p/"actions"/(stem+".json")) for p in (src,dst)]
    first=next((k for k,(x,y) in enumerate(zip(a,b)) if x["executed_command"]!=y["executed_command"]),None)
    if first is None: assert len(a)==len(b)
    n=min(len(a),len(b)) if first is None else first
    compare_prefix(src,dst,stem,n)
    events=read(dst/"guard_events.json")
    if first is not None: assert events and events[0]["index"]<=first
    protected=("close","lift") if parent=="sustained" else ("release",)
    if first is not None: assert b[first]["phase"] in protected
    old_ap=read(src/"handoff.json"); new_ap=read(dst/"handoff.json")
    assert [r["aperture"] for r in old_ap[:n]]==[r["aperture"] for r in new_ap[:n]]
    def load(root,m):
        with patch.object(metrics,"ROOT",root): r=metrics.load(g,i,m)
        trial=read(root/m/g/f"case_{i:02d}"/"trials"/(stem+".json"))
        r["calibration_contacts"]=[dict(command=k+1,pairs=sorted({tuple(sorted(x)) for x in a["bad"]}))
                                   for k,a in enumerate(trial["calibration"]) if a["bad"]]
        counts=Counter(e["phase"] for e in r["forbidden"])
        if r["calibration_contacts"]: counts["calibration"]=len(r["calibration_contacts"])
        r["contact_commands"]=dict(counts)
        assert bool(counts)==r["collision"]
        return r
    return dict(mode=mode,parent=parent,group=g,case=i,control=(g,i) in study.e216.CONTROLS,
                prefix_commands=n,identical_complete_trajectory=first is None,guard_events=len(events),
                baseline=load(study.e216.ROOT,parent),treatment=load(ROOT,mode))


def summarize():
    study.e216.audit.base.verify()
    rows=[pair(m,g,i) for m,cases in study.COHORT.items() for g,i in cases]
    save(ROOT/"paired_outcomes.json",rows)
    lines=["# E217 · Pad clearance during grasp and arm clearance during release","",
           "This paired experiment uses the same six-joint fitting arm (1850115), placements and calibration seeds as E216. Every run keeps E120, its calibrated bias, the recovery controller, readiness decisions and phase budgets fixed in the implementation. Online history continues to update from executed commands. All added checks use privileged simulation geometry.","",
           "## Target placements","",
           "| Placement | Intervention | Forbidden command intervals, before → after | Cube XY error, before → after | Grasp / lift / released after | Full success, before → after |",
           "|---|---|---|---:|---|---|"]
    labels={"pads":"Pad/table preview","release":"Release self-clearance"}
    for r in rows:
        if r["control"]: continue
        a,b=r["baseline"],r["treatment"]
        def counts(v): return ", ".join(f"{k} {n}" for k,n in v["contact_commands"].items()) or "none"
        def yn(v): return "yes" if v else "no"
        flags=" / ".join(yn(b[k]) for k in ("grasped","lifted","released"))
        lines.append(f'| {r["case"]} | {labels[r["mode"]]} | {counts(a)} → {counts(b)} | {a["xy_mm"]:.2f} → {b["xy_mm"]:.2f} mm | {flags} | {yn(a["success"])} → {yn(b["success"])} |')
    lines+=["","**Placements 2 and 5 became full successes.** The pad guard eliminated all forbidden contacts while preserving the grasp, lift and on-target release. **Placement 7 completed all post-calibration phases without forbidden contact.** The whole-episode failure is explained by four unchanged calibration commands where links 1 and 2 hit the table. E216's earlier analysis overlooked these contacts because its contact breakdown began at approach.","",
            "Contact counts are 40 ms command intervals containing at least one forbidden contact. Calibration contacts carry forward into the strict episode score. Success also requires a bilateral grasp and lift, final XY error under 25 mm, cube height within 5 mm of 215 mm, final speed below the original threshold and release from both pads.","",
            "The pad intervention starts from sustained descent-height correction. It previews the full close or lift servo interval with the commanded aperture, and tries increasingly conservative pad margins only if nominal clearance is at risk. The release intervention starts from descent self-clearance and adds the same pad/palm-to-link barrier while the gripper opens. These are independently evaluated branches.","",
            "## Six previous successes","",
            "| Control placement | Pad parent → intervention | Release parent → intervention |","|---|---|---|"]
    for g,i in study.e216.CONTROLS:
        cells=[]
        for m in ("pads","release"):
            r=next(r for r in rows if (r["mode"],r["group"],r["case"])==(m,g,i))
            def score(s): return "pass" if s["success"] else "fail"
            cells.append(score(r["baseline"])+" → "+score(r["treatment"]))
        lines.append(f"| {g.title()} {i} | "+" | ".join(cells)+" |")
    lines+=["","Fresh and historical IDs refer to distinct E213 and E212 placements respectively. Each replay matched its E216 parent in calibration, initial estimator, commands, states and task trace up to its first changed command. The final score was independently reconstructed from the saved state, episode grasp/lift flags and contact history. Results measure these known placements on one simulated arm.","",
            "[Protocol](protocol.json) · [Paired measurements](paired_outcomes.json) · [Success and failure replays](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def videos():
    from .grasp_comparison_videos import render,gallery
    clips=[]
    vid=ROOT/"videos";vid.mkdir(exist_ok=True)
    for row in read(ROOT/"paired_outcomes.json"):
        mode,g,i=row["mode"],row["group"],row["case"]
        src=study.e216.folder(row["parent"],g,i); dst=study.folder(mode,g,i)
        stem=study.e216.audit.rule.prev.stem(i)
        fn=f"{mode}_{g}_{i:02d}"
        meta=vid/(fn+".json")
        if not meta.exists():
            trace=read(src/"trials"/(stem+".json"))["trace"]
            marks=[]
            for flag,k in (("first command change",row["prefix_commands"]),("parent contact",next((k for k,r in enumerate(trace) if r["bad"]),len(trace)))):
                if k<len(trace):
                    ph=trace[k]["phase"]
                    marks.append((ph,sum(t["phase"]==ph for t in trace[:k]),flag))
            specs=[("E216 / "+row["parent"],src,stem),("E217 / "+mode,dst,stem)]
            clip=render(vid/(fn+".mp4"),f"E217  /  {g.title()} {i}  /  {mode}",specs,marks,True)
            clip["caption"]=f'{g.title()} {i} · {mode} · E216 {"pass" if row["baseline"]["success"] else "fail"} / E217 {"pass" if row["treatment"]["success"] else "fail"}'
            save(meta,clip)
        clips.append(read(meta))
    from .contact_phase_calibration_video import render_calibration
    clips.append(render_calibration(vid))
    gallery(vid,"E217 · Grasp and release clearance","Paired post-calibration episodes are aligned by task phase. The additional placement 7 calibration replay shows the earlier contact retained by the full-episode scorer.",clips)


if __name__=="__main__":
    summarize() if sys.argv[1]=="summarize" else videos()
