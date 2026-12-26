"""Strict outcome audit and paired trajectory videos for E219."""
import sys
from collections import Counter
from unittest.mock import patch
import numpy as np

from . import combined_pick_place as exp
from . import closing_retreat_results as metrics

ROOT,read,save=exp.ROOT,exp.read,exp.save
LABELS={"combined_mirror":"Combined","pads_mirror":"Pad branch","release_mirror":"Release branch"}


def measure(mode,g,i,tasks):
    p=exp.folder(mode,g,i)
    stem=exp.audit.rule.prev.stem(i)
    tr=read(p/"trials"/(stem+".json"))
    # The historical reader uses local ID indexing. Supply the exact locked
    # placement list, including sparse historical IDs, without touching its files.
    def task_read(path):
        if path in (exp.audit.FRESH/"fresh_cases.json",exp.audit.OLD/"cases.json"):
            return {t["case"]:t for t in tasks[g]}
        return read(path)
    with patch.object(metrics,"ROOT",ROOT),patch.object(metrics,"read",task_read):
        row=metrics.load(g,i,mode)
    counts=Counter(e["phase"] for e in row["forbidden"])
    calibration_hits=[j for j,r in enumerate(tr["calibration"],1) if r["bad"]]
    if calibration_hits: counts["calibration"]=len(calibration_hits)
    assert bool(counts)==row["collision"]
    assert row["success"]==read(p/"result.json")["success"]
    if mode==exp.MODES[0]:
        events=read(p/"guard_events.json")
        row["guard_commands"]={"mirrored_or_adjusted":sum(r["changed"] for r in read(p/"calibration_guard.json")),
                                "height":len(read(p/"height_events.json")),
                                "descent_clearance":len(read(p/"descent_clearance_events.json")),
                                "pad_review":sum(r["phase"] in ("close","lift") for r in events),
                                "release_clearance":sum(r["phase"]=="release" for r in events)}
        if g!="new":
            ref=exp.prev.folder(exp.parent(g,i),g,i)
            archived=read(ref/"trials"/(stem+".json"))
            one,two=[read(q/"actions"/(stem+".json")) for q in (ref,p)]
            first=next((k for k,(a,b) in enumerate(zip(one,two)) if a["executed_command"]!=b["executed_command"]),None)
            if first is None: assert len(one)==len(two)
            n=first if first is not None else len(one)
            assert archived["calibration"]==tr["calibration"] and archived["trace"][:n]==tr["trace"][:n]
            with np.load(ref/"states"/(stem+".npz")) as a,np.load(p/"states"/(stem+".npz")) as b:
                np.testing.assert_array_equal(a["states"][:n],b["states"][:n])
            row["first_changed_command"]=None if first is None else dict(index=first,phase=two[first]["phase"])
    row["contact_commands"]=dict(counts)
    row["calibration_contacts"]=calibration_hits
    row["seed"]=next(t["calibration_seed"] for t in tasks[g] if t["case"]==i)
    return row


def report():
    exp.verify()
    tasks=read(ROOT/"cases.json")
    known=[measure(exp.MODES[0],g,i,tasks) for g,i in exp.KNOWN]
    new=[measure(m,"new",t["case"],tasks) for t in tasks["new"] for m in exp.MODES]
    save(ROOT/"episode_metrics.json",dict(known=known,new=new))
    lookup={(r["case"],r["mode"]):r for r in new}
    for t in tasks["new"]:
        stem=exp.audit.rule.prev.stem(t["case"])+".json"
        trials=[read(exp.folder(m,"new",t["case"])/"trials"/stem) for m in exp.MODES]
        for other in trials[1:]:
            assert trials[0]["calibration"]==other["calibration"] and trials[0]["initial_estimator"]==other["initial_estimator"]
    def score(r):return "Pass" if r["success"] else "Fail"
    def ids(vals):return ", ".join(map(str,vals)) or "None"
    n=len(tasks["new"])
    lines=["# E219 · One controller for calibration, grasp and release","",
           "One fixed controller uses the mirrored calibration probe, sustained descent height correction, descent link clearance, close/lift pad clearance, release link clearance and the guarded retreat. When height and clearance are both active, the height-weighted command goes through the clearance projection. It uses E120’s online motion estimate, the existing recovery and privileged MuJoCo geometry. Every placement uses the same phase rules.","",
           "## Regression on earlier successes","",
           f"The combined controller retained **{sum(r['success'] for r in known)}/{len(known)}** known successes. These placements were used during development.","",
           "| Placement | Previously successful E218 branch | Combined | Final XY error | Forbidden contact phases |","|---|---|---|---:|---|"]
    for r in known:
        g,i=r["group"],r["case"]
        lines.append(f'| {g} {i} | {LABELS[exp.parent(g,i)]} | {score(r)} | {r["xy_mm"]:.2f} mm | {", ".join(r["contact_commands"]) or "None"} |')
    lines+=["","## Prospective placement test","",
            f"The {n} placements and calibration seeds were locked before the regression test. Each target was 60 mm from the cube’s starting position on the same six-joint fitting arm (1850115). All three controllers ran the same paired cases. A strict success requires grasp, lift, release, final position and speed within tolerance, and zero forbidden contact including calibration.","",
            "| Controller | Grasped | Lifted | Strict success | Episodes with forbidden contact |","|---|---:|---:|---:|---:|"]
    for m in exp.MODES:
        s=[r for r in new if r["mode"]==m]
        lines.append("| "+LABELS[m]+" | "+" | ".join(f'{sum(r[k] for r in s)}/{n}' for k in ("grasped","lifted","success","collision"))+" |")
    for m in exp.MODES[1:]:
        wins=[];losses=[]
        for i in range(n):
            a,b=lookup[i,exp.MODES[0]],lookup[i,m]
            if a["success"] and not b["success"]: wins.append(i)
            if b["success"] and not a["success"]: losses.append(i)
        changes=[]
        if wins: changes.append(f"The combined controller gained placement IDs {ids(wins)}.")
        if losses: changes.append(f"The combined controller lost placement IDs {ids(losses)}.")
        if wins and not losses: changes.append("It retained every success of the comparison branch.")
        diff=" ".join(changes) if changes else "Both succeeded on exactly the same placements."
        lines+=["",f"Paired comparison against the {LABELS[m].lower()}. {diff}"]
    failures=[r for r in new if r["mode"]==exp.MODES[0] and not r["success"]]
    if failures:
        lines+=["",f'Of the {len(failures)} unsuccessful combined episodes, {sum(not r["commanded_close"] for r in failures)} never commanded finger closure, {sum(r["grasped"] for r in failures)} recorded a grasp, and {sum(r["lifted"] for r in failures)} recorded a lift. Forbidden contact occurred in {sum(r["collision"] for r in failures)}. These counts can overlap.']
        pose_misses=[r for r in failures if r["best_gate"]["xy_mm"]>8 and r["best_gate"]["axis"]>=.08]
        lines+=["",f'At the recorded close check closest to meeting all four tolerances, {len(pose_misses)} of these failures still exceeded both the 8 mm horizontal limit and the 0.08 tool-axis error limit. The check is ranked by the largest tolerance-normalized error; its measurements are saved for each placement.']
    lines+=["","| New placement | Combined | Pad branch | Release branch | Combined gripper closed | Combined outcome details |","|---:|---|---|---|---|---|"]
    for i in range(n):
        r=lookup[i,exp.MODES[0]]
        detail=f'{r["xy_mm"]:.2f} mm final XY error' if r["lifted"] else ("grasped without lift" if r["grasped"] else "no grasp")
        if r["collision"]: detail+="; forbidden contact during "+", ".join(r["contact_commands"])
        lines.append(f'| {i} | '+" | ".join(score(lookup[i,m]) for m in exp.MODES)+f' | {"Yes" if r["commanded_close"] else "No"} | {detail} |')
    lines+=["","## What this establishes","",
            "The regression panel measures compatibility of the earlier fixes. The prospective panel measures placement generalization within one simulated arm and previously used workspace bounds. New-arm transfer and the value of learned history updates are separate questions. In the earlier E181 prospective test on 12 unseen six-joint bodies, online E120 completed 34/48 trials, the analytical estimator 35/48, and calibration-only E120 32/48; paired uncertainty intervals included zero. E181 used an earlier controller and a different cohort.","",
            "[Prospective case manifest](cases.json) · [Experiment lock](lock.json) · [Episode measurements](episode_metrics.json) · [Paired videos](videos/index.html) · [Earlier new-body comparison](../ease_fresh_recovery_v1/report.md)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def videos(stage):
    from .grasp_comparison_videos import render,gallery
    vid=ROOT/"videos";vid.mkdir(exist_ok=True)
    tasks=read(ROOT/"cases.json")
    pairs=[(g,i,exp.parent(g,i)) for g,i in exp.KNOWN] if stage=="known" else [
        ("new",t["case"],m) for t in tasks["new"] for m in exp.MODES[1:]]
    for g,i,m in pairs:
        src=exp.prev.folder(m,g,i) if stage=="known" else exp.folder(m,g,i)
        dst=exp.folder(exp.MODES[0],g,i)
        if stage=="ready" and not all((p/"result.json").exists() for p in (src,dst)): continue
        stem=exp.audit.rule.prev.stem(i)
        name=f"{g}_{i:02d}_{m}"
        meta=vid/(name+".json")
        if meta.exists():continue
        a,b=[read(p/"trials"/(stem+".json")) for p in (src,dst)]
        marks=[]
        hit=next((k for k,r in enumerate(b["trace"]) if r["bad"]),None)
        if hit is not None:
            phase=b["trace"][hit]["phase"]
            marks.append((phase,sum(s["phase"]==phase for s in b["trace"][:hit]),"combined: forbidden contact"))
        clip=render(vid/(name+".mp4"),f"E219   /   {g.title()} {i}",[(LABELS[m],src,stem),("Combined",dst,stem)],marks,True)
        clip["caption"]=f'{g.title()} {i} · {LABELS[m]} {"pass" if a["success"] else "fail"} / combined {"pass" if b["success"] else "fail"}'
        save(meta,clip)
    if stage=="new":
        clips=[read(f) for f in sorted(vid.glob("*_mirror.json"))]
        assert len(clips)==len(exp.KNOWN)+2*len(tasks["new"])
        gallery(vid,"E219 · Combined controller","Phase-aligned pick-and-place episodes. Left: earlier controller. Right: combined controller. Scores include calibration.",clips)


if __name__=="__main__":
    if sys.argv[1]=="report": report()
    else: videos(sys.argv[1])
