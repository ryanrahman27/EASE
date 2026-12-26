"""Validate the E216 replays, summarize their outcomes and render paired videos."""
import sys
from unittest.mock import patch

import numpy as np

from . import closing_retreat_results as metrics
from . import descent_height_clearance as exp

ROOT, read, save = exp.ROOT, exp.read, exp.save


def compare_prefix(src, dest, name, n):
    a,b=[read(p/"trials"/(name+".json")) for p in (src,dest)]
    assert a["calibration"]==b["calibration"] and a["initial_estimator"]==b["initial_estimator"]
    assert b["initial_estimator"]["bias"]==b["final_estimator"]["bias"]
    assert a["trace"][:n]==b["trace"][:n]
    assert read(src/"actions"/(name+".json"))[:n]==read(dest/"actions"/(name+".json"))[:n]
    with np.load(src/"states"/(name+".npz")) as x,np.load(dest/"states"/(name+".npz")) as y:
        np.testing.assert_array_equal(x["states"][:n],y["states"][:n])


def summarize():
    exp.audit.base.verify()
    rows=[]
    for mode,cases in exp.COHORT.items():
        for g,i in cases:
            p=exp.folder(mode,g,i)
            name=exp.audit.rule.prev.stem(i)
            t=read(p/"trials"/(name+".json"))
            events=read(p/"e216_events.json")
            if mode=="base":
                reference="retreat" if (g,i)==("fresh",3) else "descent_align"
                ref=exp.prev.ROOT/reference/g/f"case_{i:02d}"
                n=len(t["trace"]) if reference=="retreat" else next(k for k,r in enumerate(t["trace"]) if r["phase"]=="retreat")
            else:
                reference="base"
                ref=exp.folder("base",g,i)
                n=events[0]["index"] if events else len(t["trace"])
            compare_prefix(ref,p,name,n)
            if (mode!="base" and not events) or (mode=="base" and reference=="retreat"):
                assert t["trace"]==read(ref/"trials"/(name+".json"))["trace"]
            with patch.object(metrics,"ROOT",ROOT):
                row=metrics.load(g,i,mode)
            descend=[r for r in t["trace"] if r["phase"]=="descend"]
            contact={}
            for k,r in enumerate(t["trace"]):
                if r["bad"] and r["phase"] not in contact:
                    contact[r["phase"]]=dict(command=sum(v["phase"]==r["phase"] for v in t["trace"][:k+1]),pairs=r["bad"])
            row.update(verified_prefix=n,reference=reference,events=len(events),forbidden_phase_first=contact,
                       descent_end_signed_z_mm=1000*(descend[-1]["position"][2]-.24))
            rows.append(row)
    save(ROOT/"paired_outcomes.json",rows)
    write_report(rows)
    for row in rows:
        print(row["mode"],row["group"],row["case"],row["success"],row["collision"],
              round(row["readiness_on_entry"]["height_mm"],1),row["events"])


def write_report(rows):
    def subset(mode,cases):
        return [r for r in rows if r["mode"]==mode and (r["group"],r["case"]) in cases]
    lines=["# E216 · Descent height and clearance on a six-joint fitting arm","",
           "All 13 placements use arm 1850115. The common controller combines E215’s descent and pre-close alignment with its post-release clearance guard. Each intervention reuses the baseline placement, calibration seed, E120 weights, online motion update, frozen bias, probe, recovery and interaction budget. The controller makes privileged simulator queries. These are development cases.","",
           "## Six height misses","",
           "The stall condition requires more than 24 mm excess height and less than 2 mm downward progress over eight commands, starting at descent command 21. The correction multiplies the vertical residual and its Jacobian row by four. The sustained variant retains this weighting on remaining eligible descent commands after the first stall.","",
           "| Height control | Median absolute height error at close entry | Commanded close | Lifted | Full placements | Episodes with forbidden contact |",
           "|---|---:|---:|---:|---:|---:|"]
    names={"base":"E215 common baseline","height":"During a stall","sustained":"Sustained after a stall","clearance":"Descent clearance"}
    for m in ("base","height","sustained"):
        s=subset(m,exp.HEIGHT)
        z=np.median([r["readiness_on_entry"]["height_mm"] for r in s])
        counts=[sum(r[k] for r in s) for k in ("commanded_close","lifted","success","collision")]
        lines.append(f"| {names[m]} | {z:.1f} mm | "+" | ".join(f"{n}/6" for n in counts)+" |")
    lines+=["","The target grasp height is 240 mm. The frozen close check also requires horizontal error within 8 mm, vertical error within 12 mm, tool-axis error below 0.08 and cube drift within 8 mm. Each row below shows the absolute vertical error on entering close after the fixed probe.","",
            "| Fresh ID | Baseline | During a stall | Sustained | Sustained outcome |",
            "|---|---:|---:|---:|---|"]
    for case in exp.HEIGHT:
        group=[subset(m,[case])[0] for m in ("base","height","sustained")]
        r=group[-1]
        flags=", ".join(r["forbidden_phase_first"])
        outcome="Placed" if r["success"] else ("Lifted" if r["lifted"] else ("Closed" if r["commanded_close"] else "Stayed open"))
        if flags: outcome+=f", forbidden contact during {flags}"
        lines.append(f"| {case[1]} | "+" | ".join(f'{v["readiness_on_entry"]["height_mm"]:.1f} mm' for v in group)+f" | {outcome} |")
    lines+=["","At close entry all six sustained-height replays met the 12 mm vertical tolerance. Placements 2 and 5 grasped, lifted and released stable cubes 11.44 mm and 1.27 mm from their targets. Pad-to-table contacts during close or lift cost both the strict task score. Placement 11 also recorded pad-to-table contact. On the four replays that stayed open, even the closest readiness attempt had 21.5–38.5 mm horizontal error and 0.281–0.446 tool-axis error.","","## Placement 7","",
            "The descent variant projects the baseline command against the original table constraints and the E215 pad/palm-to-proximal-link barriers during descent. It uses the same 40 mm activation distance, 7 mm clearance target and 20 ms incoming-velocity allowance as the retreat guard.","",
            "| Controller | Descent commands with forbidden contact | Lift commands with forbidden contact | Release commands with forbidden contact | Final cube XY error | Grasp / lift / released | Full success |",
            "|---|---:|---:|---:|---:|---|---|"]
    for m in ("base","clearance"):
        r=subset(m,[exp.TARGET])[0]
        counts=[sum(v["phase"]==ph for v in r["forbidden"]) for ph in ("descend","lift","release")]
        flags=" / ".join("yes" if r[k] else "no" for k in ("grasped","lifted","released"))
        lines.append(f"| {names[m]} | "+" | ".join(map(str,counts))+f' | {r["xy_mm"]:.2f} mm | {flags} | {r["success"]} |')
    lines+=["","Each contact count is a 40 ms command interval containing at least one forbidden contact. The descent guard preserved the grasp, lift and on-target release. The first post-calibration forbidden contact occurred at release command 31 between the left pad and links 1 and 2. E217 verified that calibration commands 14–17 had already registered link-to-table contacts that also count against full-episode success. The phase table above begins after calibration.","",
            "## Regression and verification","",
            "Checks cover fresh successes 3, 6 and 10 and historical E212 successes 0, 2 and 4. Historical and fresh IDs index different placements.","",
            "| Controller | Preserved | Control episodes with a new descent intervention |","|---|---:|---:|"]
    for m in names:
        s=subset(m,exp.CONTROLS)
        lines.append(f'| {names[m]} | {sum(r["success"] for r in s)}/6 | {sum(r["events"]>0 for r in s)} |')
    lines+=["","Every baseline reproduced its E215 starting condition through release. The baseline replay for fresh 3 reproduced its E215 retreat success throughout. Every target and control replay matched the common baseline in calibration, commands, states and trace before its first new intervention. Each final score was checked from the saved simulation state and episode contact history.","",
            "[Per-episode results](paired_outcomes.json) · [Protocol](protocol.json) · [Paired success and failure videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def videos(selected=None):
    from .grasp_comparison_videos import render,gallery
    vids=ROOT/"videos"
    vids.mkdir(exist_ok=True)
    clips=[]
    for mode in ("height","sustained","clearance"):
        if selected and mode!=selected: continue
        for g,i in exp.COHORT[mode]:
            dst=exp.folder(mode,g,i)
            src=exp.folder("base",g,i)
            stem=exp.audit.rule.prev.stem(i)
            name=f"{mode}_{g}_{i:02d}"
            meta=vids/(name+".json")
            if not meta.exists():
                b=read(src/"result.json")
                a=read(dst/"result.json")
                def label(row):
                    return "placed" if row["success"] else ("lifted, failed" if row["lifted"] else "missed placement")
                title=f"E216  /  {g.title()} {i}  /  {mode.title()}"
                specs=[("E215 common controller",src,stem),(f"Descent {mode}",dst,stem)]
                tr=read(dst/"trials"/(stem+".json"))["trace"]
                events=read(dst/"e216_events.json")
                marks=[]
                if events:
                    k=events[0]["index"]
                    marks.append(("descend",sum(s["phase"]=="descend" for s in tr[:k]),"first intervention"))
                clip=render(vids/(name+".mp4"),title,specs,marks,True)
                clip["caption"]=f"{g.title()} {i} · {mode} · baseline {label(b)}, intervention {label(a)}"
                save(meta,clip)
            clips.append(read(meta))
    if selected: return
    assert len(clips)==31
    gallery(vids,"E216 · Descent height and clearance","Paired full episodes, aligned by task phase. Fresh and historical IDs are separate series on the same arm.",clips)


if __name__=="__main__":
    summarize() if sys.argv[1]=="summarize" else videos(sys.argv[2] if len(sys.argv)>2 else None)
