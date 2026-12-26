"""Score the E205 privileged diagnostic and save state-verified success/failure replays."""
from collections import Counter
import csv
from pathlib import Path

from .grasp_comparison_report import effect,register
from .grasp_comparison_videos import render,gallery
from .grasp_divergence_replay import ROOT as MATCH,PANELS,stem,read,save
from .stall_pose_guidance import ROOT


def stats(rows):
    e=effect([dict(r,lower=r["candidate"]) for r in rows])
    e.update(aliased=sum(r["alias"] for r in rows),attempted=sum(r["audit"]["attempt"] for r in rows),
             solved=sum(r["audit"]["solved"] for r in rows),issued=sum(r["audit"]["issued"]>0 for r in rows))
    return e


def main():
    rows=[read(ROOT/p/f"case_{t['case']}/result.json") for p,d in PANELS.items() for t in read(d/"cases.json")]
    pairs={(r["panel"],r["failure"]) for r in read(MATCH/"pairs.json")}
    sub=[r for r in rows if (r["panel"],r["case"]) in pairs]
    assert len(rows)==168 and len(sub)==29
    for r in rows:
        if not r["audit"]["issued"]:assert r["candidate"]==r["native"]
    by_panel={p:stats([r for r in rows if r["panel"]==p]) for p in PANELS}
    by_arm={a:stats([r for r in rows if r["body"]==a]) for a in sorted({r["body"] for r in rows})}
    s=stats(rows);failed=stats(sub)
    save(ROOT/"summary.json",dict(overall=s,by_panel=by_panel,by_arm=by_arm,target_failures=failed))
    save(ROOT/"paired.json",rows)
    with (ROOT/"per_arm.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["arm","n","interventions","E120","guided","gains","losses","original_grasps","guided_grasps","original_collisions","guided_collisions"])
        for a,v in by_arm.items():
            k=v["success"];g=v["grasped"];c=v["collision"];w.writerow([a,v["n"],v["issued"],k["original"],k["lower"],k["added"],k["removed"],g["original"],g["lower"],c["original"],c["lower"]])
    folder=ROOT/"videos";folder.mkdir(exist_ok=True);clips=[]
    for p,d in PANELS.items():
        rr=[r for r in rows if r["panel"]==p]
        select={}
        for label,test,limit in [
          ("Recovered placement",lambda r:r["candidate"]["success"] and not r["native"]["success"],4),
          ("Lost placement",lambda r:r["native"]["success"] and not r["candidate"]["success"],4),
          ("Recovered grasp",lambda r:r["candidate"]["grasped"] and not r["native"]["grasped"],3),
          ("Failed after guidance",lambda r:r["audit"]["issued"] and not r["candidate"]["success"],1),
          ("Completed",lambda r:r["candidate"]["success"],1),("Failed",lambda r:not r["candidate"]["success"],1)]:
            for r in [v for v in rr if test(v)][:limit]:select.setdefault(r["case"],(r,label))
        for i,(r,label) in select.items():
            path=d/"online" if r["alias"] else ROOT/p/f"case_{i}";name=stem(i) if r["alias"] else f"{i}_witness_frozen_bias"
            title=f"{p} / arm {r['body']} / case {i} / {label}"
            clip=render(folder/f"{p}_{i}.mp4",title,[("Frozen E120 baseline",d/"online",stem(i)),
                       ("Model-assisted descent" if r["audit"]["issued"] else "No intervention",path,name)],
                       [("descend",48,"posture guidance check")] if r["audit"]["attempt"] else [])
            clips.append(dict(clip,caption=title,panel=p,case=i,success=r["candidate"]["success"]))
    gallery(folder,"Model-assisted guidance during descent","Simulator diagnostic. Both sides share calibration and E120 until a single descent check. Original recovery and protections apply. The right panel uses the exact robot model only when a valid guide is available. Untriggered cases reuse the exact original trajectory.",clips)
    gain=s["success"];fg=failed["grasped"]["lower"];ft=failed["success"]["lower"]
    brief=f"Exact-model joint guidance issued commands on {s['issued']}/168 placements, rescued {gain['added']} complete tasks and lost {gain['removed']} relative to E120. Of the 29 original no-grasp cases, {fg} grasped and {ft} completed."
    lines=["# E205 · Can a grasp-ready posture help a stalled descent?","",brief,"",
          "E202 verified that static, collision-free grasp-ready configurations exist for all 29 failures. E205 tests whether a limited joint-space motion toward such a pose helps the actual frozen controller. The candidate receives no future trajectory, prior outcome or successful counterpart as input. It uses exact MuJoCo geometry and a Jacobian and therefore measures what model-assisted guidance can do under the research simulator. It is a privileged diagnostic.",
          "",f"At descent command 49 the candidate can attempt one search. {s['attempted']} searches ran, {s['solved']} produced a usable pose, and {s['issued']} placements received at least one candidate command. {s['aliased']} native trajectories were exactly reused because the trigger could not fire. Any other replay without an issued command was checked for exact trace equality. All active runs reproduced the original calibration, initial estimator and complete pre-intervention trace. Original projection, recovery routing, aperture readiness and phase budgets remain in control.",
          "","| Panel | Starts | Guided | E120 completions | Candidate completions | Rescues / losses | Grasps original → candidate | Collisions original → candidate |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p,v in by_panel.items():
        k=v["success"];g=v["grasped"];c=v["collision"]
        lines.append(f"| {p} | {v['n']} | {v['issued']} | {k['original']} | {k['lower']} | {k['added']} / {k['removed']} | {g['original']} → {g['lower']} | {c['original']} → {c['lower']} |")
    passed=all(v["success"]["net"]>0 and v["collision"]["net"]<=0 for v in by_panel.values())
    lines+=["",("The diagnostic passed the predeclared net-success and collision criteria on both fitting panels. This calls for a new prospective replication and a measured-history approximation." if passed else "The diagnostic missed the predeclared net-success and collision criteria on at least one panel. Retain the original E120 and recovery as baseline."),"",
            "[Protocol](protocol.json) · [Outcomes](paired.json) · [Per-arm CSV](per_arm.csv) · [Success and failure videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    register(ROOT,"E205","Model-assisted guidance for a stalled descent",brief,["stall_pose_guidance.py","stall_pose_report.py","grasp_comparison_report.py","grasp_comparison_videos.py"])


if __name__=="__main__":main()

