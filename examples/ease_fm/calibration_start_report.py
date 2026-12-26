"""Summarize the start-time comparator and save matched outcome videos."""
import csv
import hashlib
import shutil
from pathlib import Path

import prospective_calibration_videos as movie
from prospective_calibration_panel import digest,read,save

ROOT=Path("outputs/ease_calibration_start_v1")
PANELS={"E198":Path("outputs/ease_calibration_prospective_v1"),"E199":Path("outputs/ease_calibration_variants_v1")}


def summarize(rows):
    def count(key):return sum(r[key] for r in rows)
    wins=sum(r["start"] and not r["e120"] for r in rows)
    losses=sum(r["e120"] and not r["start"] for r in rows)
    assert count("start")==count("e120")+wins-losses
    return dict(n=len(rows),e120=count("e120"),frozen_rule=count("rule"),start=count("start"),wins=wins,losses=losses,
                new_rescues=sum(r["start"] and not(r["e120"] or r["a3"] or r["a6"]) for r in rows),
                descent_available=sum((r["a3"] or r["a6"]) and not r["e120"] for r in rows),
                start_lifted=count("start_lifted"),baseline_lifted=count("baseline_lifted"),
                start_collisions=count("start_collision"),baseline_collisions=count("baseline_collision"))


def main():
    for p,h in read(ROOT/"lock.json").items():assert digest(p)==h
    rows=[];allstats={};clips=[];folder=ROOT/"videos";folder.mkdir(exist_ok=True)
    for panel,source in PANELS.items():
        rr=[]
        for native in read(source/"paired.json"):
            i=native["case"]; alt=read(ROOT/panel/f"case_{i}/result.json")
            b=read(source/"online/trials"/f"{i}_e120_ensemble_frozen_bias.json")
            assert alt["body"]==native["body"]==b["body"] and b["success"]==native["success"]["baseline"]
            rr.append(dict(panel=panel,case=i,body=b["body"],e120=b["success"],rule=native["chosen_success"],
                           a3=native["success"]["a3"],a6=native["success"]["a6"],start=alt["success"],
                           decision=native["choice"],k3=native["k3"],k6=native["k6"],
                           start_lifted=alt["lifted"],baseline_lifted=b["lifted"],
                           start_collision=alt["collision"],baseline_collision=b["collision"]))
        rows.extend(rr)
        allstats[panel]=dict(overall=summarize(rr),by_arm={a:summarize([r for r in rr if r["body"]==a]) for a in sorted({r["body"] for r in rr})})
        selected={}
        for name,cond,k in [
          ("New rescue before approach",lambda r:r["start"] and not(r["e120"] or r["a3"] or r["a6"]),2),
          ("Start switch rescued task",lambda r:r["start"] and not r["e120"],1),
          ("Start switch lost task",lambda r:r["e120"] and not r["start"],2),
          ("Completed",lambda r:r["start"],1),("Failed",lambda r:not r["start"],1)]:
            for r in [r for r in rr if cond(r)][:k]:selected.setdefault(r["case"],(name,r))
        for i,(name,r) in selected.items():
            base=source/"online";bstem=f"{i}_e120_ensemble_frozen_bias"
            branch=r["decision"]
            route=base if branch=="baseline" else source/f"case_{i}/after_{branch[1:]}"
            rstem=bstem if branch=="baseline" else f"{i}_after_{branch[1:]}_frozen_bias"
            specs=[("baseline","E120",base,bstem),("rule","Original rule",route,rstem),
                   ("start","Switch at start",ROOT/panel/f"case_{i}",f"{i}_analytical_at_start_frozen_bias")]
            info=dict(case=i,body=r["body"],category=name,choice="start",chosen_success=r["start"],k3=r["k3"],k6=r["k6"],
                      success=dict(baseline=r["e120"],rule=r["rule"],start=r["start"]))
            clips.append(dict(panel=panel,**movie.render(info,folder,specs)))
    save(ROOT/"paired.json",rows);save(ROOT/"summary.json",allstats);save(folder/"manifest.json",clips)
    with (ROOT/"per_arm.csv").open("w",newline="",encoding="utf8") as f:
        keys=["panel","arm",*allstats["E198"]["overall"]]
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for panel,s in allstats.items():
            for a,m in s["by_arm"].items():w.writerow(dict(panel=panel,arm=a,**m))
    html=['<!doctype html><meta charset="utf-8"><title>E201 timing replays</title><style>body{max-width:900px;margin:2em auto;font:16px system-ui}video{width:100%}</style><h1>Switching immediately after calibration</h1><p>Each replay shows the same simulated placement under E120, the original calibration rule, and an immediate analytical switch.</p>']
    for c in clips:
        assert digest(folder/c["file"])==c["sha256"]
        html.append(f'<h2>{c["panel"]} · arm {c["body"]} · placement {c["case"]}</h2><p>{c["category"]}</p><video controls preload="none" src="{c["file"]}"></video>')
    (folder/"index.html").write_text("\n".join(html),encoding="utf8")
    doc=["# E201 · Switching before approach","",
      "E198 showed zero eligible analytical rescues at either descent checkpoint. E201 tests whether an intervention immediately after calibration can change that ceiling. The new branch uses the analytical estimate from the first approach command. Joint bias, E120 action pipeline, protections, calibration and bounded recovery stay frozen. This is a timing diagnostic selected after E198. It applies to every start regardless of subsequent descent eligibility.","",
      "| Panel | Starts | E120 | Original frozen rule | Switch at start | Rescues vs E120 | Losses vs E120 | Rescues unavailable at either descent time |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for panel,s in allstats.items():
        m=s["overall"]
        doc.append(f"| {panel} | {m['n']} | {m['e120']} | {m['frozen_rule']} | {m['start']} | {m['wins']} | {m['losses']} | {m['new_rescues']} |")
    doc+=["","A start-only rescue requires E120 and both eligible descent alternatives (using the original fallback) to fail while the immediate switch completes pick-and-place. Every new trial was checked against the matched baseline for identical scene XML, calibration history, initial estimator and frozen joint bias. Full traces and states are under the corresponding panel and case. The per-arm table also records lift and collision counts.","",
          "The observed rescue count measures what this additional action could make possible in hindsight. A deployable selector would need to identify those cases before approach without using any of the paired outcomes.","",
          "[Per-arm CSV](per_arm.csv) · [Paired outcomes](paired.json) · [Protocol](protocol.json) · [Videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    saved=ROOT/"source";saved.mkdir(exist_ok=True)
    for n in ("calibration_switch_at_start.py","calibration_start_report.py","prospective_calibration_panel.py","prospective_calibration_videos.py"):
        shutil.copyfile(Path(__file__).parent/n,saved/n)
    index=Path("outputs/ease_iteration_review_v1/studies.json")
    studies=read(index)
    if studies[-1]["experiment"]!="E201":
        assert studies[-1]["experiment"]=="E200"
        studies.append(dict(experiment="E201",folder=ROOT.as_posix(),report_exists=True,videos=len(clips)));save(index,studies)
    sentence=" ".join(f"On {panel} the immediate switch completed {s['overall']['start']}/{s['overall']['n']} versus {s['overall']['e120']} for E120, including {s['overall']['new_rescues']} rescues unavailable at both descent checkpoints." for panel,s in allstats.items())
    for f,pre in [(Path(__file__).parent/"TECHNICAL_REPORT.md","../../outputs/"),(index.parent/"WORKING_STATE.md","../")]:
        old=f.read_bytes()
        if b"## E201 " in old:continue
        entry=("## E201 · Switching before approach\n\n"+sentence+f" [Report]({pre}{ROOT.name}/report.md) · [Videos]({pre}{ROOT.name}/videos/index.html)\n").encode()
        if pre=="../":f.write_bytes(b"# Latest checkpoint: E201 complete\n\n"+entry+b"\n---\n"+old)
        else:
            with f.open("ab") as out:out.write(b"\n"+entry)
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in [ROOT/"report.md",ROOT/"summary.json",ROOT/"paired.json",ROOT/"per_arm.csv",folder/"manifest.json"]})
    print(sentence,flush=True)


if __name__=="__main__":main()

