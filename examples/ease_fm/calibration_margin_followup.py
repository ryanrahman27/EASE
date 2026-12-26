"""E200, a single predeclared margin ablation on the E198/E199 matched continuations."""
import csv
from pathlib import Path
import sys

import numpy as np

from prospective_calibration_panel import digest,read,save
from prospective_calibration_report import tally

ROOT=Path("outputs/ease_calibration_margin_v1")
PANELS={"E198":Path("outputs/ease_calibration_prospective_v1"),"E199":Path("outputs/ease_calibration_variants_v1")}


def prepare():
    if (ROOT/"lock.json").exists():
        for p,h in read(ROOT/"lock.json").items():assert digest(p)==h
        return
    if ROOT.exists():
        raise FileExistsError(ROOT)
    save(ROOT/"protocol.json",dict(study="E200",design="Single decision-margin ablation locked while the E198 and E199 simulations were running, before their aggregate results were inspected.",
         hypothesis="E197 often abstained on later placements. Does allowing any strictly positive estimated success gain recover additional placements?",
         handling="Keep all E198/E199 placements, frozen model coefficients and recorded continuations. Compare original margin 0.05 with strict margin zero. Use the larger of the two positive scores; exact ties favor command 3. Retain original matching, eligibility, contact screen, E120 and recovery.",
         primary="Paired full-task gains and losses versus E120 and versus the original frozen five-point rule. Report each panel separately, including all arms. Consider the lower margin supported only if it exceeds E120 and the original rule on both panels. No further cutoff search.",
         videos="Save paired state replays of up to two new rescues and regressions per panel, plus a selected-rule success and failure when present."))
    files=[ROOT/"protocol.json",*[d/"lock.json" for d in PANELS.values()],Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__)]
    save(ROOT/"lock.json",{f.as_posix():digest(f) for f in files})


def comparisons(rows):
    a=tally(rows)
    a.update(original=sum(r["original_success"] for r in rows),changed=sum(r["choice"]!=r["original_choice"] for r in rows),
             extra_wins=sum(r["chosen_success"] and not r["original_success"] for r in rows),
             extra_losses=sum(r["original_success"] and not r["chosen_success"] for r in rows))
    assert a["policy"]==a["original"]+a["extra_wins"]-a["extra_losses"]
    return a


def run():
    import prospective_calibration_videos as movie
    prepare()
    allrows=[];summary={};clips=[]
    folder=ROOT/"videos";folder.mkdir(exist_ok=True)
    for cohort,src in PANELS.items():
        rows=[]
        for r in read(src/"paired.json"):
            best=int(np.argmax(r["scores"]))
            action=("a3","a6")[best] if max(r["scores"])>0 and r["eligible"] else "baseline"
            rows.append(dict(r,cohort=cohort,original_choice=r["choice"],original_success=r["chosen_success"],
                             choice=action,chosen_success=r["success"][action]))
        summary[cohort]=dict(overall=comparisons(rows),by_arm={a:comparisons([r for r in rows if r["body"]==a]) for a in sorted({r["body"] for r in rows})})
        allrows.extend(rows)
        movie.ROOT=src
        selected={}
        for name,test,k in [
            ("New rescue at zero margin",lambda r:r["chosen_success"] and not r["original_success"],2),
            ("Lost success at zero margin",lambda r:r["original_success"] and not r["chosen_success"],2),
            ("Task completed",lambda r:r["chosen_success"],1),("Task failed",lambda r:not r["chosen_success"],1)]:
            for row in [r for r in rows if test(r)][:k]:selected.setdefault(row["case"],dict(row,category=name))
        for row in selected.values():
            clips.append(dict(cohort=cohort,**movie.render(row,folder)))
        print(cohort,summary[cohort]["overall"],flush=True)
    save(ROOT/"paired.json",allrows);save(ROOT/"summary.json",summary);save(folder/"manifest.json",clips)
    with (ROOT/"per_arm.csv").open("w",newline="",encoding="utf8") as f:
        cols="panel arm n baseline original policy gains losses changed extra_wins extra_losses".split()
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader()
        for panel,s in summary.items():
            for a,m in s["by_arm"].items():w.writerow(dict(panel=panel,arm=a,**m))
    html=['<!doctype html><meta charset="utf-8"><title>E200 calibration margin</title><style>body{max-width:900px;margin:2em auto;font:16px system-ui}video{width:100%}</style><h1>Lowering the calibration decision margin</h1><p>The marked continuation is selected by the zero-margin rule. Videos use recorded states from unchanged E198/E199 simulations.</p>']
    for c in clips:
        html.append(f'<h2>{c["cohort"]} · arm {c["body"]} · case {c["case"]}</h2><p>{c["category"]}</p><video controls preload="none" src="{c["file"]}"></video>')
        assert digest(folder/c["file"])==c["sha256"]
    (folder/"index.html").write_text("\n".join(html),encoding="utf8")
    header=["# E200 · Is the calibration rule too conservative?","",
            "This secondary analysis tests one predeclared change to the switching decision. Both positive-gain requirements use the exact same calibration scores, model, physics, eligibility screen, task controller, and matched trajectories. The zero-margin variant executes the higher-scoring analytical switch whenever it has strictly positive predicted gain. The original rule requires a gain greater than 0.05. The protocol was locked before inspecting either panel’s aggregate results.","",
            "| Panel | Starts | E120 | Original | Zero margin | Decisions changed | Extra gains / losses vs original |","|---|---:|---:|---:|---:|---:|---:|"]
    for panel,s in summary.items():
        m=s["overall"]
        header.append(f"| {panel} | {m['n']} | {m['baseline']} | {m['original']} | {m['policy']} | {m['changed']} | {m['extra_wins']} / {m['extra_losses']} |")
    supports=all(s["overall"]["policy"]>max(s["overall"]["original"],s["overall"]["baseline"]) for s in summary.values())
    verdict="The lower margin passed the predeclared completion criterion on both panels." if supports else "The lower margin did not beat both comparators on both panels. Keep the five-point rule as the experimental reference and E120 as the task baseline."
    header+=["",verdict,"","Both panels are simulated six-joint fitting-family evaluations. E198 uses thirteen additional arms already represented in the original held-arm folds. E199 uses eight new physical parameter variants and shared placements, with parent-excluded coefficients. This secondary policy comparison uses the same trajectories as those two panels. It does not add independent episodes.","",
             "[Per-arm results](per_arm.csv) · [Paired choices](paired.json) · [Protocol](protocol.json) · [Matched success and failure videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(header)+"\n",encoding="utf8")
    import shutil
    src=ROOT/"source";src.mkdir(exist_ok=True)
    for name in [Path(__file__).name,"prospective_calibration_report.py","prospective_calibration_panel.py","prospective_calibration_videos.py"]:
        shutil.copyfile(Path(__file__).parent/name,src/name)
    index=Path("outputs/ease_iteration_review_v1/studies.json");ledger=read(index)
    if ledger[-1]["experiment"]!="E200":
        assert ledger[-1]["experiment"]=="E199"
        ledger.append(dict(experiment="E200",folder=ROOT.as_posix(),report_exists=True,videos=len(clips)));save(index,ledger)
    line=" ".join(f"{p}: {s['overall']['policy']}/{s['overall']['n']} with zero margin, {s['overall']['original']} with the original rule and {s['overall']['baseline']} with E120." for p,s in summary.items())
    for f,pre in [(Path(__file__).parent/"TECHNICAL_REPORT.md","../../outputs/"),(index.parent/"WORKING_STATE.md","../")]:
        old=f.read_bytes()
        if b"## E200 " in old:continue
        entry=(header[0].replace("# E200","## E200")+"\n\n"+line+f" [Report]({pre}{ROOT.name}/report.md) · [Videos]({pre}{ROOT.name}/videos/index.html)\n").encode()
        if pre=="../":f.write_bytes(b"# Latest checkpoint: E200 complete\n\n"+entry+b"\n---\n"+old)
        else:
            with f.open("ab") as output:output.write(b"\n"+entry)
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in [ROOT/"paired.json",ROOT/"summary.json",ROOT/"per_arm.csv",ROOT/"report.md",folder/"manifest.json"]})


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else run()

