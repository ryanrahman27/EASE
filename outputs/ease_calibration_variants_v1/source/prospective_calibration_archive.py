"""Verify, write up and register complete E198/E199 runs; invoke in experiment order."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from prospective_calibration_panel import SOURCE, digest, read, save


def archive(root):
    study=read(root/"protocol.json")["study"]
    s=read(root/"summary.json"); total=s["overall"]; arms=s["by_arm"]; blocks=s["blocks"]
    rows=read(root/"paired.json"); cases=read(root/"cases.json"); clips=read(root/"videos/manifest.json")
    n=total["n"]; assert len(rows)==len(cases)==n
    assert all(digest(root/"videos"/c["file"])==c["sha256"] for c in clips)
    assert {(c["body"],c["success"]) for c in clips}=={(r["body"],r["chosen_success"]) for r in rows}
    assert all(digest(path)==h for path,h in read(root/"lock.json").items())
    assert sum(r["net"] for r in arms.values())==total["net"]
    raw_switch=sum(r["raw_choice"]!="baseline" for r in rows)
    switched=sum(r["choice"]!="baseline" for r in rows)
    # Check that stored calibration alone reproduces all decisions from the saved fold.
    from prospective_calibration_panel import choose
    cols=read(root/"protocol.json")["features"]; rules=read(root/"folds.json")
    early_screen_disagreements=[]
    for r in rows:
        i=r["case"];t=read(root/"online/trials"/f"{i}_e120_ensemble_frozen_bias.json")
        pick,score=choose(t["calibration"],rules[str(r["body"])],cols)
        assert pick==r["raw_choice"] and t["success"]==r["success"]["baseline"]
        np.testing.assert_allclose(score,r["scores"],rtol=0,atol=1e-12)
        trace=t["trace"]
        k=r["k3"]
        early_ready=(k is not None and k<len(trace) and all(x["phase"]=="descend" for x in trace[k-3:k+1])
                     and not any(x["pads"] or any("cube" in pair for pair in x["bad"]) for x in trace[:k]))
        if pick=="a3" and early_ready and r["choice"]!="a3":
            early_screen_disagreements.append(i)
    save(root/"eligibility_audit.json",dict(early_choices_changed_by_common_six_command_screen=early_screen_disagreements))
    design=read(root/"protocol.json")["design"]
    line=(f"The frozen calibration rule completed {total['policy']}/{n} tasks versus {total['baseline']}/{n} for E120. "
          f"It rescued {total['gains']} E120 failures and lost {total['losses']} E120 successes. "
          f"Arm-level paired improvements and regressions occurred on {s['positive_arms']} and {s['negative_arms']} arms respectively.")
    blockdiff=[b["net"] for b in blocks]
    texte=[f"# {study} · Prospective calibration-based switching", "",line,"",design,"",
           "## Paired full-task completion","",
           "| Block | Placements | Eligible | E120 | Always switch at 3 | Always switch at 6 | Frozen rule | Rescues | Losses |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,b in zip(["First","Second","Total"],[*blocks,total]):
        texte.append(f"| {name} | {b['n']} | {b['eligible']} | {b['baseline']} | {b['a3']} | {b['a6']} | {b['policy']} | {b['gains']} | {b['losses']} |")
    texte+=["",f"The rule proposed {raw_switch} switches and executed {switched}. The predeclared eligibility screen retained {total['eligible']}/{n} starts. Ineligible branches keep E120 for scoring. "
             f"The common six-command availability screen changed {len(early_screen_disagreements)} early decisions relative to checking only the information available at command three. "
             f"Among E120 failures, {total['available']} placements could be rescued by at least one eligible switch in hindsight. Both fixed-switch comparators use the same eligibility screen.",
             "", "## Per-arm outcomes","",
             "| Arm | Axis family | Eligible / starts | E120 | At 3 | At 6 | Rule | Rescues | Losses |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,b in arms.items():
        family=next(t["arm"]["family"] for t in cases if t["arm"]["seed"]==int(arm))
        texte.append(f"| {arm} | {family} | {b['eligible']}/{b['n']} | {b['baseline']} | {b['a3']} | {b['a6']} | {b['policy']} | {b['gains']} | {b['losses']} |")
    lo,hi=s["body_bootstrap_difference_pp"]
    texte+=["","## Interpretation","",
        f"The paired differences in the two fixed blocks were {blockdiff[0]:+d} and {blockdiff[1]:+d} completions. "
        f"With equal numbers of starts per arm the overall difference was {100*total['net']/n:+.2f} percentage points. "
        f"The descriptive 95% percentile interval resampling whole arms was [{lo:+.2f}, {hi:+.2f}] points. "
        "This interval describes variation across the sampled arms and does not account for all uncertainty within each arm. A zero-width interval can occur if all sampled arms have the same observed difference.",
        "", "The frozen rule predicts the paired benefit of each analytical switch from 31 measured calibration displacements. Its coefficients, scaling and 0.05 margin were fixed before simulation. "
        "Task progress, object pose and final outcomes do not enter its scores. E120, its weights, recovery and interaction budget are identical across matched branches. "
        "Every eligible switched branch was checked for identical calibration, simulated states and task traces through the intervention. No outcome-based replacement or early stopping was used.",
        "", "E198 uses original arm-excluded fits on additional fitting bodies. E199 evaluates new parameter variants in the same four axis families using each design parent's saved arm-excluded model. Neither panel tests new axis families or physical robots.",
        "",f"Native Windows Python ran MuJoCo 3.8.0 with the CUDA E120 ensemble. The {len(clips)} replay videos use the recorded simulator states, validate displayed tool and object positions against the traces, and include each observed selected-policy success/failure category per arm.",
        "", "[Per-arm CSV](per_arm.csv) · [Summary](summary.json) · [Paired outcomes](paired.json) · [Locked placements](cases.json) · [Protocol](protocol.json) · [Lock checksums](lock.json) · [Success and failure videos](videos/index.html)"]
    (root/"report.md").write_text("\n".join(texte)+"\n",encoding="utf8")
    (root/"source").mkdir(exist_ok=True)
    scripts=["prospective_calibration_panel.py","prospective_calibration_report.py","prospective_calibration_videos.py","prospective_calibration_archive.py"]
    if study=="E199":scripts.append("prospective_calibration_variants.py")
    for name in scripts:shutil.copyfile(SOURCE/name,root/"source"/name)
    index=Path("outputs/ease_iteration_review_v1/studies.json")
    ledger=read(index)
    if study not in [x["experiment"] for x in ledger]:
        assert ledger[-1]["experiment"]==("E197" if study=="E198" else "E198")
        ledger.append(dict(experiment=study,folder=root.as_posix(),report_exists=True,videos=len(clips)))
        save(index,ledger)
    for path,pre in ((SOURCE/"TECHNICAL_REPORT.md","../../outputs/"),(index.parent/"WORKING_STATE.md","../")):
        old=path.read_bytes()
        title=f"## {study} · Prospective calibration-based switching"
        if title.encode() in old:continue
        entry=(title+"\n\n"+line+f" [Report]({pre}{root.name}/report.md) · [Videos]({pre}{root.name}/videos/index.html)\n").encode()
        if pre=="../":path.write_bytes(f"# Latest checkpoint: {study} complete\n\n".encode()+entry+b"\n---\n"+old)
        else:
            with path.open("ab") as f:f.write(b"\n"+entry)
    save(root/"result_hashes.json",{f.relative_to(root).as_posix():digest(f) for f in sorted(root.glob("*"))
          if f.is_file() and f.suffix in (".json",".md",".csv") and f.name!="result_hashes.json"}|
          {"videos/manifest.json":digest(root/"videos/manifest.json")})
    print(study,line,flush=True)


if __name__=="__main__":
    archive(Path(sys.argv[1]))

