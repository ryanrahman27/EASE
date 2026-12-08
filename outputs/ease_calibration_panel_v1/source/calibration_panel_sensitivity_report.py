"""Report the E190 historical-seed check separately from the locked main cohort."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

from . import calibration_panel_followup as followup
from . import calibration_panel_report as main
from .calibration_panel import SWAPS
from .contact_reversal import read, save, digest

ROOT=followup.ROOT


def evaluate():
    out=[];cs=[];selected=set()
    for case in followup.CASES:
        for seed in (case,followup.FRESH):
            assert read(ROOT/f"verified_p{case}_s{seed}.json")["both_trajectories_exact"]
            group={s:read(followup.folder(case,seed,s)/"audit.json") for s in SWAPS}
            ref=group["native"];d=ref["donor"];dr=read(followup.folder(case,d,"native")/"audit.json")
            assert d==(followup.FRESH if seed==case else case)
            for k,r in group.items():
                assert r["physical_state"]==ref["physical_state"] and r["calibration"]["native_records"]==ref["calibration"]["native_records"]
                assert dr["calibration"]["native"]==r["calibration"]["donor"] and dr["calibration"]["native_records"]==r["calibration"]["donor_records"]
                for comp in ("gram","cross","bias","history"):
                    foreign=(comp=="bias" and k in ("bias","both")) or (comp in ("gram","cross") and k in ("motion","both"))
                    assert r["calibration"]["initial"][comp]==(dr if foreign else ref)["calibration"]["initial"][comp]
            c=main.contrast(group);cs.append(c);out.extend(group.values())
            if seed==case and ref["eligible"]:selected.add((case,seed,"native"))
            if c["strict"]:
                selected.update((case,seed,k) for k,r in group.items() if r["eligible"])
            else:
                changed=next((k for k in ("both","motion","bias") if main.winner(group[k])!=main.winner(ref) and group[k]["eligible"]),None)
                if changed:selected.add((case,seed,changed))
    original=[c for c in cs if c["seed"]==c["case"]]
    s=dict(all=main.summarize(cs),known=main.summarize(original),fresh=main.summarize([c for c in cs if c not in original]),
           reciprocal=sum(all(c["strict"] for c in cs if c["case"]==i) for i in followup.CASES),
           paired_conditions=len(out),eligible=sum(r["eligible"] for r in out))
    save(ROOT/"outcomes.json",out);save(ROOT/"comparisons.json",cs);save(ROOT/"summary.json",s)
    save(ROOT/"video_selection.json",sorted(selected))
    z=s["all"]
    lines=["# E190 supplement | Restoring a known sole winner on each fitting arm","",
           f"The combined swap reproduced the strict case-142 reversal in {s['known']['strict']}/4 known-disagreement native starts. Across both physical starts, {z['strict']}/{z['n']} directions met the criterion and {s['reciprocal']}/4 placement/seed pairs reproduced it reciprocally.","",
           "This panel was added after observing many native ties in the main cohort. It deliberately uses the original E185 calibration ID at one placement on each arm, selected for an archived E120-only or switch-only success. Each is paired with calibration ID 1902. Both physical starts undergo all four interventions. The 1902 native branches are independently reproduced main-panel trajectories; the historical native branches independently reproduce the corresponding E185 archives. All eight control pairs matched the archived task traces, controller logs, and every simulator state exactly. This supplementary estimate is conditional on the historical selection and is reported separately.","",
           "| Arm | Placement | Physical ID | Donor ID | Native | Motion | Bias | Both | Strict reversal |","|---|---:|---:|---:|---|---|---|---|---|"]
    for c in cs:lines.append(f"| {c['body']} | {c['case']} | {c['seed']} | {c['donor']} | "+" | ".join(c["winners"][k] for k in SWAPS)+f" | {'Yes' if c['strict'] else 'No'} |")
    for c in (r for r in cs if r["strict"]):
        lines+=["",f"## Placement {c['case']} with physical calibration {c['seed']}","",
                f"Donor calibration {c['donor']} supplies each exchanged component. Every row starts with identical physical state and raw probe history. Drift measures peak lateral cube movement before closing.","",
                "| Exchanged | Completed placement | Cube drift, E120 / switch (mm) | First pad contact, E120 / switch | Recovery route, E120 / switch |","|---|---|---:|---|---|"]
        for k in SWAPS:
            r=read(followup.folder(c["case"],c["seed"],k)/"audit.json");e,a=(r["task_details"][m] for m in main.METHODS)
            lines.append(f"| {k} | {main.winner(r)} | {r['E120']['peak_mm']:.2f} / {r['switch']['peak_mm']:.2f} | {e['first_contact_phase']} / {a['first_contact_phase']} | {e['recovery_used']} / {a['recovery_used']} |")
    lines+=["",f"The within-start factorial contrast on binary task completion was nonzero for E120 at {z['nonadditive']['E120']}/8 starts and for the analytical-switch branch at {z['nonadditive']['switch']}/8 starts. A nonzero contrast can arise from success changing to a tie and does not require the two controllers to exchange wins.","",
            "[New component outcomes](outcomes.json) · [Paired videos](videos/index.html) · [Primary experiment](../report.md)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (ROOT/"videos").mkdir(exist_ok=True)
    print(s,flush=True)


def render(args):
    i,s,k=args;f=followup.folder(i,s,k);r=read(f/"audit.json")
    main.videos.render(dict(case=i,baseline=r["E120"],policies={"after_3":{"outcome":r["switch"]}}),
        replay_base=f,output_folder=ROOT/"videos",file_stem=f.name,title=f"Placement {i} · Cal {s} · {k}")


def child(args):
    subprocess.run([sys.executable,"-m",__spec__.name,"one",*map(str,args)],check=True)


def finish():
    html=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Historical calibration checks</title><style>body{font:16px/1.5 system-ui;background:#142027;color:#eff4ef;max-width:1080px;margin:2rem auto;padding:0 1rem}video{width:min(100%,820px)}a{color:#b4dfd5}</style><h1>Historical calibration checks</h1><p>E120 is on the left, the analytical switch on the right.</p><a href="../report.md">Technical report</a>']
    clips=[]
    for i,s,k in read(ROOT/"video_selection.json"):
        f=followup.folder(i,s,k);r=read(f/"audit.json");v=read(ROOT/"videos"/(f.name+".json"))
        assert v["shown_states_verified"] and digest(ROOT/"videos"/v["file"])==v["sha256"]
        assert v["online"]==r["E120"] and v["switched"]==r["switch"]
        clips.append(v|dict(physical=s,swap=k,donor=r["donor"]))
        html.append(f'<h2>Placement {i} · calibration {s} · {k}</h2><p>{main.winner(r)}</p><video controls preload="none" poster="{f.name}.jpg" src="{v["file"]}"></video>')
    save(ROOT/"videos/manifest.json",clips);(ROOT/"videos/index.html").write_text("\n".join(html),encoding="utf8")
    s=read(ROOT/"summary.json")
    for f,h in read(ROOT/"lock.json").items():assert digest(Path(f))==h
    save(ROOT/"status.json",dict(complete=True,paired_conditions=s["paired_conditions"],rollouts=s["paired_conditions"]+s["eligible"],videos=len(clips)))
    for f in (__file__,followup.__file__):shutil.copy2(f,main.ROOT/"source"/Path(f).name)
    files=[*ROOT.glob("*.*"),*(ROOT/"videos").glob("*"),*(ROOT/"runs").glob("*/audit.json")]
    save(ROOT/"result_hashes.json",{str(p.relative_to(ROOT)):digest(p) for p in files if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    if sys.argv[1]=="evaluate":evaluate()
    elif sys.argv[1]=="videos":
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(child,read(ROOT/"video_selection.json")))
    elif sys.argv[1]=="one":render((int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]))
    else:finish()
