"""Save each changed primary outcome and representative later-placement decisions."""
from pathlib import Path

from calibration_switch_prediction import ARCHIVES, ROOT, SOURCE, read, save
from calibration_trace_video import render


def main():
    rows=[r for r in read(ROOT/"predictions.json") if r["model"]=="calibration"]
    sources={(r["cohort"],r["case"]):r for r in read(SOURCE/"rows.json")+read(SOURCE/"fresh/analysis_rows.json")}
    selected=[]
    for r in rows:
        if r["chosen_success"]!=r["baseline"]:
            selected.append((r,"Switch rescued the task" if r["chosen_success"] else "Switch lost the task"))
    fresh=sorted((r for r in rows if r["cohort"]=="Fresh"),key=lambda r:r["case"])
    for r in fresh:
        if r["choice"]!="baseline":
            selected.append((r,"Switched on the later placement set"))
    missed=next(r for r in fresh if r["choice"]=="baseline" and not r["baseline"] and (r["a3"] or r["a6"]))
    selected.append((missed,"Kept E120; an alternative succeeded"))
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    manifest=[]
    html=['<!doctype html><meta charset="utf-8"><title>E197 calibration decisions</title><style>body{font:16px system-ui;max-width:900px;margin:32px auto}video{width:100%}</style><h1>Can calibration predict when to switch?</h1><p>Top and side views of the recorded tool and cube trajectories on matched simulated placements. The selected continuation is highlighted. Playback is accelerated. The gallery includes every rescue and regression by the calibration-only policy, every switch on the E195 placement set, and its first missed opportunity.</p>']
    for r,label in selected:
        c=r["cohort"]
        late=Path("outputs/ease_delayed_grasp_switch_v1/E187") if c=="E187" else None
        clip=render(r,label,sources[c,r["case"]],folder,archive=ARCHIVES[c],late_archive=late,cohort=c)
        manifest.append(dict(cohort=c,**clip))
        html.append(f'<h2>{c} · placement {r["case"]}</h2><p>Arm {r["arm"]} · {label}</p><video controls preload="none" src="{clip["file"]}"></video>')
        print(c,r["case"],label,flush=True)
    assert {v["success"] for v in manifest}=={False,True}
    save(folder/"manifest.json",manifest)
    (folder/"index.html").write_text("\n".join(html),encoding="utf-8")


if __name__=="__main__":
    main()

