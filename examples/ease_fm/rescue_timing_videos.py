"""Save the three frozen continuations for every timing-exclusive rescue."""
from concurrent.futures import ProcessPoolExecutor
import sys
from unittest.mock import patch

from . import delayed_grasp_videos as replay
from .rescue_timing import ROOT,read,save,digest


def render(event):
    with patch.object(replay,"ROOT",ROOT),patch.dict(replay.ARCHIVES,{"Fresh":ROOT/"fresh"}):
        return replay.render(event)


def main():
    fresh=len(sys.argv)>1 and sys.argv[1]=="fresh"
    events=read((ROOT/"fresh" if fresh else ROOT)/"exclusive_rescues.json")
    with ProcessPoolExecutor(max_workers=3) as pool:
        manifest=list(pool.map(render,events))
    folder=ROOT/"videos"
    if fresh:manifest=[v for v in read(folder/"manifest.json") if v["cohort"]!="Fresh"]+manifest
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E195 · Rescue timing</title><style>body{font:16px/1.5 system-ui;background:#142127;color:#eff5f2;max-width:1060px;margin:32px auto;padding:0 16px}video{width:100%}figure{margin:20px 0 36px}a{color:#a7e0cd}summary{cursor:pointer}</style><h1>Which placements need an early switch?</h1><p>Each clip shows E120 throughout, an analytical switch after three descent commands, and a switch after six, in that order. Only one switch time rescues the placement. The archived cohorts show the full gripper model prediction. Fresh placements show the locked horizontal-gap rule.</p><p><a href="../report.md">Experiment report</a></p>']
    for c in dict.fromkeys(v["cohort"] for v in manifest):
        for group,label in (("early_only","Rescue lost by waiting"),("late_only","Rescue gained by waiting")):
            items=[v for v in manifest if v["cohort"]==c and v["timing"]==group]
            html.append(f'<details open><summary><strong>{c} · {label} ({len(items)})</strong></summary>')
            for v in items:
                assert v["displayed_states_verified"] and digest(folder/v["file"])==v["sha256"]
                result="correct" if v["correct"] else "incorrect"
                signal=f'gap {v["features"]["gap_xy"]:.1f} mm, cutoff {v["gap_cut_mm"]:.1f} mm' if c=="Fresh" else f'early score {v["scores"]["gripper"]:.2f}'
                html.append(f'<figure><figcaption>Arm {v["body"]} · placement {v["case"]} · predicted {v["picked"]} ({result}) · {signal}</figcaption><video controls preload="none" poster="{v["file"][:-4]}.jpg" src="{v["file"]}"></video></figure>')
            html.append("</details>")
    (folder/"index.html").write_text("\n".join(html)+"</html>",encoding="utf8")
    save(folder/"manifest.json",manifest)


if __name__=="__main__":main()
