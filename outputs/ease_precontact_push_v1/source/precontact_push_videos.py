"""Verified side-by-side E192 prediction examples and task outcomes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

from . import candidate_action_videos as replays
from .precontact_push import ROOT,ARCHIVES,read,save,digest


def render(r):
    cohort,i=r["cohort"],r["case"]
    name=f"{cohort}_{i}"
    flag="warning" if r["risk"]>=r["threshold"] else "low risk"
    replays.render(dict(case=i,baseline=r["baseline"],policies={"after_3":{"outcome":r["switched"]}}),
        replay_base=ARCHIVES[cohort],output_folder=ROOT/"videos",file_stem=name,
        title=f"{cohort} placement {i}  |  {flag} ({r['risk']:.2f})")
    return name


def main():
    clips=read(ROOT/"video_selection.json"); folder=ROOT/"videos"
    with ProcessPoolExecutor(max_workers=3) as pool:
        names=list(pool.map(render,clips))
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>E192 · Pre-contact push predictions</title><style>body{max-width:1100px;margin:32px auto;padding:0 20px;background:#152026;color:#eef3f2;font:16px/1.5 system-ui}a{color:#9ae2d5}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:22px}figure{margin:0}video{width:100%}figcaption{min-height:4em}</style><h1>Predicting cube pushes before contact</h1><p>Every pair shares the same approach. Online E120 is on the left. On the right, the controller switches to the analytical estimator after three descent commands. The warning uses only gripper measurements available at that decision. A push means more than 1 mm of cube displacement before closing.</p><a href="../report.md">Technical report</a>']
    manifest=[]
    for cohort in ARCHIVES:
        html.append(f"<h2>{cohort} fitting placements</h2><section>")
        for name,r in zip(names,clips):
            if r["cohort"]!=cohort:continue
            m=read(folder/f"{name}.json")
            assert m["shown_states_verified"] and digest(folder/m["file"])==m["sha256"]
            assert r["switched"]==m["switched"] and r["baseline"]==m["online"]
            manifest.append(r|m)
            outcomes=["success" if r[k]["success"] else "failure" for k in ("baseline","switched")]
            html.append(f'<figure><figcaption><b>Placement {r["case"]} · {", ".join(r["tags"])}</b><br>E120 {outcomes[0]} · switch {outcomes[1]} · switched cube drift {r["switched"]["peak_mm"]:.1f} mm</figcaption><video controls preload="none" poster="{name}.jpg" src="{m["file"]}"></video></figure>')
        html.append("</section>")
    assert {r[k]["success"] for r in manifest for k in ("online","switched")}=={True,False}
    (folder/"index.html").write_text("\n".join(html)+"</html>",encoding="utf8")
    save(folder/"manifest.json",manifest)
    shutil.copy2(replays.__file__,ROOT/"source"/Path(replays.__file__).name)


if __name__=="__main__":
    main()
