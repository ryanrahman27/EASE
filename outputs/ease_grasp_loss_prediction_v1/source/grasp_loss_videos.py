"""Render verified paired grasp outcomes for E193."""
from concurrent.futures import ProcessPoolExecutor
from .grasp_loss_prediction import ROOT, previous, read, save, digest
from .candidate_action_videos import render


def clip(row):
    cohort,i=row["cohort"],row["case"]
    name=f"{cohort}_{i}"
    warning="retain E120" if row["risk"]>=row["threshold"] else "switch"
    render(dict(case=i,baseline=row["baseline"],policies={"after_3":{"outcome":row["switched"]}}),
        replay_base=previous.ARCHIVES[cohort],output_folder=ROOT/"videos",file_stem=name,
        title=f"{cohort} case {i}  |  Grasp-loss prediction: {warning}")
    return name


def main():
    folder=ROOT/"videos"; selection=read(ROOT/"video_selection.json")
    with ProcessPoolExecutor(max_workers=3) as pool:
        names=list(pool.map(clip,selection))
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E193 · Predicting grasp loss</title><style>body{max-width:1080px;margin:36px auto;padding:0 18px;font:16px/1.5 system-ui;background:#152026;color:#eef3f3}a{color:#99ddcf}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:24px}figure{margin:0}video{width:100%}</style><h1>When switching costs a grasp</h1><p>Each pair shares its first three descent commands. E120 continues on the left. On the right, control switches to the analytical estimator. A warning predicts that E120 will finish pick-and-place and switching will fail to lift the cube. Each video shows both executed alternatives.</p><p><a href="../report.md">Technical report</a></p>']
    manifest=[]
    def outcome(branch):
        if branch["success"]:return "placed"
        if branch["lifted"]:return "lifted, task failed"
        return "touched with both pads, no lift" if branch["grasped"] else "no two-pad grasp"
    for cohort in previous.ARCHIVES:
        html.append(f"<h2>{cohort} fitting placements</h2><section>")
        for name,r in zip(names,selection):
            if r["cohort"]!=cohort:continue
            m=read(folder/f"{name}.json")
            assert m["shown_states_verified"] and digest(folder/m["file"])==m["sha256"]
            assert m["online"]==r["baseline"] and m["switched"]==r["switched"]
            manifest.append(r|m)
            html.append(f'<figure><figcaption><b>Case {r["case"]} · {", ".join(r["tags"])}</b><br>E120 {outcome(r["baseline"])} · switch {outcome(r["switched"])}.</figcaption><video controls preload="none" poster="{name}.jpg" src="{name}.mp4"></video></figure>')
        html.append("</section>")
    assert {r[k]["success"] for r in manifest for k in ("online","switched")}=={False,True}
    (folder/"index.html").write_text("\n".join(html)+"</html>",encoding="utf8")
    save(folder/"manifest.json",manifest)


if __name__=="__main__":
    main()
