"""E184b: a separately locked wider placement cohort on the two E184 fitting arms."""
from pathlib import Path
import inspect
import sys
import shutil
import numpy as np
from . import descent_history_switch as study
from . import descent_history_report as report
from .fresh_recovery import read,save,fingerprint

ROOT=Path("outputs/ease_descent_history_wide_v1")
BASE=ROOT/"online"


def prepare():
    ROOT.mkdir(exist_ok=False)
    (ROOT/"source").mkdir()
    for sub in ("states","trials","planning","actions","clearance"):
        (BASE/sub).mkdir(parents=True)
    prior=read(study.FIT/"cases.json")
    records=read(study.BASE/"records.json")
    rng=np.random.default_rng(18402)
    tasks=[];manifest=[]
    for body in (84000,84001):
        templates=[prior[r["case"]] for r in records if r["body"]==body]
        # Latin hypercube in XY, sampling each lateral and radial bin once per arm.
        x=.245+.210*(rng.permutation(24)+rng.random(24))/24
        y=-.16+.32*(rng.permutation(24)+rng.random(24))/24
        for t,px,py in zip(templates,x,y):
            task=dict(t)
            delta=np.subtract(t["target"],t["xy"])
            task.update(xy=[px,py],target=(np.array([px,py])+delta).tolist(),validation=False)
            manifest.append(dict(case=len(tasks),body=body))
            tasks.append(task)
    save(ROOT/"cases.json",tasks);save(BASE/"records.json",manifest)
    spec=read(study.ROOT/"protocol.json")
    spec.update(experiment="E184b",source=str(BASE),design="Second exploratory fitting-only stage after zero positives on E184. Same two arms and 24 home/transport-offset templates per body. Latin-hypercube pick X [.245,.455], Y [-.16,.16] m; fixed seed 18402. No outcome filtering, 48 new placements. Fit and evaluate the original locked model recipe within this new batch, leaving out one entire body at a time. Also evaluate the actual E184 model coefficients on this batch with the same held-body fold.")
    save(ROOT/"protocol.json",spec)
    for p in [Path(__file__),Path(study.__file__),Path(report.__file__)]:shutil.copy2(p,ROOT/"source"/p.name)
    save(ROOT/"design.json",{str(p):fingerprint(p) for p in [ROOT/"cases.json",ROOT/"protocol.json",BASE/"records.json"]})


def worker(offset):
    # Share the exact controller invocation and features with the original cohort.
    for p,h in read(ROOT/"design.json").items():assert fingerprint(p)==h
    src=inspect.getsource(study.worker)
    setup=src[:src.index('        original=read(')]
    invoke=src[src.index('            logs=[]'):src.index('            states=np.load')]
    from textwrap import dedent,indent
    body=setup+'''        folder=BASE
        switch=10**9
        count=0
        if not (BASE/"clearance"/f"{stem}.json").exists():
'''+invoke.replace('method=f"after_{count}"','method="e120_ensemble"')+'''            save(BASE/"clearance"/f"{stem}.json",logs)
'''
    scope=dict(vars(study),ROOT=ROOT,FIT=ROOT,BASE=BASE)
    exec(body,scope)
    scope["worker"](offset,4)
    # Each shard owns the same cases for online and switched simulations.
    exec(src,scope)
    scope["worker"](offset,4)


def score():
    original_models=read(study.ROOT/"models.json")["folds"]
    report.ROOT=ROOT;report.BASE=BASE
    report.evaluate()
    rows=read(ROOT/"predictions.json")
    videos=read(ROOT/"video_records.json")
    by_case={c["case"]:c for c in read(ROOT/"paired.json")}
    for r in rows:
        if not r["eligible"] or r["baseline"]["peak_mm"]<=1:continue
        case=r["case"];k=r["checkpoint"];chosen=by_case[case]["selected"]
        for m,folder,source in (("online",BASE,"e120_ensemble"),(f"after_{k}",ROOT/f"case_{case}"/f"after_{k}",f"after_{k}")):
            if any(v["case"]==case and v["method"]==m for v in videos):continue
            for sub,ext in (("states","npz"),("states","xml"),("trials","json")):
                shutil.copy2(folder/sub/f"{case}_{source}_frozen_bias.{ext}",ROOT/sub/f"{case}_{m}_frozen_bias.{ext}")
            videos.append(dict(case=case,method=m,mode="frozen_bias",gate_selected=(chosen is None if m=="online" else chosen==k)))
    save(ROOT/"video_records.json",videos)
    selected=[]
    for case in sorted({r["case"] for r in rows}):
        rr=sorted((r for r in rows if r["case"]==case),key=lambda r:r["checkpoint"])
        result=dict(case=case,selected=None,outcome=rr[0]["baseline"])
        for r in rr:
            if not r["eligible"]:continue
            model=next(m for m in original_models if m["held_body"]==r["body"] and m["checkpoint"]==r["checkpoint"])
            x=(np.array(r["x"])-model["mean"])/model["scale"]
            score=(x@np.array(model["coefficients"])+model["intercept"])[0]
            if score>.10:
                result.update(selected=r["checkpoint"],outcome=r["switched"],before_motion=r["pre_peak_mm"]<=1e-6)
                break
        selected.append(result)
    save(ROOT/"original_model_transfer.json",selected)
    s=read(ROOT/"summary.json")
    o=[r["outcome"] for r in selected]
    s["original_gate_transfer"]=dict(switches=sum(r["selected"] is not None for r in selected),
        success=sum(x["success"] for x in o),collisions=sum(x["collision"] for x in o),preserved_success=sum(map(report.preserved,o)))
    save(ROOT/"summary.json",s)
    p=ROOT/"report.md";text=p.read_text(encoding="utf8").replace("# E184 |","# E184b |")
    d=s["original_gate_transfer"]
    intro=f"These are 48 additional, unfiltered fitting placements on the same two arms, selected prospectively after the initial fitting batch had zero positive examples. The table below evaluates the original training recipe refit with each wide-placement body excluded. Applying the original E184 coefficients directly (also excluding the evaluation body) gave {d['switches']} switches, {d['success']}/48 successes, {d['collisions']} collision episodes and {d['preserved_success']} successful placements with ≤1 mm pre-close drift.\n\n"
    p.write_text(text.replace("Frozen E120 starts",intro+"Frozen E120 starts",1),encoding="utf8")
    print(d)


def finish():
    videos=read(ROOT/"videos/manifest.json")["videos"]
    assert len(videos)==len(read(ROOT/"video_records.json"))
    for v in videos:assert v["all_saved_states_match_trace"] and fingerprint(ROOT/"videos"/v["file"])==v["sha256"]
    for p,h in {**read(ROOT/"design.json"),**read(ROOT/"protocol.json")["weights"]}.items():
        assert fingerprint(p)==h
    s=read(ROOT/"summary.json");base=s["online"];gate=s["history_gate"];d=s["decisions"]
    section=f"\n## E184b wider fitting placements\n\nThe initial E184 baseline preserved the cube and succeeded on all 48 fitting cases, leaving zero possible improvements. On 48 additional placements on the same two bodies, the online baseline completed {base['success']} tasks, with {base['preserved_success']} preserved successes. The cross-body history rule made {d['switches']} switches, completed {gate['success']} tasks, and had {gate['preserved_success']} preserved successes. Among its switches {d['helpful']} helped and {d['harmful']} hurt the prespecified score. Full paired outcomes and video gallery: `{ROOT}`.\n"
    review=Path("outputs/ease_iteration_review_v1")
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),review/"report.md"):
        if "## E184b wider fitting" not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write(section)
    p=review/"WORKING_STATE.md";old=p.read_text(encoding="utf8")
    if not old.startswith("# Latest checkpoint: E184b"):p.write_text("# Latest checkpoint: E184b complete\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(review/"studies.json")
    if not any(x["experiment"]=="E184b" for x in studies):
        studies.append(dict(experiment="E184b",folder=str(ROOT),report_exists=True,videos=len(videos)));save(review/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,new_online=48,matched_switch_episodes=d["eligible_continuations"],videos=len(videos),fresh_bodies_tested=False))
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)
    save(ROOT/"artifact_hashes.json",{str(p.relative_to(ROOT)):fingerprint(p) for p in ROOT.rglob("*") if p.is_file() and p.name!="artifact_hashes.json"})


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    elif sys.argv[1]=="finish":finish()
    else:worker(int(sys.argv[1]))
