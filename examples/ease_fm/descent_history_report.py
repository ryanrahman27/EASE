"""E184 out-of-body predictions and deterministic policy replay."""
from pathlib import Path
import sys
import shutil
import numpy as np
from .descent_history_switch import ROOT,FIT,BASE,FEATURES,CHECKS,read,save,fingerprint


def preserved(o):
    return bool(o["success"] and o["peak_mm"]<=1)


def utility(o):
    return 2*int(o["success"])-int(o["collision"])+int(preserved(o))


def auc(labels,scores):
    pos=np.array(scores)[np.array(labels,dtype=bool)]
    neg=np.array(scores)[~np.array(labels,dtype=bool)]
    if len(pos)*len(neg)==0:return None
    return float(np.mean((pos[:,None]>neg)+0.5*(pos[:,None]==neg)))


def predict(training,testing):
    x=np.array([r["x"] for r in training])
    y=np.array([[utility(r["switched"])-utility(r["baseline"]),int(r["baseline"]["peak_mm"]>1)] for r in training])
    mean=x.mean(0);scale=x.std(0)
    scale[scale<1e-10]=1.
    z=(x-mean)/scale
    coef=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    for r in testing:
        gain,risk=((np.array(r["x"])-mean)/scale)@coef+y.mean(0)
        r.update(predicted_gain=float(gain),risk_score=float(risk))
    return dict(n=len(x),mean=mean.tolist(),scale=scale.tolist(),intercept=y.mean(0).tolist(),coefficients=coef.tolist())


def evaluate():
    rows=[read(p) for p in sorted(ROOT.glob("case_*/after_*/result.json"))]
    assert len(rows)==96 and len({(r["case"],r["checkpoint"]) for r in rows})==96
    bodies=sorted({r["body"] for r in rows})
    fits=[];ranking=[]
    for body in bodies:
        for k in CHECKS:
            rr=[r for r in rows if r["checkpoint"]==k and r["eligible"]]
            train=[r for r in rr if r["body"]!=body]
            test=[r for r in rr if r["body"]==body]
            fit=predict(train,test)
            fits.append(dict(held_body=body,checkpoint=k,training_bodies=sorted({r['body'] for r in train}),**fit))
            for name,subset in (("all",test),("before_motion",[r for r in test if r["pre_peak_mm"]<=1e-6])):
                positive=[utility(r["switched"])>utility(r["baseline"]) for r in subset]
                push=[r["baseline"]["peak_mm"]>1 for r in subset]
                ranking.append(dict(held_body=body,checkpoint=k,subset=name,n=len(subset),useful=sum(positive),push=sum(push),
                     gain_auc=auc(positive,[r["predicted_gain"] for r in subset]),risk_auc=auc(push,[r["risk_score"] for r in subset])))
    save(ROOT/"models.json",dict(features=FEATURES,folds=fits))
    save(ROOT/"rankings.json",ranking)
    save(ROOT/"predictions.json",rows)
    cases=[];outcomes={}
    for case in sorted({r["case"] for r in rows}):
        rr=sorted([r for r in rows if r["case"]==case],key=lambda r:r["checkpoint"])
        base=rr[0]["baseline"];methods={"online":base}
        available=[r for r in rr if r["eligible"]]
        chosen=next((r for r in available if r["predicted_gain"]>.10),None)
        for r in rr:methods[f"always_{r['checkpoint']}"]=r.get("switched",base)
        methods["history_gate"]=chosen["switched"] if chosen else base
        methods["hindsight"]=max([base]+[r["switched"] for r in available],key=utility)
        for method,o in methods.items():outcomes.setdefault(method,[]).append(o)
        cases.append(dict(case=case,body=rr[0]["body"],selected=chosen["checkpoint"] if chosen else None,
            selected_pre_peak_mm=chosen["pre_peak_mm"] if chosen else None,
            beneficial=[r["checkpoint"] for r in available if utility(r["switched"])>utility(base)],
            harmful=[r["checkpoint"] for r in available if utility(r["switched"])<utility(base)],outcomes=methods))
    summary={m:dict(success=sum(o["success"] for o in group),collisions=sum(o["collision"] for o in group),
             peak_le_1mm=sum(o["peak_mm"]<=1 for o in group),preserved_success=sum(preserved(o) for o in group),
             utility=sum(map(utility,group))) for m,group in outcomes.items()}
    selected=[r for r in cases if r["selected"] is not None]
    summary["decisions"]=dict(switches=len(selected),before_motion=sum(r["selected_pre_peak_mm"]<=1e-6 for r in selected),
        helpful=sum(r["selected"] in r["beneficial"] for r in selected),harmful=sum(r["selected"] in r["harmful"] for r in selected),
        cases_with_opportunity=sum(bool(r["beneficial"]) for r in cases),
        eligible_continuations=sum(r["eligible"] for r in rows),pre_motion_continuations=sum(r["eligible"] and r["pre_peak_mm"]<=1e-6 for r in rows))
    save(ROOT/"paired.json",cases);save(ROOT/"summary.json",summary)
    lines=["# E184 | Early descent history as a switch signal","","Frozen E120 starts each episode. At two fixed points after 3 and 6 completed descent commands, the policy can switch permanently to analytical estimation. All candidates use the E180 bounded alignment recovery, calibrated bias, clearance protections and interaction caps. There are 24 fitting placements on each of two six-joint bodies.","",
           "At each checkpoint the model uses only completed joint and tool transitions: position prediction RMSE for E120 and analytical, RMS disagreement of their predictions, cumulative lateral tool travel, net downward travel, and RMS joint displacement. All features are available before the switched action. Object pose, contact, body identifier and placement identifier are excluded from these models. The controller retains its original privileged protections.","",
           "Each held-body prediction uses a separate ridge model trained on the other body at that checkpoint. The paired score rewards task success (2 points) and successful placement with ≤1 mm peak pre-close horizontal cube drift (1 point), and subtracts one point for a collision episode. A predicted gain above 0.10 triggers the first switch. Each chosen policy path is scored from its full recorded branch or its archived E180 stay-online trajectory. Calibration, physical states and task traces match exactly up to each intervention. Peak drift is measured at 40 ms endpoints.","",
           "| Policy | Task successes / 48 | Collision episodes | Successful placements with ≤1 mm drift | Total score |","|---|---:|---:|---:|---:|"]
    for m in outcomes:
        s=summary[m]
        lines.append(f"| {m} | {s['success']} | {s['collisions']} | {s['preserved_success']} | {s['utility']} |")
    d=summary["decisions"]
    lines.extend(["",f"The held-body gate selected {len(selected)} switches, {d['before_motion']} before detectable cube motion (peak pre-decision drift ≤0.000001 mm). Among the selected switches, {d['helpful']} increased the paired score, {d['harmful']} decreased it and {len(selected)-d['helpful']-d['harmful']} tied. Across the full 48 placements, {d['cases_with_opportunity']} offered a positive-score switch at either checkpoint. The hindsight row uses the observed outcomes to select a branch and measures this ceiling.","",
        "## Before-motion ranking by held body","","AUROC measures how often the model ranks a positive case above a negative case on the same body. A dash means that one class was absent. The push-risk target is baseline peak drift >1 mm. The gain target is a strictly better paired score after switching.","",
        "| Body | Descent commands | Before-motion decisions | Baseline pushes | Risk AUROC | Beneficial switches | Gain AUROC |","|---|---:|---:|---:|---:|---:|---:|"])
    fmt=lambda x:"—" if x is None else f"{x:.2f}"
    for r in ranking:
        if r["subset"]=="before_motion":
            lines.append(f"| {r['held_body']} | {r['checkpoint']} | {r['n']} | {r['push']} | {fmt(r['risk_auc'])} | {r['useful']} | {fmt(r['gain_auc'])} |")
    lines+=["","With two fitting bodies the folds test transfer in two directions. Repeated placements share morphology. Positive and negative counts determine which ranking comparisons can be interpreted. The fresh-body cases motivating the experiment did not enter the fits, thresholds or scoring.","","[Paired results](paired.json) · [Held-body predictions](predictions.json) · [Verified video gallery](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    # Select actual stay/switch pairs for every available outcome type and each
    # distinct selected-gate outcome. Show cases with opposing choices first.
    representatives={}
    for r in sorted((r for r in rows if r["eligible"]),key=lambda r:(r["case"],r["checkpoint"])):
        c=next(c for c in cases if c["case"]==r["case"])
        key=(c["selected"]==r["checkpoint"],r["switched"]["success"],r["switched"]["collision"],int(np.sign(utility(r["switched"])-utility(r["baseline"]))))
        representatives.setdefault(key,r)
    for f in ("states","trials"):(ROOT/f).mkdir(exist_ok=True)
    videos={}
    for r in representatives.values():
        case=r["case"];k=r["checkpoint"]
        c=next(c for c in cases if c["case"]==case)
        for m,path,src in (("online",BASE,"e120_ensemble"),(f"after_{k}",ROOT/f"case_{case}"/f"after_{k}",f"after_{k}")):
            stem=f"{case}_{m}_frozen_bias";old=f"{case}_{src}_frozen_bias"
            for f,ext in (("trials","json"),("states","npz"),("states","xml")):
                shutil.copy2(path/f/f"{old}.{ext}",ROOT/f/f"{stem}.{ext}")
            videos[stem]=dict(case=case,method=m,mode="frozen_bias",gate_selected=(c["selected"]==k if m!="online" else c["selected"] is None))
    save(ROOT/"video_records.json",list(videos.values()))
    print(summary,flush=True)


def finish():
    vs=read(ROOT/"videos/manifest.json")["videos"]
    assert len(vs)==len(read(ROOT/"video_records.json"))
    for v in vs:assert v["all_saved_states_match_trace"] and fingerprint(ROOT/"videos"/v["file"])==v["sha256"]
    for p,h in read(ROOT/"protocol.json")["weights"].items():assert fingerprint(p)==h
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)
    summary=read(ROOT/"summary.json")
    gate=summary["history_gate"];baseline=summary["online"];d=summary["decisions"]
    section=f"\n## E184 early descent history gate\n\nOn 48 placements across two fitting bodies, leave-one-body-out evaluation selected {d['switches']} switches. Gate success {gate['success']}/48, baseline {baseline['success']}/48. Successful placements with ≤1 mm peak drift: {gate['preserved_success']} versus {baseline['preserved_success']}. Full results: `{ROOT}/report.md`.\n"
    review=Path("outputs/ease_iteration_review_v1")
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),review/"report.md"):
        if "## E184 early descent history" not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write(section)
    p=review/"WORKING_STATE.md";s=p.read_text(encoding="utf8")
    if not s.startswith("# Latest checkpoint: E184"):p.write_text("# Latest checkpoint: E184 complete\n"+section+"\n---\n"+s,encoding="utf8")
    studies=read(review/"studies.json")
    if not any(x["experiment"]=="E184" for x in studies):
        studies.append(dict(experiment="E184",folder=str(ROOT),report_exists=True,videos=len(vs)));save(review/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,placements=48,bodies=2,paired_switch_branches=d["eligible_continuations"],videos=len(vs),held_fresh_bodies_evaluated=False))
    save(ROOT/"artifact_hashes.json",{str(p.relative_to(ROOT)):fingerprint(p) for p in ROOT.rglob("*") if p.is_file() and p.name!="artifact_hashes.json"})


if __name__=="__main__":
    finish() if sys.argv[1:]==["finish"] else evaluate()
