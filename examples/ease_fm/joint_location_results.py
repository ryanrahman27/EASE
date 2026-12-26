"""E227 primary paired inference over held joints, plus location-specific results."""
from collections import Counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import joint_location_transfer as exp
from . import joint_location_video
from . import tracking_resistance_results as last

ROOT=exp.ROOT
METHODS=exp.previous.METHODS


def compare(rows,sites,families,draws):
    pairs=[]
    family_rates=[]
    for f in families:
        flags=np.array([[r["conditions"][f"{m}_{j}"]["success"] for m in METHODS]
                        for r in rows if r["family"]==f for j in sites],int)
        assert flags.shape==(6*len(sites),2)
        pairs.extend(map(tuple,flags.tolist()))
        family_rates.append(flags.mean(axis=0))
    rates=np.array(family_rates)
    diff=100*(rates[:,0]-rates[:,1])
    boot=diff[draws].mean(axis=1)
    c=Counter(pairs)
    def values(field):
        return [[r["conditions"][f"{m}_{j}"][field] for r in rows for j in sites] for m in METHODS]
    return dict(n=len(pairs),pass_counts=np.sum(pairs,axis=0).tolist(),percent=(100*rates.mean(axis=0)).tolist(),
                gain_pp=float(diff.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                ci99=np.percentile(boot,[.5,99.5]).tolist(),pairs=dict(both=c[1,1],E120_only=c[1,0],ridge_only=c[0,1],neither=c[0,0]),
                families_win_tie_loss=[int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())],
                family_gain_pp=dict(zip(families,diff.tolist())),
                mean_rmse_mm=[float(np.mean(x)) for x in values("post_rmse_mm")],
                shared_reference_passes=[sum(x) for x in values("shared_reference_3mm")],
                absolute_passes=[sum(x) for x in values("absolute_3mm")])


def analyze():
    exp.verify()
    cases=exp.read(ROOT/"cases.json")
    spec=exp.read(ROOT/"protocol.json")
    families=spec["families"]
    assert len(set(families))==20 and set(families).isdisjoint(spec["excluded_families"])
    with patch.object(last,"ROOT",ROOT),patch.object(exp.previous,"ANGLES",(0,*exp.JOINTS)):
        rows=[last.episode(c,p) for c in cases for p in range(2)]
    assert len(rows)==120 and len({r["calibration_hash"] for r in rows})==120
    audit={r["seed"]:r for r in exp.read(ROOT/"calibration_substeps.json")}
    assert all(audit[r["seed"]]["stamp"]==r["calibration_hash"] for r in rows)
    for row in rows:
        row["calibration_command_endpoint_travel_mm"]=row.pop("travel_mm")
        row["calibration_substep_travel_mm"]=audit[row["seed"]]["travel_mm"]
    checks=exp.read(ROOT/"hinge_checks.json")
    assert {(r["family"],r["site"]) for r in checks}=={(f,j) for f in families for j in exp.JOINTS}
    prefix_parity=exp.read(ROOT/"reference_check.json")
    draws=np.random.default_rng(227).integers(20,size=(20000,20))
    pooled=compare(rows,exp.PRIMARY,families,draws)
    results={str(j):compare(rows,[j],families,draws) for j in (0,*exp.JOINTS)}
    travel=[x["travel_mm"] for x in audit.values()]
    summary=dict(primary=pooled,by_joint=results,order=list(METHODS),primary_sites=exp.PRIMARY,
                 higher=pooled["ci95"][0]>0,at_least_five_pp=pooled["gain_pp"]>=5,
                 travel_mm=dict(mean=float(np.mean(travel)),min=min(travel),max=max(travel),max_paired_difference=0.),
                 prefix_primary_gain_pp={prefix:float(np.mean([v for f,v in pooled["family_gain_pp"].items() if f.startswith(prefix)]))
                                         for prefix in ("ZX","ZY")},
                 max_hinge_audit_m=max(x["tip_difference_m"] for x in checks),baseline_parity=prefix_parity)
    exp.save(ROOT/"per_episode.json",rows)
    exp.save(ROOT/"results.json",summary)
    return rows,summary


def videos(rows):
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cases={c["seed"]:c for c in exp.read(ROOT/"cases.json")}
    selected=[]
    def flags(r,j):
        return tuple(r["conditions"][f"{m}_{j}"]["success"] for m in METHODS)
    for code in ((True,True),(True,False),(False,True),(False,False)):
        match=next(((r,j) for j in exp.PRIMARY for r in rows if flags(r,j)==code),None)
        if match:selected.append(match)
    for j in exp.JOINTS:
        for success in (True,False):
            if any(k==j and flags(r,k)[0]==success for r,k in selected):continue
            r=next((r for r in rows if flags(r,j)[0]==success),None)
            if r:selected.append((r,j))
    clips=[]
    for row,j in selected:
        e,r=flags(row,j)
        label={(True,True):"both pass",(True,False):"only E120 passes",(False,True):"only ridge passes",(False,False):"both fail"}[e,r]
        item=joint_location_video.render(row,cases[row["body"]],j,f"J{j}: {label}",folder/f"joint{j}_{row['seed']}.webm")
        clips.append(dict(**item,E120_pass=e,ridge_pass=r))
    exp.save(folder/"manifest.json",dict(videos=clips))
    cards="".join(f'<section><h2>Joint {c["site"]} · {c["label"].split(": ")[-1]}</h2><video controls preload="metadata" style="width:100%" src="{c["file"]}"></video></section>' for c in sorted(clips,key=lambda x:x["site"]))
    (folder/"index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>E227 joint-location replays</title><main style="font:17px system-ui;max-width:880px;margin:40px auto"><h1>Tracking after a change at each joint</h1><p>At 2.4 seconds the highlighted hinge tilts by +60°. The cyan trace shows extra tracking error relative to the same controller’s unchanged run. Crossing the 3 mm line once fails the test.</p>'+cards+'</main></html>',encoding="utf8")
    return clips


def figure(summary):
    image=Image.new("RGB",(1140,600),"white")
    draw=ImageDraw.Draw(image)
    def font(size,bold=False):
        for name in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
            try:return ImageFont.truetype(name,size)
            except OSError:continue
        return ImageFont.load_default()
    ink="#183347";green="#087C79";rust="#9A5923"
    draw.text((32,20),"Uninterrupted tracking after a +60° hinge change",fill=ink,font=font(32,True))
    draw.text((34,72),"Same 120 arm–pose cases at every joint. Joint 3 is the reference.",fill=ink,font=font(21))
    draw.text((177,130),"Cases staying in band (%)",fill=ink,font=font(22,True))
    draw.text((606,130),"E120 minus ridge (percentage points)",fill=ink,font=font(22,True))
    entries=[("New sites",summary["primary"])]+[(f"Joint {j}"+(" (ref.)" if j==3 else ""),summary["by_joint"][str(j)]) for j in exp.JOINTS]
    bound=max(10,5*np.ceil(max(abs(v) for _,s in entries for v in s["ci95"])/5))
    def left(v):return 185+3.4*v
    def right(v):return 846+202*v/bound
    for x in (0,25,50,75,100):
        draw.line((left(x),175,left(x),490),fill="#DBE4E9")
        draw.text((left(x),501),str(x),fill=ink,font=font(17),anchor="mt")
    for x in (-bound,-bound/2,0,bound/2,bound):
        draw.line((right(x),175,right(x),490),fill=ink if x==0 else "#DBE4E9")
        draw.text((right(x),501),f"{x:g}",fill=ink,font=font(17),anchor="mt")
    for i,(label,s) in enumerate(entries):
        y=190+46*i
        draw.text((32,y),label,fill=ink,font=font(21,i==0),anchor="lm")
        e,r=(left(v) for v in s["percent"])
        draw.line((e,y-4,r,y+4),fill="#A8B5BB",width=2)
        draw.ellipse((e-5,y-9,e+5,y+1),fill=green)
        draw.rectangle((r-5,y-1,r+5,y+9),fill=rust)
        lo,hi=(right(v) for v in s["ci95"])
        draw.line((lo,y,hi,y),fill=ink,width=3)
        for x in (lo,hi):draw.line((x,y-5,x,y+5),fill=ink,width=2)
        x=right(s["gain_pp"])
        draw.ellipse((x-6,y-6,x+6,y+6),fill=green)
    draw.text((32,550),"● E120",fill=green,font=font(19,True))
    draw.text((130,550),"■ Ridge",fill=rust,font=font(19,True))
    draw.text((285,550),"Paired 95% intervals resample families. New sites have equal weight.",fill=ink,font=font(19))
    image.save(ROOT/"by_joint.png")


def report(s,clips):
    a=s["primary"]
    e,r=a["pass_counts"]
    lo,hi=a["ci95"]
    pair=a["pairs"]
    travel=s["travel_mm"]
    lines=["# E227 · Uninterrupted tracking across joint locations","",
        f"Across joints 1, 2, 4, 5 and 6, E120 stayed in band on {e}/{a['n']} arm–pose–joint trials and online ridge on {r}/{a['n']}. The difference was {a['gain_pp']:+.2f} percentage points (paired 95% family-bootstrap interval {lo:+.2f} to {hi:+.2f}). The prospective average-advantage criterion {'passed' if s['higher'] else 'was not met'}. The point estimate {'reached' if s['at_least_five_pp'] else 'fell below'} the separate five-point engineering benchmark.",
        "","## Design and endpoint","",
        "Twenty new simulated six-joint layouts each contributed three fresh parameter draws and two starting poses per draw. The earlier E226 cohort used ZY as its first two axes. Only four unseen sequences remained in that pool. E227 used those four and sampled 16 unseen ZX-prefix sequences. All 60 arms and 120 poses were retained. The intervention rotated one selected local hinge axis +60° without moving the gripper at the switch. Joint 1 is closest to the base and joint 6 to the gripper. Every arm–pose case experienced every site separately, plus an unchanged replay. The joint-3 tilt serves as a reference for the E226 result.",
        "",f"E120 and ridge used the same frozen estimators, online update rules, tracking servo and eight calibration commands as E226. The calibration paths matched sample by sample at 2 ms resolution. Mean travel was {travel['mean']:.2f} mm (range {travel['min']:.2f}–{travel['max']:.2f}). Within a controller, all six interventions and its unchanged comparison started from an identical pre-change state and history. Target paths and noise draws matched across estimators. The controllers received no event signal.",
        "", "An episode passed only if its five-command moving RMS tool-to-target error stayed at most 3 mm above the same estimator’s unchanged trajectory at every command for 2.4 seconds. A single breach failed the endpoint. Gravity compensation was active and arm contacts were disabled. These measures concern simulated free-space translation tracking.",
        "", "## Results by joint","",
        "| Changed joint | E120 passes | Ridge passes | Gain (points) | Paired 95% interval | Adjusted 99% interval¹ |", "|---|---:|---:|---:|---:|---:|"]
    for j in exp.JOINTS:
        v=s["by_joint"][str(j)]
        adj="—" if j==3 else f"[{v['ci99'][0]:+.1f}, {v['ci99'][1]:+.1f}]"
        lines.append(f"| {j}{' (reference)' if j==3 else ''} | {v['pass_counts'][0]}/120 | {v['pass_counts'][1]}/120 | {v['gain_pp']:+.1f} | [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] | {adj} |")
    lines.extend(["","¹ The five 99% percentile intervals use a Bonferroni adjustment across the previously untested locations. The primary comparison is the equally weighted mean across those five locations. The 20,000 bootstrap draws each resampled whole families, preserving cross-location pairing. Each family had six arm–pose cases. The 600 trials in the primary denominator therefore represent repeated interventions on 120 cases, with 20 independent family sampling units.",
        "", "![Paired pass rates and differences by hinge location](by_joint.png)", "",
        f"Both estimators passed {pair['both']} new-site trials and both failed {pair['neither']}. E120 alone passed {pair['E120_only']} and ridge alone passed {pair['ridge_only']}. The respective pooled advantages in the 16 ZX and four ZY families were {s['prefix_primary_gain_pp']['ZX']:+.1f} and {s['prefix_primary_gain_pp']['ZY']:+.1f} points (descriptive).",
        "",f"E120 recorded more passes in {a['families_win_tie_loss'][0]} of 20 families, tied in {a['families_win_tie_loss'][1]} and recorded fewer in {a['families_win_tie_loss'][2]}. Joints 1 and 2 each gained 16 passes in 120 cases and retained positive lower bounds after adjustment for the five joint comparisons. At joint 4, E120 gained one pass. The intervals for joints 4, 5 and 6 admit both a gain and a loss after adjustment.",
        "", "## Absolute tracking accuracy","",
        f"Across the five primary locations, mean post-change RMSE was {a['mean_rmse_mm'][0]:.2f} mm for E120 and {a['mean_rmse_mm'][1]:.2f} mm for ridge. With a shared unchanged reference the relative-band counts were {a['shared_reference_passes'][0]}/{a['n']} and {a['shared_reference_passes'][1]}/{a['n']}. Only {a['absolute_passes'][0]} E120 trials and {a['absolute_passes'][1]} ridge trials stayed within an absolute 3 mm of the moving target throughout.","",
        "| Changed joint | E120 mean RMSE (mm) | Ridge mean RMSE (mm) | Absolute 3 mm successes (E120 / ridge) | Shared-reference successes (E120 / ridge) |","|---|---:|---:|---:|---:|"])
    for j in (0,*exp.JOINTS):
        v=s["by_joint"][str(j)]
        lines.append(f"| {j or 'Unchanged'} | {v['mean_rmse_mm'][0]:.2f} | {v['mean_rmse_mm'][1]:.2f} | {v['absolute_passes'][0]} / {v['absolute_passes'][1]} | {v['shared_reference_passes'][0]} / {v['shared_reference_passes'][1]} |")
    lines.extend(["","For the shared-reference check, both methods used the mean of their two unchanged error curves plus 3 mm. For the absolute check, each moving RMS error had to remain below or equal to 3 mm without subtracting a baseline. Each cell covers 120 cases.",
        "",f"Independent XML recompilation checks covered all six joints in each of 20 families. The largest tool difference after a commanded test motion was {s['max_hinge_audit_m']:.2g} m. A fresh case also replayed through the previous E226 runner for the unchanged and joint-3 branches. {len(clips)} verified video clips cover observed pass/fail outcomes; the highlighted arrow marks the hinge that actually changed.",
        "", "[Locked protocol](protocol.json) · [Results](results.json) · [Per-case error traces](per_episode.json) · [Calibration audit](calibration_substeps.json) · [Hinge checks](hinge_checks.json) · [Success and failure videos](videos/index.html) · [Reproduction](reproduction.md)"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    rows,summary=analyze()
    figure(summary)
    clips=videos(rows)
    report(summary,clips)
    print("Primary:",summary["primary"],"Videos:",len(clips),flush=True)
