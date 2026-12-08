"""E189 component contrasts, trace comparisons and verified replay gallery."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from . import contact_reversal_videos as video
from .calibration_components import ROOT, SEEDS, METHODS, CONDITIONS, folder_for
from .contact_reversal import archives, read, save, digest


def render(condition):
    p,h,m,b=condition;root=folder_for(*condition)
    header=f"XY 142   |   Physical {p}   |   History {h}   Motion {m}   Bias {b}"
    video.render(142,p,None,root=root,where=ROOT/"videos",heading=header,components=dict(history=h,motion=m,bias=b))


def render_pending(condition):
    subprocess.run([sys.executable,"-m",__spec__.name,"render",*map(str,condition)],check=True)


def winner(row):
    e,a=row["E120"]["success"],row["switch"]["success"]
    if e==a:return "Both succeed" if e else "Both fail"
    return "E120" if e else "Analytical switch"


def native_change(p,h,m,b):
    return " + ".join(k for k,s in zip(("history","motion","bias"),(h,m,b)) if s!=p) or "none"


def evaluate():
    rows={};full_count=0
    for c in CONDITIONS:
        p,h,m,b=c;root=folder_for(*c);audit=read(root/"component_audit.json")
        pair=read(root/f"case_{p}/after_3/result.json")
        row=dict(physical=p,history=h,motion=m,bias=b,changed=native_change(*c),switch_step=pair["switch"])
        for j,method in enumerate(METHODS):
            f,stem,log=archives(root,p,method);basefolder=folder_for(p,p,p,p)
            bf,bs,bl=archives(basefolder,p,method)
            logs=read(log);orig=read(bl)
            arr=np.load(f/"states"/f"{stem}.npz")["states"];base=np.load(bf/"states"/f"{bs}.npz")["states"]
            q=logs[0];qref=orig[0]
            assert q["full_qpos_before"]==qref["full_qpos_before"] and q["full_qvel_before"]==qref["full_qvel_before"]
            events=read(root/f"{method}_events.json")
            o=pair["baseline" if not j else "switched"]
            assert o==events["outcome"]
            diff=lambda a,k:float(np.linalg.norm(np.subtract(a[k],qref[k])))
            row[method]=o|dict(first_command_gap_rad=diff(q,"final_action"),initial_motion_map_gap=diff(q,"estimator_jacobian"),
                initial_bias_gap_rad=diff(q,"bias"),same_native_states=bool(np.array_equal(arr,base)),
                first_rebuild=audit["branches"][j]["rebuild"],contact=events["events"].get("first_contact"),
                route=events["events"].get("route_active"),planner=events["planner"])
            if m==p:assert q["estimator_jacobian"]==qref["estimator_jacobian"]
            if b==p:assert q["bias"]==qref["bias"]
        full_count+=int(audit["exact_E188_control"])
        row["winner"]=winner(row);rows[c]=row
    assert full_count==4
    histories=[]
    for p,m,b,method in product(SEEDS,SEEDS,SEEDS,METHODS):
        bundles=[archives(folder_for(p,h,m,b),p,method) for h in SEEDS]
        (f,s,l),(g,t,k)=bundles
        equal=dict(states=np.array_equal(np.load(f/"states"/f"{s}.npz")["states"],np.load(g/"states"/f"{t}.npz")["states"]),
                   trace=read(f/"trials"/f"{s}.json")["trace"]==read(g/"trials"/f"{t}.json")["trace"],controller_log=read(l)==read(k))
        histories.append(dict(physical=p,motion=m,bias=b,method=method,**equal))
    save(ROOT/"history_equivalence.json",histories)
    save(ROOT/"results.json",list(rows.values()))
    return rows,histories


def finish():
    clips=[]
    for c in CONDITIONS:
        root=folder_for(*c);v=read(ROOT/"videos"/(root.name+".json"))
        assert v["verified_rendered_states"] and v["sha256"]==digest(ROOT/"videos"/v["file"])
        assert (ROOT/"videos"/(root.name+".jpg")).is_file()
        assert v["components"]==dict(zip(("history","motion","bias"),c[1:]))
        clips.append(v)
    rows,eq=evaluate()
    group=[rows[p,*([189-p if i==a else p for i in range(3)])] for p in SEEDS for a in range(3)]
    primary=[rows[p,p,p,p] for p in SEEDS]+group
    primary.sort(key=lambda r:(r["physical"],["none","history","motion","bias"].index(r["changed"])))
    flips=[r for r in group if {r["winner"],rows[(r["physical"],)*4]["winner"]}=={"E120","Analytical switch"}]
    flip_text=", ".join(f"{r['changed']} alone from physical calibration {r['physical']}" for r in flips) or "no single component in either direction"
    verdict=(f"A single-component swap reversed the winner in {len(flips)} of the six primary comparisons."
             + (f" The reversing swaps were {flip_text}." if flips else "")
             + " A reversal requires that the former winner fails and the former loser succeeds.")
    lines=["# E189 | Which calibration component changes the outcome at placement 142?","",verdict,"",
           "Each comparison fixes the cube, target, six-joint arm, post-calibration joint positions and velocities. The baseline runs online E120 throughout. Its paired branch runs the same E120 approach, then switches permanently to the analytical estimator after three completed descent commands. The receiving arm executes its usual 32 calibration probes. A separate scratch simulation reconstructs the alternative calibration. All model weights, phase budgets, gripper protections and bounded recovery are inherited from E188.",
           "","## Single-component interventions","",
           "| Recipient calibration | Replaced with other calibration | Online E120 | Analytical switch | Peak drift, E120 / switch (mm) | Winner |",
           "|---:|---|---|---|---:|---|"]
    for r in primary:
        e,a=r["E120"],r["switch"]
        label=lambda o:"Success" if o["success"] else "Failure"
        lines.append(f"| {r['physical']} | {r['changed']} | {label(e)} | {label(a)} | {e['peak_mm']:.2f} / {a['peak_mm']:.2f} | {r['winner']} |")
    rebuilds=[r[k]["first_rebuild"] for r in rows.values() for k in METHODS]
    identical=sum(all(r[k] for k in ("states","trace","controller_log")) for r in eq)
    lines+=["","## What was exchanged","",
            "- **History** is the ordered buffer of the last 32 observed joint and tool-motion increments. Both motion matrices and the joint bias stayed at the recipient values in the history-only condition.",
            "- **Motion estimate** is the calibration Gram matrix of joint increments and their cross-products with measured tool changes. E120 maps these statistics through its frozen networks. The analytical estimator solves for its motion map from the same statistics. Subsequent online updates proceed normally.",
            "- **Joint bias** is the six-component estimate of the difference between commanded and measured joint motion. The controller carries this value through the episode. It enters joint commands, the probe routine and the existing protection calculations.",
            "",f"Changing just the rolling buffer gave exactly identical simulator state sequences, task traces and controller logs in {identical}/{len(eq)} comparisons matched on physical state, motion matrices, bias and branch. The first explicit history rebuild occurred after {min(x['post_calibration_steps'] for x in rebuilds)}–{max(x['post_calibration_steps'] for x in rebuilds)} post-calibration steps. It contained at most {max(x['original_entries'] for x in rebuilds)} of the original 32 calibration entries. Calibration already contributes to the motion matrices and bias independently of that buffer.",
            "","## Reciprocal contrasts and interactions","",
            "At each fixed physical state the experiment also tests every source combination. Adjacent cells below change exactly one component; all other sources stay fixed. Exact reproduction of all four corresponding E188 native and full-memory control pairs was verified, including every state and controller log. This deterministic diagnostic measures sufficiency on one selected placement and two calibration histories.","",
            "| Physical | History source | Motion source | Bias source | Online E120 | Analytical switch | Peak drift, E120 / switch (mm) |","|---:|---:|---:|---:|---|---|---:|"]
    for r in rows.values():
        e,a=r["E120"],r["switch"]
        lines.append(f"| {r['physical']} | {r['history']} | {r['motion']} | {r['bias']} | {label(e)} | {label(a)} | {e['peak_mm']:.2f} / {a['peak_mm']:.2f} |")
    lines.extend(["","## Why the individual branch outcomes changed",""])
    for p in SEEDS:
        donor=189-p
        lines.append(f"From physical state {p}, retaining the native history and swapping both motion and bias changed the winning outcome from {rows[p,p,p,p]['winner']} to {rows[p,p,donor,donor]['winner']}.")
    lines+=["","| Physical state | Swap | First switch-branch pad contact | Switch-branch recovery route | Switch branch grasped / lifted |",
            "|---:|---|---|---|---|"]
    for p in SEEDS:
        other=189-p
        for m,b in product((p,other),repeat=2):
            r=rows[p,p,m,b]; a=r["switch"]; c=a["contact"]
            ev=read(folder_for(p,p,m,b)/"switch_events.json")
            where=f"{c['phase']}, action {c['action']}" if c else "None"
            route=f"Started at action {a['route']['action']}" if a["route"] else a["planner"].get("failure","No route used")
            lines.append(f"| {p} | {r['changed']} | {where} | {route} | {ev['grasped']} / {ev['lifted']} |")
    lines+=["","On native physical state 142, the analytical branch landed its first pad contact during descent and the recovery planner rejected the existing contact. Changing either the motion statistics or the bias moved first contact into closing after an available recovery route, allowing the analytical branch to succeed. On state 47 with only the motion swap, the analytical branch preserved the cube through descent but never secured and lifted it. Avoiding a push and completing a placement are distinct outcomes here."]
    lines+=["","Peak drift is the largest horizontal cube displacement before closing, sampled every 40 ms. The per-condition event files record first pad contact and native drift at 2 ms resolution. All video pairs replay executed states and verify the gripper and object positions against the recorded trajectory.",
            "","[Success and failure video gallery](videos/index.html) · [Outcomes, command differences and contact events](results.json) · [History trajectory comparisons](history_equivalence.json)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    html=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E189 calibration component swaps</title><style>body{font:16px/1.5 system-ui;color:#ecf0ed;background:#162226;max-width:1100px;margin:2rem auto;padding:0 1rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:1rem}video{width:100%}figure{margin:0}a{color:#b4dfd5}</style><h1>Calibration swaps at placement 142</h1><p>Online E120 is on the left. The right branch switches to analytical after three descent commands. Labels identify the source of each calibration component.</p><a href="../report.md">Technical report</a>']
    for p in SEEDS:
        for single in (True,False):
            html.append(f"<h2>Physical calibration {p} · "+("native and single swaps" if single else "combined controls")+"</h2><section>")
            for c in sorted(CONDITIONS,key=lambda cond:sum(x!=p for x in cond[1:])):
                if c[0]!=p or (sum(x!=p for x in c[1:])<=1)!=single:continue
                stem=folder_for(*c).name
                html.append(f'<figure><figcaption>Swap: {native_change(*c)} · {rows[c]["winner"]}</figcaption><video controls preload="none" poster="{stem}.jpg" src="{stem}.mp4"></video></figure>')
            html.append("</section>")
    (ROOT/"videos/index.html").write_text("\n".join(html),encoding="utf8")
    save(ROOT/"videos/manifest.json",clips)
    from . import contact_reversal, contact_reversal_metrics
    for f in (__file__,video.__file__,contact_reversal.__file__,contact_reversal_metrics.__file__):
        shutil.copy2(f,ROOT/"source"/Path(f).name)
    for path,h in read(ROOT/"design.json")["frozen"].items():assert digest(Path(path))==h
    ledger=Path("outputs/ease_iteration_review_v1");title="## E189 calibration component swaps at fixed placement 142"
    joint_reversals=sum({rows[p,p,p,p]["winner"],rows[p,p,189-p,189-p]["winner"]}=={"E120","Analytical switch"} for p in SEEDS)
    section=title+"\n\n"+verdict+f" Exchanging motion and bias together with native history reversed the winner for {joint_reversals}/2 physical starts. History-buffer contrasts reproduced {identical}/{len(eq)} full trajectories. All 16 paired replay videos and the report are in `{ROOT}`.\n"
    for f in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md"):
        if title not in f.read_text(encoding="utf8"):
            with f.open("a",encoding="utf8") as stream:stream.write("\n"+section)
    path=ledger/"WORKING_STATE.md";old=path.read_text(encoding="utf8")
    if title not in old:path.write_text("# Latest checkpoint: E189 complete\n\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(ledger/"studies.json")
    if not any(r["experiment"]=="E189" for r in studies):studies.append(dict(experiment="E189",folder=str(ROOT),report_exists=True,videos=len(clips)));save(ledger/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,paired_conditions=len(rows),trajectories=2*len(rows),verified_videos=len(clips)))
    files=[p for p in ROOT.rglob("*") if p.is_file() and p.name!="hashes.json"]
    save(ROOT/"hashes.json",{str(p.relative_to(ROOT)):digest(p) for p in files})


if __name__=="__main__":
    if sys.argv[1]=="render":render(tuple(map(int,sys.argv[2:])))
    elif sys.argv[1]=="videos":
        ready=[c for c in CONDITIONS if (folder_for(*c)/"component_audit.json").exists() and not (ROOT/"videos"/(folder_for(*c).name+".json")).exists()]
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(render_pending,ready))
    else:finish()
