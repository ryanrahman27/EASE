"""Prospective scoring and matched within-arm contrasts for E187."""
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import candidate_action_audit as audit
from . import candidate_action_videos as clips
from .same_arm_switch import ROOT, BODIES, MAX_ROUNDS, PER_ARM, read, save, digest
from unittest.mock import patch

NAMES={"history":"History alone","history_state":"History + tool-to-goal error","history_actions":"History + tool-to-goal error + candidate actions"}


def scores(row,models):
    out={}
    for name,columns in audit.MODELS.items():
        m=models[row["body"],name]
        x=np.array([row["features"][v] for v in columns])
        out[name]=float((x-m["center"])/m["scale"]@np.array(m["beta"])+m["intercept"])
    return out


def concordance(rows,positive):
    return {m:audit.rank([r["scores"][m] for r in rows if positive(r)],
                         [r["scores"][m] for r in rows if r["gain"]<0]) for m in NAMES}


def neighbors(pos,neg):
    if not pos or not neg:return []
    d=np.linalg.norm(np.array([r["xy"] for r in pos])[:,None]-np.array([r["xy"] for r in neg]),axis=2)*1000
    ii,jj=linear_sum_assignment(np.where(d<=10,d,1e6))
    return [dict(body=pos[i]["body"],rescue=pos[i]["case"],loss=neg[j]["case"],distance_mm=float(d[i,j]),
                 concordance={m:float((pos[i]["scores"][m]>neg[j]["scores"][m])+.5*(pos[i]["scores"][m]==neg[j]["scores"][m])) for m in NAMES})
            for i,j in zip(ii,jj) if d[i,j]<=10]


def mean_available(records,key):
    return {m:float(np.mean(vals)) if (vals:=[r[key][m] for r in records if r[key][m] is not None]) else None for m in NAMES}


def evaluate():
    for f,h in read(ROOT/"locked.json").items():assert digest(Path(f))==h
    for frozen in (ROOT/"source").glob("*.py"):
        assert digest(frozen)==digest(Path(__file__).with_name(frozen.name))
        prior=audit.BASE/"source"/frozen.name
        if prior.is_file():assert digest(frozen)==digest(prior)
    tasks=read(ROOT/"cases.json")
    models={(m["body"],m["model"]):m for m in read(ROOT/"models.json")}
    old=read(audit.OUT/"arm_predictions.json")
    for record in old:
        if record["body"] not in BODIES:continue
        reference=audit.read(audit.OUT/"rows"/f"{record['case']}.json")
        sc=scores(reference,models)
        for m in sc:assert abs(sc[m]-record["scores"][m])<1e-10
    rows=[]
    for i,t in enumerate(tasks):
        r=read(ROOT/"rows"/f"{i}.json")
        assert r["case"]==i and r["body"]==t["arm"]["seed"]
        eligible=r.get("eligible",True)
        rows.append(r|dict(round=t["round"],xy=t["xy"],region=t["region"],anchors=t["anchors"],eligible=eligible,
                           scores=scores(r,models) if eligible else {m:0. for m in NAMES}))
    assert len({(r["body"],*r["xy"]) for r in rows})==len(rows)
    archived_xy={(t["arm"]["seed"],*t["xy"]) for t in read(audit.BASE/"cases.json")}
    assert all((r["body"],*r["xy"]) not in archived_xy for r in rows)
    new_rounds=sorted({r["round"] for r in rows})
    assert len(rows)==PER_ARM*len(BODIES)*len(new_rounds)
    for n in new_rounds:
        manifest=read(ROOT/f"round_{n}.json")
        assert manifest["tasks"]==tasks[manifest["first"]:manifest["end"]]
    save(ROOT/"scored_placements.json",rows)
    bodies=[];matched=[];root_pairs=[]
    def roots(i):
        keys=tasks[i]["anchors"]
        if not keys:return {f"broad-{i}"}
        result=set()
        for key in keys:
            if key.startswith("E185"):result.add(key)
            else:
                parent=int(key.split("-")[1]);assert parent<i
                result.update(roots(parent))
        return result
    for b in BODIES:
        sub=[r for r in rows if r["body"]==b]
        pos=[r for r in sub if r["rescue"]];neg=[r for r in sub if r["gain"]<0]
        close=neighbors(pos,neg);matched.extend(close)
        shared=[]
        for p in pos:
            proots=roots(p["case"])
            for q in neg:
                if proots & roots(q["case"]):
                    shared.append(dict(body=b,rescue=p["case"],loss=q["case"],concordance={m:float((p["scores"][m]>q["scores"][m])+.5*(p["scores"][m]==q["scores"][m])) for m in NAMES}))
        root_pairs+=shared
        bodies.append(dict(body=b,n=len(sub),rescues=len(pos),wins=sum(r["gain"]>0 for r in sub),losses=len(neg),
                           comparisons=len(pos)*len(neg),strict=concordance(sub,lambda r:r["rescue"]),
                           task=concordance(sub,lambda r:r["gain"]>0),matched=len(close),local=mean_available(close,"concordance"),
                           shared_anchor_pairs=len(shared),same_anchor=mean_available(shared,"concordance")))
    comparisons={key:mean_available(bodies,key) for key in ("strict","task","local","same_anchor")}
    sensitive=[]
    for b in bodies:
        other=[v for v in bodies if v["body"]!=b["body"]]
        sensitive.append(dict(omitted=b["body"],strict=mean_available(other,"strict"),local=mean_available(other,"local")))
    policies={}
    for name in ("online","always",*NAMES):
        chosen=[r["eligible"] and (name=="always" or r["scores"].get(name,0)>.10) for r in rows]
        outcome=[r["switched"] if c else r["baseline"] for r,c in zip(rows,chosen)]
        policies[name]=dict(switches=sum(chosen),success=sum(o["success"] for o in outcome),
            wins=sum(c and r["gain"]>0 for r,c in zip(rows,chosen)),losses=sum(c and r["gain"]<0 for r,c in zip(rows,chosen)),
            clean_rescues=sum(c and r["rescue"] for r,c in zip(rows,chosen)),collisions=sum(o["collision"] for o in outcome),
            new_pushes=sum(o["peak_mm"]>1>=r["baseline"]["peak_mm"] for r,o in zip(rows,outcome)))
    by_round=[dict(round=n+1,bodies=[dict(body=b,clean=sum(r["rescue"] for r in rows if r["round"]==n and r["body"]==b),
                    harms=sum(r["gain"]<0 for r in rows if r["round"]==n and r["body"]==b)) for b in BODIES]) for n in new_rounds]
    summary=dict(n=len(rows),eligible=sum(r["eligible"] for r in rows),rounds=by_round,bodies=bodies,macro=comparisons,
                 policies=policies,leave_one_arm_out_summary=sensitive,coverage_met=all(v["rescues"]>=3 and v["losses"]>=3 for v in bodies))
    save(ROOT/"summary.json",summary);save(ROOT/"local_pairs.json",matched);save(ROOT/"shared_anchor_pairs.json",root_pairs)
    select(rows,bodies,matched)
    return summary


def select(rows,bodies,matched):
    selected={}
    for b in bodies:
        group=[r for r in rows if r["body"]==b["body"]]
        pairs=[p for p in matched if p["body"]==b["body"]]
        if pairs:
            p=min(pairs,key=lambda v:v["distance_mm"])
            for typ in ("rescue","loss"):selected[p[typ]]="Closest opposite-outcome pair on this arm"
        for label,pool in [("Clean rescue",[r for r in group if r["rescue"]]),("Harmful switch",[r for r in group if r["gain"]<0])]:
            if pool and not any(r["case"] in selected for r in pool):selected[pool[0]["case"]]=label
        for reason,subset in [("Rule selected a clean rescue",[r for r in group if r["rescue"] and r["scores"]["history_actions"]>.10]),
                              ("Rule lost an E120 success",[r for r in group if r["gain"]<0 and r["scores"]["history_actions"]>.10])]:
            if subset:selected.setdefault(subset[0]["case"],reason)
    for r in rows:
        if r["gain"]:
            selected.setdefault(r["case"],"Clean rescue" if r["rescue"] else ("Task gained" if r["gain"]>0 else "Harmful switch"))
    save(ROOT/"video_selection.json",[dict(case=i,reason=v) for i,v in sorted(selected.items())])


def fmt(x):
    return "—" if x is None else f"{100*x:.1f}%"


def score_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(BODIES),figsize=(10,4),sharey=True,layout="constrained")
    for b,ax in zip(BODIES,axes):
        for marker,color,label,keep in [("o","#287a68","Clean rescue",lambda r:r["rescue"]),
                                         ("x","#b94f3b","Lost E120 success",lambda r:r["gain"]<0)]:
            subset=[r for r in rows if r["body"]==b and keep(r)]
            if not subset:continue
            for j,m in enumerate(NAMES):
                offsets=np.linspace(-.08,.08,len(subset)) if len(subset)>1 else [0.]
                ax.scatter(j+np.asarray(offsets),[r["scores"][m] for r in subset],marker=marker,s=23,
                           color=color,alpha=.75,label=label if j==0 else None)
        ax.axhline(.10,label="Switch threshold",color="#444d53",ls="--",lw=1)
        ax.set_title(f"Arm {b}");ax.set_xticks([0,1,2],["History","+ State","+ Actions"])
    handles={}
    for ax in axes:
        artists,names=ax.get_legend_handles_labels();handles.update(dict(zip(names,artists)))
    fig.legend(handles.values(),handles.keys(),loc="outside lower center",ncol=3,frameon=False)
    axes[0].set_ylabel("Frozen predicted gain in task success")
    fig.suptitle("Scores on new placements for each fitting arm")
    fig.savefig(ROOT/"same_arm_scores.png",dpi=150);plt.close(fig)


def write_report(s):
    bs=s["bodies"];ma=s["macro"];pol=s["policies"]
    macro=ma["strict"]; actors=sum(b["comparisons"]>0 for b in bs)
    lines=["# E187 | Can candidate actions distinguish rescues from losses on the same arm?","",
           f"The study collected {s['n']} fresh fitting placements across three six-joint simulation arms. {sum(b['rescues'] for b in bs)} placements were clean rescues, and {sum(b['losses'] for b in bs)} lost an E120 success when switched. {actors} arms exhibited both. Across those arms, rescue-versus-loss concordance was {fmt(macro['history_actions'])} with candidate actions, {fmt(macro['history_state'])} with motion history and tool-to-goal error, and {fmt(macro['history'])} with motion history alone. A constant score gets 50%.",
           "",f"The fixed action-aware rule completed {pol['history_actions']['success']}/{s['n']} tasks against {pol['online']['success']}/{s['n']} for E120. It gained {pol['history_actions']['wins']} tasks and lost {pol['history_actions']['losses']}. These placements were deliberately sampled near prior outcome changes; observed rates describe this fitting distribution.","",
           "## Protocol","",
           "E120 controls every approach. After three completed descent commands, the alternative switches permanently to the analytical estimator. Both continuations run to the original task endpoint using the same bounded recovery, phase limits, clearance protections, probe and release rules. For eligible decisions we checked exact common state and trace prefixes, identical calibration, and the same pre-action state and sufficient statistics. The controller still has privileged geometry. The scoring features use the two available protected commands and measured history. Cube drift and future motion enter labels only.",
           "", "Before collection, we froze the E186 history, history-plus-state, and history-plus-state-and-actions models and their threshold (>0.10). Each model was originally fit on other arms. No new outcomes entered model fitting. New simulator placements retained the arms, home configurations and pick-and-place task. Each arm received 12 rescue-neighborhood, 12 loss-neighborhood or proxy, 6 boundary and 2 broad placements per batch. Sampling could use earlier outcome locations; new placements never duplicated a previous XY on the same body. Every accepted placement counts, including ties. The stopping rule required at least three new clean rescues and three new losses on each arm, with a cap of three batches.",
           "",f"Completed {len(s['rounds'])} batches. The coverage target was {'met' if s['coverage_met'] else 'not reached before the collection cap'}. {s['eligible']} decisions were eligible to switch.","",
           "## Ranking within each arm","",
           "A clean rescue requires an E120 failure and >1 mm pre-close lateral cube drift, followed by a successful collision-free switch with ≤1 mm drift. Cube movement through the decision must be ≤0.000001 mm. A loss means E120 succeeded and switching failed. Each rank statistic compares every rescue with every loss on that same body. Tied scores receive half credit. The primary mean weights informative bodies equally.","",
           "| Arm | Placements | All switch gains | Clean rescues | Switch losses | Rescue–loss comparisons | History | History + state | History + state + actions |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in bs:lines.append(f"| {b['body']} | {b['n']} | {b['wins']} | {b['rescues']} | {b['losses']} | {b['comparisons']} | "+" | ".join(fmt(b['strict'][m]) for m in NAMES)+" |")
    informative=[v["strict"] for v in bs if v["strict"]["history"] is not None]
    improved=sum(v["history_actions"]>v["history_state"] for v in informative)
    diffs=[(v["strict"]["history_actions"]-v["strict"]["history_state"])*100 for v in s["leave_one_arm_out_summary"] if v["strict"]["history_actions"] is not None]
    if diffs:
        lines.extend(["",f"Adding the candidate commands improved the within-arm ordering over the state control on {improved} of {len(informative)} informative arms. Omitting one arm at a time, the difference in mean concordance ranged from {min(diffs):+.1f} to {max(diffs):+.1f} percentage points. This sensitivity analysis holds the pretrained scores fixed."])
    lines+=["","| Equal-arm mean concordance | Informative arms | History | History + state | History + state + actions |","|---|---:|---:|---:|---:|"]
    for key,label in [("strict","Clean rescues vs losses"),("task","All task gains vs losses"),("local","One-to-one matches within 10 mm"),("same_anchor","Placements sharing an ancestral sampling anchor")]:
        lines.append(f"| {label} | {sum(b[key]['history'] is not None for b in bs)} | "+" | ".join(fmt(ma[key][m]) for m in NAMES)+" |")
    lines+=["",f"The local comparison uses {sum(b['matched'] for b in bs)} distinct rescue–loss pairs. It maximizes the number of one-to-one same-arm matches within 10 mm initial XY distance, then minimizes total distance. The shared-anchor check compares placements descended from any common sampling anchor. Neighboring placements and repeated pair comparisons are dependent; pair counts should not be treated as independent replications. Inference is limited to the three deliberately chosen fitting arms.","",
            "## Decisions on all placements","","| Policy | Switches | Completed tasks | Tasks gained | Tasks lost | Clean rescues selected | Collision episodes | New pushes |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,v in pol.items():lines.append("| "+({"always":"Always switch","online":"Online E120"}|NAMES)[m]+" | "+" | ".join(str(v[k]) for k in ("switches","success","wins","losses","clean_rescues","collisions","new_pushes"))+" |")
    rows=read(ROOT/"scored_placements.json");score_figure(rows)
    caught={r["body"] for r in rows if r["rescue"] and r["scores"]["history_actions"]>.10}
    lines.insert(4,f"The earlier E186 ranking of 77.8% pooled rescues and losses across fitting arms. On the new placements the action model ordered clean rescues above losses {fmt(macro['history_actions'])} of the time within arms, averaging each arm equally. The fixed rule selected {pol['history_actions']['clean_rescues']} of the {sum(b['rescues'] for b in bs)} clean rescues, concentrated on {len(caught)} arm. The data support using online E120 as the reference and treating the usefulness of these candidate-command features as arm-dependent.\n")
    lines+=["","## Collection and placement effects","",
            "| Batch | Arm | New clean rescues | New lost successes |","|---:|---|---:|---:|"]
    for batch in s["rounds"]:
        for r in batch["bodies"]:
            lines.append(f"| {batch['round']} | {r['body']} | {r['clean']} | {r['harms']} |")
    lines+=["","| Arm | Rule switches | E120 successes | Action-rule successes | Task gains / losses |",
            "|---|---:|---:|---:|---:|"]
    for b in BODIES:
        sub=[r for r in rows if r["body"]==b];sel=[r for r in sub if r["eligible"] and r["scores"]["history_actions"]>.10]
        base=sum(r["baseline"]["success"] for r in sub);wins=sum(r["gain"]>0 for r in sel);loss=sum(r["gain"]<0 for r in sel)
        lines.append(f"| {b} | {len(sel)} | {base} | {base+wins-loss} | {wins} / {loss} |")
    lines+=["","![Three frozen scores for rescues and losses on each fitting arm](same_arm_scores.png)","",
            "## Closest opposite outcomes","",
            "Each displayed pair comes from the one-to-one spatial match. XY distance measures the difference between initial cube placements, not controller state. The tool approach and earlier descent history can differ across placements. A score above 0.10 selects the analytical switch.","",
            "| Arm | Rescue / loss placement | XY distance (mm) | Action score, rescue / loss | History + state score, rescue / loss |",
            "|---|---:|---:|---:|---:|"]
    for b in BODIES:
        local=[p for p in read(ROOT/"local_pairs.json") if p["body"]==b]
        if local:
            p=min(local,key=lambda v:v["distance_mm"]);r,q=(rows[p[key]] for key in ("rescue","loss"))
            lines.append(f"| {b} | {r['case']} / {q['case']} | {p['distance_mm']:.2f} | {r['scores']['history_actions']:.3f} / {q['scores']['history_actions']:.3f} | {r['scores']['history_state']:.3f} / {q['scores']['history_state']:.3f} |")
        else:lines.append(f"| {b} | — | — | — | — |")
    lines+=["","[All paired placements and frozen scores](scored_placements.json) · [Matched neighbors](local_pairs.json) · [Success and failure replays](videos/index.html)"]
    lines+=["","The saved models, protocol, batch manifests and source snapshots are in this experiment directory. Each baseline retains its executed states, trial and control log in `online`. Each matched continuation is under `case_i/after_3`; case numbers are local to E187. The video gallery includes every new placement where task completion differed between the two controllers."]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def videos(offset,shards):
    rs=read(ROOT/"scored_placements.json")
    with patch.object(audit,"BASE",ROOT),patch.object(clips,"BASE",ROOT),patch.object(clips,"OUT",ROOT):
        for item in read(ROOT/"video_selection.json")[offset::shards]:
            r=rs[item["case"]]
            clips.render(dict(case=r["case"],baseline=r["baseline"],policies={"after_3":{"outcome":r["switched"]}}))


def round_videos(n,offset,shards):
    rnd=read(ROOT/f"round_{n}.json")
    with patch.object(audit,"BASE",ROOT),patch.object(clips,"BASE",ROOT),patch.object(clips,"OUT",ROOT):
        for i in range(rnd["first"]+offset,rnd["end"],shards):
            r=read(ROOT/"rows"/f"{i}.json")
            if r["gain"]:
                clips.render(dict(case=i,baseline=r["baseline"],policies={"after_3":{"outcome":r["switched"]}}))


def finish():
    s=read(ROOT/"summary.json")
    assert s["coverage_met"] or len(s["rounds"])==MAX_ROUNDS
    rows=read(ROOT/"scored_placements.json");manifest=[]
    html=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E187 paired replays</title>',
          '<style>body{font:16px/1.45 system-ui;background:#172025;color:#eeeeea;max-width:1080px;margin:2rem auto;padding:0 1rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:1rem}figure{margin:0}video{width:100%}a{color:#badfd6}</style>',
          '<h1>Same arm, different switch outcomes</h1><p>Each clip replays the same placement with E120 on the left and a permanent analytical switch on the right. Zero labels the frame at the end of the first candidate command. Playback advances to 4× after two seconds.</p><a href="../report.md">Technical report</a>']
    for body in BODIES:
        html.append(f"<h2>Fitting arm {body}</h2>")
        nearby=[p for p in read(ROOT/"local_pairs.json") if p["body"]==body]
        featured=[]
        if nearby:
            closest=min(nearby,key=lambda p:p["distance_mm"])
            featured=[closest["rescue"],closest["loss"]]
            html.append(f'<p>The first two clips show opposite outcomes {closest["distance_mm"]:.2f} mm apart in initial cube position.</p>')
        html.append("<section>")
        def order(selection):
            i=selection["case"]
            return (featured.index(i) if i in featured else 2,i)
        for rec in sorted(read(ROOT/"video_selection.json"),key=order):
            i=rec["case"];r=rows[i]
            if r["body"]!=body:continue
            v=read(ROOT/f"videos/case_{i}.json")
            assert digest(ROOT/"videos"/v["file"])==v["sha256"] and v["shown_states_verified"] and v["online"]==r["baseline"] and v["switched"]==r["switched"]
            manifest.append(v|rec)
            outcome="Clean rescue" if r["rescue"] else ("Task gained" if r["gain"]>0 else "Lost E120 success")
            decision="switched" if r["scores"]["history_actions"]>.10 else "kept E120"
            html.append(f'<figure><figcaption>Placement {i} · {outcome}. The action rule {decision}.</figcaption><video controls preload="none" poster="case_{i}.jpg" src="{v["file"]}"></video></figure>')
        html.append("</section>")
    assert {v["online"]["success"] for v in manifest}=={True,False}
    assert {v["case"] for v in manifest}=={r["case"] for r in rows if r["gain"]!=0}
    (ROOT/"videos/index.html").write_text("\n".join(html),encoding="utf8");save(ROOT/"videos/manifest.json",manifest)
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)
    shutil.copy2(clips.__file__,ROOT/"source"/Path(clips.__file__).name)
    batch_file=Path(__file__).with_name("same_arm_batch.py")
    shutil.copy2(batch_file,ROOT/"source"/batch_file.name)
    ledger=Path("outputs/ease_iteration_review_v1")
    title="## E187 same-arm switch outcomes"
    introduction=(ROOT/"report.md").read_text(encoding="utf8").split("## Protocol",1)[0]
    section=title+"\n\n"+introduction.split("\n\n",1)[1].strip()+f"\n\n{len(manifest)} paired videos. Details in `{ROOT}/report.md`.\n"
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md"):
        if title not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write("\n"+section)
    p=ledger/"WORKING_STATE.md"; old=p.read_text(encoding="utf8")
    if title not in old:p.write_text("# Latest checkpoint: E187 complete\n\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(ledger/"studies.json")
    if not any(st["experiment"]=="E187" for st in studies):
        studies.append(dict(experiment="E187",folder=str(ROOT),report_exists=True,videos=len(manifest)));save(ledger/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,placements=s["n"],video_pairs=len(manifest),coverage_met=s["coverage_met"]))
    targets=[p for p in ROOT.iterdir() if p.is_file() and p.name!="result_hashes.json"]+list((ROOT/"source").glob("*.py"))+list((ROOT/"videos").glob("*"))
    save(ROOT/"result_hashes.json",{str(p.relative_to(ROOT)):digest(p) for p in sorted(targets)})


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="evaluate":write_report(evaluate())
    elif cmd=="videos":videos(int(sys.argv[2]),int(sys.argv[3]))
    elif cmd=="round-videos":round_videos(*map(int,sys.argv[2:]))
    else:finish()
