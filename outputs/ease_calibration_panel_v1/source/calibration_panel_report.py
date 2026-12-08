"""E190. Aggregate paired factorial contrasts without pooling physical states."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .calibration_panel import ROOT, PLACEMENTS, SEEDS, SWAPS, PAIRS, BASE, directory, donor
from .contact_reversal import read, save, digest
from . import candidate_action_videos as videos

METHODS=("E120","switch")


def winner(r):
    if r["E120"]["success"]==r["switch"]["success"]:
        return "Both succeed" if r["E120"]["success"] else "Both fail"
    return "E120 only" if r["E120"]["success"] else "Switch only"


def contrast(group):
    native=group["native"]; other=native["donor"] if "donor" in native else donor(native["seed"])
    winners={s:winner(r) for s,r in group.items()}
    exclusive={"E120 only","Switch only"}
    flips={s:{w,winners["native"]}==exclusive for s,w in winners.items()}
    counts={}
    for method in METHODS:
        n,m,b,j=[int(group[s][method]["success"]) for s in SWAPS]
        counts[method]=j-m-b+n
    counts["switch_advantage"]=counts["switch"]-counts["E120"]
    return dict(case=native["case"],body=native["body"],seed=native["seed"],donor=other,
                native_exclusive=winners["native"] in exclusive,winners=winners,
                full_reversals=flips,strict=flips["both"] and not flips["motion"] and not flips["bias"],
                task_changed=any(group["native"][k]["success"]!=group[s][k]["success"] for k in METHODS for s in SWAPS),
                interaction=counts)


def summarize(cs):
    return dict(n=len(cs),exclusive=sum(r["native_exclusive"] for r in cs),
                strict=sum(r["strict"] for r in cs),changed=sum(r["task_changed"] for r in cs),
                either_nonadditive=sum(any(r["interaction"][m]!=0 for m in METHODS) for r in cs),
                reversals={s:sum(r["full_reversals"][s] for r in cs) for s in SWAPS[1:]},
                nonadditive={m:sum(r["interaction"][m]!=0 for r in cs) for m in (*METHODS,"switch_advantage")})


def evaluate():
    protocol=read(ROOT/"protocol.json")
    for p,h in read(ROOT/"lock.json").items():assert digest(Path(p))==h
    for p,h in protocol["frozen"].items():assert digest(Path(p))==h
    assert read(directory(144,144,"native")/"audit.json")["archive_replication"]
    original=read(Path("outputs/ease_calibration_components_v1/results.json"))
    positive=[]
    for p in PAIRS[0]:
        template={}
        for k in SWAPS:
            m=donor(p) if k in ("motion","both") else p
            b=donor(p) if k in ("bias","both") else p
            r=next(r for r in original if (r["physical"],r["history"],r["motion"],r["bias"])==(p,p,m,b))
            template[k]=r|dict(case=142,body=1850103,seed=p)
        positive.append(contrast(template))
    assert all(r["strict"] for r in positive)
    save(ROOT/"case142_positive_control.json",positive)
    tasks=read(ROOT/"placements.json")
    assert all(t==read(BASE/"cases.json")[int(i)] for i,t in tasks.items())
    data={};cs=[]
    for i in PLACEMENTS:
        for s in SEEDS:
            group={k:read(directory(i,s,k)/"audit.json") for k in SWAPS}
            ref=group["native"]
            d=read(directory(i,donor(s),"native")/"audit.json")
            assert d["calibration"]["native"]==ref["calibration"]["donor"]
            assert d["calibration"]["native_records"]==ref["calibration"]["donor_records"]
            for swap,r in group.items():
                assert (r["case"],r["seed"],r["swap"],r["donor"])==(i,s,swap,donor(s))
                assert r["body"]==tasks[str(i)]["arm"]["seed"]
                assert r["physical_state"]==ref["physical_state"]
                assert r["calibration"]["native_records"]==ref["calibration"]["native_records"]
                assert r["calibration"]["native"]==ref["calibration"]["native"]
                assert r["calibration"]["donor"]==d["calibration"]["native"]
                for component in ("gram","cross","bias","history"):
                    foreign=(component=="bias" and swap in ("bias","both")) or (component in ("gram","cross") and swap in ("motion","both"))
                    expected=(d if foreign else ref)["calibration"]["initial"][component]
                    assert r["calibration"]["initial"][component]==expected
                data[i,s,swap]=r
            cs.append(contrast(group))
    pairs=[]
    for i in PLACEMENTS:
        for a,b in PAIRS:
            aa,bb=[next(r for r in cs if (r["case"],r["seed"])==(i,s)) for s in (a,b)]
            pairs.append(dict(case=i,body=aa["body"],pair=[a,b],strict_directions=int(aa["strict"])+int(bb["strict"]),
                              native_winners=[aa["winners"]["native"],bb["winners"]["native"]]))
    arms=sorted({r["body"] for r in cs})
    totals={s:{m:{metric:sum(r[m][metric] for r in data.values() if r["swap"]==s)
                for metric in ("success","collision")} for m in METHODS} for s in SWAPS}
    summary=dict(placements=len(PLACEMENTS),arms=len(arms),conditions=len(data),eligible=sum(r["eligible"] for r in data.values()),
                 overall=summarize(cs),by_arm={str(b):summarize([r for r in cs if r["body"]==b]) for b in arms},
                 by_sampling={name:summarize([r for r in cs if r["case"] in ids]) for name,ids in
                              (("broad",PLACEMENTS[::2]),("historical_disagreement",PLACEMENTS[1::2]))},
                 by_pair={str(pair):summarize([r for r in cs if r["seed"] in pair]) for pair in PAIRS},
                 per_swap=totals,reciprocal=sum(p["strict_directions"]==2 for p in pairs),
                 one_direction=sum(p["strict_directions"]==1 for p in pairs),
                 native_changed_by_placement=sum(len({r["winners"]["native"] for r in cs if r["case"]==i})>1 for i in PLACEMENTS),
                 native_opposite_by_placement=sum({"E120 only","Switch only"}<={r["winners"]["native"] for r in cs if r["case"]==i} for i in PLACEMENTS))
    save(ROOT/"comparisons.json",cs);save(ROOT/"reciprocal_pairs.json",pairs);save(ROOT/"summary.json",summary)
    save(ROOT/"outcomes.json",list(data.values()))
    selected={}
    for b in arms:
        for label in ("E120 only","Switch only","Both succeed","Both fail"):
            match=next((k for k,v in data.items() if v["body"]==b and v["eligible"] and winner(v)==label),None)
            if match:selected[match]=label
    for i in PLACEMENTS:
        first=next((r for r in cs if r["case"]==i and r["strict"]),None)
        if first:
            for k in SWAPS:selected[i,first["seed"],k]="Joint-only winner reversal"
    # Show a complete factorial group even when component sensitivity produces
    # ties instead of a winner reversal. Selection affects the gallery only.
    for b in arms:
        group=[r for r in cs if r["body"]==b]
        if any(r["strict"] for r in group):continue
        example=next((r for r in group if any(r["interaction"][m] for m in METHODS)),None)
        if example:
            for k in SWAPS:selected[example["case"],example["seed"],k]="Four-condition interaction example"
    for k in SWAPS:selected.setdefault((144,1902,k),"Fresh-seed example in technical report")
    save(ROOT/"video_selection.json",[dict(case=i,seed=s,swap=k,reason=reason) for (i,s,k),reason in selected.items()])
    plot(data,tasks)
    report(summary,cs,pairs,tasks)
    print(summary["overall"],summary["reciprocal"],len(selected),flush=True)


def plot(data,tasks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    labels=["Both fail","E120 only","Switch only","Both succeed"]
    colors=["#efded4","#b66c45","#416d94","#b8d7c4"]
    fig,axes=plt.subplots(2,4,figsize=(11,6.4),layout="constrained")
    for ax,i in zip(axes.flat,PLACEMENTS):
        grid=[[labels.index(winner(data[i,s,k])) for k in SWAPS] for s in SEEDS]
        ax.imshow(grid,vmin=-.5,vmax=3.5,cmap=ListedColormap(colors),aspect="auto")
        ax.set_xticks(range(4),["Native","Motion","Bias","Both"],rotation=25)
        ax.set_yticks(range(4),SEEDS)
        ax.set_title(f"Arm {tasks[str(i)]['arm']['seed']} · {i}",fontsize=10)
        for y,row in enumerate(grid):
            for x,v in enumerate(row):ax.text(x,y,["–","E","A","+"][v],ha="center",va="center",color="white" if v in (1,2) else "#223431")
    fig.suptitle("Completed placements by calibration ID (rows) and components exchanged (columns)")
    fig.legend([Patch(color=c) for c in colors],labels,loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(ROOT/"outcome_panel.png",dpi=155);plt.close(fig)


def report(s,cs,pairs,tasks):
    z=s["overall"];pa=sum(any(r["strict"] for r in cs if r["case"]==i) for i in PLACEMENTS);ba=sum(v["strict"]>0 for v in s["by_arm"].values())
    lines=["# E190 | Do calibrated motion and joint bias interact across fitting arms?","",
        f"The exact E189 winner reversal appeared in {z['strict']}/{z['n']} fixed physical starts ({z['strict']}/{z['exclusive']} with a sole native winner), on {pa}/{len(PLACEMENTS)} placements and {ba}/{s['arms']} arms. It appeared in both directions for {s['reciprocal']}/{len(pairs)} placement/seed-pair comparisons; {s['one_direction']} had it in one direction only. E120 remains the baseline.","",
        "## Design","",
        "Four simulated six-joint arms represent four axis families. Each arm supplied two fixed E185 pick-and-place tasks: its first broad placement and one historical controller disagreement. The original E189 arm is excluded. Each placement holds the physical parameters, home, initial cube position and target fixed across all runs. Calibration IDs 47 and 142 form the original pair; 1901 and 1902 form a fresh pair. The simulator RNG seed is 38000 plus the ID. Both IDs in each pair serve in turn as the physical recipient and the donor. There is no exchange between pairs.","",
        "After 32 probes, each fixed recipient gets its own components, the donor's calibrated motion statistics, the donor's six-joint bias, or both. Physical position, velocity, raw transition buffer and the recipient's probe record are identical across that group. A scratch simulation provides the donor components. Motion statistics continue updating; the assigned bias stays fixed. Each group retains the same E120 weights, bounded recovery, privileged geometry and contact protections, phase budgets and release logic. Both branches start with E120; the alternative switches permanently to analytical following three completed descent commands when eligible.","",
        f"All {s['conditions']} conditions were scored; {s['eligible']} reached the eligible checkpoint. An ineligible condition falls back to E120. A separate native case-144 run reproduced the archived E185 baseline and switch traces, controller logs and simulator states exactly. Each tested swap was verified against the independently run native donor and recipient. The selection and endpoints were locked before the simulations.","",
        "## Exact reversal and factorial interaction","",
        "A reversal requires that the native sole winner fails and the former loser succeeds. In the strict E189 pattern the joint swap reverses the winner while neither single swap does. Ties count in the all-start denominator. The placement/seed-pair unit tests whether the pattern repeats under reciprocal calibration. These are repeated, deterministic comparisons on four selected fitting arms.","",
        "| Fitting arm | Fixed starts | Sole native winner | Strict pattern | Any component changed task success | Non-additive E120 / switch |","|---|---:|---:|---:|---:|---:|"]
    for body,v in s["by_arm"].items():lines.append(f"| {body} | {v['n']} | {v['exclusive']} | {v['strict']} | {v['changed']} | {v['nonadditive']['E120']} / {v['nonadditive']['switch']} |")
    broad=s["by_sampling"]["broad"];challenging=s["by_sampling"]["historical_disagreement"]
    lines+=["",f"Component exchange changed task completion at {broad['changed']}/{broad['n']} broad-placement starts and {challenging['changed']}/{challenging['n']} starts selected from historical disagreements. As a scoring check, the identical strict rule recovers the two original E189 reversals with native raw history on the original arm. That positive control is excluded from the new panel."]
    lines+=["","| Calibration pair | Fixed starts | Sole native winner | Strict pattern | Motion-only reversals | Bias-only reversals | Joint reversals of any kind |","|---|---:|---:|---:|---:|---:|---:|"]
    for k,v in s["by_pair"].items():lines.append(f"| {k} | {v['n']} | {v['exclusive']} | {v['strict']} | {v['reversals']['motion']} | {v['reversals']['bias']} | {v['reversals']['both']} |")
    lines+=["",f"At {z['changed']}/{z['n']} starts at least one component exchange changed task success in at least one branch. On the binary task endpoint, the factorial interaction is success(both exchanged) − success(motion exchanged) − success(bias exchanged) + success(native). It was nonzero at {z['either_nonadditive']}/{z['n']} starts on {sum(v['either_nonadditive']>0 for v in s['by_arm'].values())}/{s['arms']} arms: {z['nonadditive']['E120']} starts for E120 and {z['nonadditive']['switch']} for the switch branch, with some overlap. This descriptive interaction on 0/1 success does not require a full reversal and can reflect threshold effects in the task. All signed per-start contrasts are saved in comparisons.json.","",
            f"With native calibration only, changing the seed changed the paired success category at {s['native_changed_by_placement']}/8 placements. At {s['native_opposite_by_placement']}/8, both sole winners occurred under different native seeds. The seed changes both the probe-end physical state and its inferred parameters; the within-start component comparisons isolate the latter.","",
            "| Components exchanged | E120 successes / 32 | Switch successes / 32 | E120 collision episodes | Switch collision episodes |","|---|---:|---:|---:|---:|"]
    for k,v in s["per_swap"].items():lines.append(f"| {k} | {v['E120']['success']} | {v['switch']['success']} | {v['E120']['collision']} | {v['switch']['collision']} |")
    lines+=["","![Outcome matrix across arms, placements and seeds](outcome_panel.png)","","## Placement-level results","",
            "| Arm | Placement | Initial cube XY (m) | Prior sampling | Sole native winners / 4 | Strict repetitions / 4 |",
            "|---|---:|---|---|---:|---:|"]
    for j,i in enumerate(PLACEMENTS):
        t=tasks[str(i)];v=summarize([r for r in cs if r["case"]==i])
        lines.append(f"| {t['arm']['seed']} | {i} | {t['xy'][0]:.4f}, {t['xy'][1]:.4f} | {'Broad' if j%2==0 else 'Historical disagreement'} | {v['exclusive']} | {v['strict']} |")
    lines+=["","## An individual factorial comparison","","At E185 placement 144 with fresh calibration ID 1902, initial cube position, calibration-end physical state and history are shared by the following four outcomes.","",
            "| Components exchanged with ID 1901 | E120 | Analytical switch | Pre-close cube drift, E120 / switch (mm) |","|---|---|---|---:|"]
    for swap in SWAPS:
        r=read(directory(144,1902,swap)/"audit.json");e,a=r["E120"],r["switch"]
        lines.append(f"| {swap} | {'Success' if e['success'] else 'Failure'} | {'Success' if a['success'] else 'Failure'} | {e['peak_mm']:.2f} / {a['peak_mm']:.2f} |")
    lines+=["","This panel tests reproducibility on named fitting placements. Shared seeds, correlated reciprocal swaps, historical enrichment and only two placements per arm limit population-level inference. The component transplants are experimental interventions using another calibration observation sequence. Task success under such a transplant does not itself specify a deployable selector.","",
            "[Synchronized videos](videos/index.html) · [Every paired outcome](outcomes.json) · [Factorial contrasts](comparisons.json) · [Both directions by seed pair](reciprocal_pairs.json)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def render_one(i,s,swap):
    f=directory(i,s,swap);r=read(f/"audit.json")
    videos.render(dict(case=i,baseline=r["E120"],policies={"after_3":{"outcome":r["switch"]}}),
                  replay_base=f,output_folder=ROOT/"videos",file_stem=f.name,
                  title=f"Placement {i} · Cal {s} · {swap}")


def render_child(rec):
    subprocess.run([sys.executable,"-m",__spec__.name,"one",str(rec["case"]),str(rec["seed"]),rec["swap"]],check=True)


def finish():
    entries=read(ROOT/"video_selection.json"); clips=[];s=read(ROOT/"summary.json")
    extra=ROOT/"historical_seeds";supp=read(extra/"summary.json");supp_status=read(extra/"status.json")
    assert supp_status["complete"]
    note=(f"The separate historical-seed check restored a verified sole native winner on each arm. "
          f"The strict reversal appeared in {supp['all']['strict']}/8 directions, including "
          f"{supp['known']['strict']}/4 selected historical starts. At placement 208, reads from donor "
          f"calibration 208 flipped the sole winner from the analytical switch to E120 when starting "
          f"from physical calibration 1902. The reverse swap preserved the analytical win. "
          f"The bidirectional E189 pattern appeared in {supp['reciprocal']}/4 supplementary pairs.")
    textpath=ROOT/"report.md";original=textpath.read_text(encoding="utf8")
    if "## Historical-seed sensitivity check" not in original:
        textpath.write_text(original+"\n## Historical-seed sensitivity check\n\n"+note+
                            " [Supplementary report](historical_seeds/report.md) · [Supplementary videos](historical_seeds/videos/index.html)\n",encoding="utf8")
    html=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E190 calibration panel</title><style>body{font:16px/1.5 system-ui;background:#142027;color:#eff4ef;max-width:1100px;margin:2rem auto;padding:0 1rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(435px,100%),1fr));gap:1rem}video{width:100%}figure{margin:0}a{color:#9adbd0}</style><h1>Calibration and task success across fitting arms</h1><p>Each clip shows the same placement and calibration intervention. Online E120 is on the left; the analytical switch is on the right. Zero labels the frame after the first candidate command.</p><a href="../report.md">Technical report</a>']
    for arm in s["by_arm"]:
        html.append(f"<h2>Arm {arm}</h2><section>")
        for rec in entries:
            i,seed,swap=rec["case"],rec["seed"],rec["swap"];f=directory(i,seed,swap);r=read(f/"audit.json")
            if str(r["body"])!=arm:continue
            v=read(ROOT/"videos"/(f.name+".json"))
            assert v["shown_states_verified"] and v["online"]==r["E120"] and v["switched"]==r["switch"]
            assert digest(ROOT/"videos"/v["file"])==v["sha256"]
            clips.append(v|rec|dict(body=r["body"],donor=donor(seed)))
            html.append(f'<figure><figcaption>Placement {i} · calibration {seed} · {swap} · {winner(r)}</figcaption><video controls preload="none" poster="{f.name}.jpg" src="{v["file"]}"></video></figure>')
        html.append("</section>")
    assert len(clips)==len(entries) and {c[k]["success"] for c in clips for k in ("online","switched")}=={True,False}
    html.append('<p><a href="../historical_seeds/videos/index.html">Historical-seed success and failure replays</a></p>')
    (ROOT/"videos/index.html").write_text("\n".join(html),encoding="utf8");save(ROOT/"videos/manifest.json",clips)
    for f in (__file__,videos.__file__):shutil.copy2(f,ROOT/"source"/Path(f).name)
    for f,h in read(ROOT/"lock.json").items():assert digest(Path(f))==h
    ledger=Path("outputs/ease_iteration_review_v1");title="## E190 cross-arm calibration component panel"
    total_videos=len(clips)+supp_status["videos"]
    section=title+"\n\n"+(ROOT/"report.md").read_text(encoding="utf8").split("\n\n")[1]+" "+note+f" Full results and {total_videos} paired replays in `{ROOT}`.\n"
    for f in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md"):
        if title not in f.read_text(encoding="utf8"):
            with f.open("a",encoding="utf8") as stream:stream.write("\n"+section)
    path=ledger/"WORKING_STATE.md";old=path.read_text(encoding="utf8")
    if title not in old:path.write_text("# Latest checkpoint: E190 complete\n\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(ledger/"studies.json")
    if not any(r["experiment"]=="E190" for r in studies):studies.append(dict(experiment="E190",folder=str(ROOT),report_exists=True,videos=total_videos));save(ledger/"studies.json",studies)
    save(ROOT/"status.json",dict(complete=True,primary_conditions=s["conditions"],supplementary_conditions=supp_status["paired_conditions"],paired_videos=total_videos,
        primary_rollouts=s["conditions"]+s["eligible"],supplementary_rollouts=supp_status["rollouts"],additional_archive_check_rollouts=2))
    files=[*ROOT.glob("*.*"),*(ROOT/"videos").glob("*"),*(ROOT/"source").glob("*"),*(ROOT/"runs").glob("*/audit.json")]
    save(ROOT/"result_hashes.json",{str(p.relative_to(ROOT)):digest(p) for p in files if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    if sys.argv[1]=="evaluate":evaluate()
    elif sys.argv[1]=="videos":
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(render_child,read(ROOT/"video_selection.json")))
    elif sys.argv[1]=="one":render_one(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    else:finish()
