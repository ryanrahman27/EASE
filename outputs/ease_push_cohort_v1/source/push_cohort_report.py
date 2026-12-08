"""Body-excluded prediction and paired policy evaluation for E185."""
import sys
import shutil
from pathlib import Path
import numpy as np
from .push_cohort import ROOT,BASE,coverage,data,prevention,read,save,fingerprint
from .descent_history_report import utility,preserved,auc


def average_precision(y,score):
    y=np.array(y,bool);score=np.array(score)
    if not y.any():return None
    previous=0;area=0.
    for threshold in np.unique(score)[::-1]:
        selected=score>=threshold
        tp=int(y[selected].sum())
        area+=(tp-previous)*tp/selected.sum()
        previous=tp
    return float(area/y.sum())


def scores(rows):
    saved=[]
    for k in (3,6):
        eligible=[r for r in rows if r["eligible"] and r["checkpoint"]==k]
        for body in sorted({r["body"] for r in eligible}):
            train=[r for r in eligible if r["body"]!=body]
            test=[r for r in eligible if r["body"]==body]
            x=np.array([r["x"] for r in train])
            y=np.array([[utility(r["switched"])-utility(r["baseline"]),int(prevention(r)),int(r["baseline"]["peak_mm"]>1)] for r in train])
            avg=x.mean(0);sd=x.std(0);sd[sd<1e-10]=1.
            z=(x-avg)/sd;intercept=y.mean(0)
            coef=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-intercept))
            threshold=max(0.,float(np.quantile((z@coef+intercept)[:,1],.9)))
            for r in test:
                gain,prevent,risk=(np.asarray(r["x"])-avg)/sd@coef+intercept
                r.update(gain=float(gain),prevent=float(prevent),risk=float(risk),threshold=threshold)
            saved.append(dict(body=body,k=k,n_train=len(train),mean=avg.tolist(),scale=sd.tolist(),coef=coef.tolist(),
                              intercept=intercept.tolist(),prevent_threshold=threshold,training_bodies=sorted({r["body"] for r in train})))
    save(ROOT/"fold_models.json",saved)


def totals(cases,method):
    chosen=[c["policies"][method] for c in cases]
    return dict(n=len(cases),switches=sum(r["k"]>0 for r in chosen),prevented=sum(r["prevention"] for r in chosen),
                before_motion_switches=sum(r["k"]>0 and r["before_motion"] for r in chosen),
                success=sum(r["outcome"]["success"] for r in chosen),collision=sum(r["outcome"]["collision"] for r in chosen),
                preserved_success=sum(preserved(r["outcome"]) for r in chosen),
                introduced_push=sum(c["baseline"]["peak_mm"]<=1 and r["outcome"]["peak_mm"]>1 for c,r in zip(cases,chosen)),
                wins=sum(not c["baseline"]["success"] and r["outcome"]["success"] for c,r in zip(cases,chosen)),
                losses=sum(c["baseline"]["success"] and not r["outcome"]["success"] for c,r in zip(cases,chosen)))


def evaluate():
    tasks=read(ROOT/"cases.json")
    rows=sorted(data(),key=lambda r:(r["case"],r["checkpoint"]))
    assert [(r["case"],r["checkpoint"]) for r in rows]==[(i,k) for i in range(len(tasks)) for k in (3,6)]
    scores(rows)
    save(ROOT/"held_body_predictions.json",rows)
    cases=[]
    for i,task in enumerate(tasks):
        rr=rows[2*i:2*i+2];base=rr[0]["baseline"]
        assert base==rr[1]["baseline"]
        candidates={r["checkpoint"]:r for r in rr if r["eligible"]}
        choices=dict(online=None,after_3=candidates.get(3),after_6=candidates.get(6),
            utility_gate=next((r for r in candidates.values() if r["gain"]>.10),None),
            prevention_gate=next((r for r in candidates.values() if r["prevent"]>r["threshold"]),None))
        positive=[r for r in candidates.values() if prevention(r)]
        pol={m:dict(k=r["checkpoint"] if r else 0,prevention=bool(r and prevention(r)),before_motion=bool(r and r["pre_peak_mm"]<=1e-6),
                   outcome=r["switched"] if r else base) for m,r in choices.items()}
        cases.append(dict(case=i,body=task["arm"]["seed"],family=task["arm"]["family"],round=task["round"],
            anchor=task["anchor"],baseline=base,opportunity=bool(positive),useful_checkpoints=[r["checkpoint"] for r in positive],policies=pol))
    save(ROOT/"paired.json",cases)
    groups={"all":cases,"broad":[c for c in cases if c["anchor"] is None],"near_push":[c for c in cases if c["anchor"] is not None]}
    methods=list(cases[0]["policies"])
    metrics={g:{m:totals(cc,m) for m in methods} for g,cc in groups.items() if cc}
    ranking=[]
    for g,cc in groups.items():
        ids={c["case"] for c in cc}
        if not ids:continue
        for k in (3,6):
            subset=[r for r in rows if r["case"] in ids and r["eligible"] and r["checkpoint"]==k and r["pre_peak_mm"]<=1e-6]
            for key,y in (("prevent",[prevention(r) for r in subset]),("risk",[r["baseline"]["peak_mm"]>1 for r in subset]),
                          ("gain",[utility(r["switched"])>utility(r["baseline"]) for r in subset])):
                s=[r[key] for r in subset]
                ranking.append(dict(group=g,k=k,target=key,n=len(y),positive=sum(y),prevalence=float(np.mean(y)),
                                    auc=auc(y,s),ap=average_precision(y,s)))
    # Conditional diagnostic only. At inference time the gate cannot know that
    # E120 would go on to push the cube.
    conditional=[]
    for k in (3,6):
        pushed=[r for r in rows if r["checkpoint"]==k and r["eligible"] and r["pre_peak_mm"]<=1e-6 and r["baseline"]["peak_mm"]>1]
        y=[prevention(r) for r in pushed]
        pred=[r["prevent"] for r in pushed]
        conditional.append(dict(k=k,n=len(y),positive=sum(y),prevalence=float(np.mean(y)),auc=auc(y,pred),ap=average_precision(y,pred)))
    bodies=sorted({c["body"] for c in cases})
    per_body={str(b):{m:totals([c for c in cases if c["body"]==b],m) for m in methods} for b in bodies}
    random_reference={}
    # Permute the realized gate choices only among cases with the same body,
    # sampling stratum and switch eligibility. This retains switching frequency.
    for method in ("utility_gate","prevention_gate"):
        strata={}
        for c in cases:
            rs=rows[2*c["case"]:2*c["case"]+2]
            key=(c["body"],c["anchor"] is None,tuple(r["checkpoint"] for r in rs if r["eligible"]))
            strata.setdefault(key,[]).append(c)
        simulated=np.zeros(2000)
        rng_null=np.random.default_rng(18501)
        for group in strata.values():
            choices=np.array([c["policies"][method]["k"] for c in group])
            reassigned=rng_null.permuted(np.broadcast_to(choices,(2000,len(group))),axis=1)
            for idx,c in enumerate(group):
                simulated+=np.isin(reassigned[:,idx],c["useful_checkpoints"])
        random_reference[method]=dict(mean=float(simulated.mean()),interval=np.percentile(simulated,[2.5,97.5]).tolist(),
                                      observed=metrics["all"][method]["prevented"])
    rng=np.random.default_rng(185)
    draws=rng.integers(len(bodies),size=(20000,len(bodies)))
    intervals={}
    for m in ["utility_gate","prevention_gate"]:
        intervals[m]={}
        for key in ("success","preserved_success"):
            delta=np.array([per_body[str(b)][m][key]-per_body[str(b)]["online"][key] for b in bodies])
            n=np.array([per_body[str(b)][m]["n"] for b in bodies])
            q=100*delta[draws].sum(1)/n[draws].sum(1)
            intervals[m][key]=np.percentile(q,[2.5,97.5]).tolist()
    cov=coverage(rows)
    summary=dict(coverage=cov,bodies=len(bodies),placements=len(cases),eligible_branches=sum(r["eligible"] for r in rows),
                 groups=metrics,rankings=ranking,paired_cluster_intervals_pp=intervals,per_body=per_body,
                 matched_switch_count_reference=random_reference,within_baseline_push_ranking=conditional)
    save(ROOT/"summary.json",summary)
    lines=["# E185 | Predicting useful switches on a larger fitting cohort","",
        f"We evaluated {len(cases)} placements on {len(bodies)} newly generated six-joint fitting arms from four axis families. E120 controlled every approach. Full paired continuations either kept E120 online or switched permanently to analytical after three or six completed descent commands. Eligible branches exactly reproduced the baseline state and task history through the decision. All methods used the frozen E180 recovery, collision protections, probe and release rules and phase budgets.","",
        f"Peak pre-close XY displacement exceeded 1 mm in {cov[0]} placements on {cov[1]} arms. At least one switch before detectable cube motion prevented the push and completed the placement without collision on {cov[2]} placements on {cov[3]} arms. Counts are unique placements. The exploratory coverage target was 24 pushes on six arms and eight useful preventions on four arms.","",
        "Each gate sees six measured joint/tool-motion features and excludes all placements from the evaluation body when fitting, scaling and calibrating the threshold. The utility gate follows E184. The prevention gate fits ridge regression to the explicit binary prevention label and switches above the training fold's 90th score percentile and zero. Both take the first qualifying checkpoint. Baseline push risk is evaluated separately. Cube state supplies outcome labels only. The recovery controller retains its original privileged inputs.","",
        "| Placement set | Policy | Switches | Task successes | Collision episodes | Preserved successes | Useful preventions | New pushes |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for g,mm in metrics.items():
        for m,z in mm.items():
            lines.append(f"| {g} ({z['n']}) | {m} | {z['switches']} | {z['success']} | {z['collision']} | {z['preserved_success']} | {z['prevented']} | {z['introduced_push']} |")
    ref=random_reference["prevention_gate"]
    lines+=["","Preserved successes require task completion and at most 1 mm peak drift before close. Useful preventions additionally require a baseline push, no prior sampled movement above 0.000001 mm at decision time, and a collision-free switched completion. XY drift is sampled every 40 ms. A missed opportunity can still be a successful online placement.","",
            f"The prevention gate caught {ref['observed']} usable opportunities. A descriptive timing reference shuffled its exact decisions among placements within each arm, sampling stratum and eligibility pattern. Across 2,000 shuffles the mean was {ref['mean']:.2f} preventions (central 95% range {ref['interval'][0]:g} to {ref['interval'][1]:g}).","",
            "| Placement set | Completed commands | Target | Positives / pre-motion decisions | Prevalence | Average precision | AUROC |","|---|---:|---|---:|---:|---:|---:|"]
    def fmt(x):return "undefined" if x is None else f"{x:.3f}"
    for r in ranking:lines.append(f"| {r['group']} | {r['k']} | {r['target']} | {r['positive']} / {r['n']} | {fmt(r['prevalence'])} | {fmt(r['ap'])} | {fmt(r['auc'])} |")
    lines.extend(["","Among placements where E120 later pushed the cube, does the held-arm score identify the placements where switching helps? This retrospective subset tests whether the score conveys information beyond flagging future pushes. The running gate has no access to this subset label.","",
                  "| Commands | Useful switches / pre-motion decisions with a future push | Prevalence | Average precision | AUROC |","|---:|---:|---:|---:|---:|"])
    for r in conditional:
        lines.append(f"| {r['k']} | {r['positive']} / {r['n']} | {fmt(r['prevalence'])} | {fmt(r['ap'])} | {fmt(r['auc'])} |")
    lines+=["","Rankings pool held-body predictions at one checkpoint. Prevalence is the no-information reference for average precision. Neighbor placements sampled around prior fitting pushes are correlated and outcome-enriched. Broad and enriched placement results are shown separately. The two decision checkpoints share a baseline episode. Repeated placements and checkpoints should not be counted as independent arms. Body-bootstrap intervals in summary.json describe paired differences for the fitted predictions. These fitting results support exploratory conclusions on the sampled distribution.","",
            "## Size of the baseline push","",
            "| Minimum baseline peak drift | Placements | Bodies | Successful prevention to ≤1 mm available | Captured by prevention gate |",
            "|---|---:|---:|---:|---:|"]
    for threshold in (1,5,8):
        relevant=[c for c in cases if c["baseline"]["peak_mm"]>threshold]
        lines.append(f"| >{threshold} mm | {len(relevant)} | {len({c['body'] for c in relevant})} | {sum(c['opportunity'] for c in relevant)} | {sum(c['policies']['prevention_gate']['prevention'] for c in relevant)} |")
    gates=metrics["all"]
    selected=gates["prevention_gate"]
    helped=[c for c in cases if c["opportunity"]]
    baseline_completed=sum(c["baseline"]["success"] for c in helped)
    lines.extend(["",f"Of the {len(helped)} placements with a useful prevention available, E120 already completed {baseline_completed} despite moving the cube. Switching could rescue the pick-and-place task itself in the other {len(helped)-baseline_completed}. Across all placements, the prevention gate gained {selected['wins']} task completions and lost {selected['losses']} relative to E120."])
    lines.extend(["","## Collection rounds","","| Round | Arms | Placements | Near a previous push | Baseline pushes | Useful preventions available |",
                  "|---|---:|---:|---:|---:|---:|"])
    for index in sorted({c["round"] for c in cases}):
        sample=[c for c in cases if c["round"]==index]
        lines.append(f"| {index+1} | {len({c['body'] for c in sample})} | {len(sample)} | {sum(c['anchor'] is not None for c in sample)} | {sum(c['baseline']['peak_mm']>1 for c in sample)} | {sum(c['opportunity'] for c in sample)} |")
    fpath=ROOT/"forward_summary.json"
    if fpath.exists():
        forward=read(fpath)
        lines.extend(["","## Forward placement check","",
            f"After round two and before round-three switch outcomes, we locked supplementary coefficients using the first 256 placements and excluding the arm being evaluated. This third round contains {forward['n']} placements and {forward['opportunities']} useful prevention opportunities. Placement enrichment follows earlier local observations on the same fitting arms.",
            "","| Method | Switches | Preventions | Successes | Collision episodes | Preserved successes |",
            "|---|---:|---:|---:|---:|---:|"])
        for m in ("online","utility","prevention"):
            v=forward[m]
            lines.append(f"| {m} | {v['selected']} | {v['caught']} | {v['success']} | {v['collision']} | {v['preserved']} |")
        lines[2:2]=[
            f"**Result.** The three-command analytical switch prevented {gates['after_3']['prevented']} of {len(helped)} recoverable pushes, but unconditional switching introduced {gates['after_3']['introduced_push']} pushes elsewhere. The history gate captured {selected['prevented']} opportunities and rescued {selected['wins']} failed tasks. Its score on placements with a later push ranked helpful switches with AUROC {conditional[0]['auc']:.2f} at three commands (chance is 0.50). When frozen after round two, it found {forward['prevention']['caught']} of {forward['opportunities']} opportunities in the next round. The current early-history features and gate do not support a reliable switching decision on other fitting arms. E120 remains the baseline.",
            ""]
    # Retain novelty evidence for every generated arm against the study datasets
    # that supplied templates or measured earlier prospective outcomes.
    from .push_cohort import study
    def signature(arm):
        return (arm["family"],tuple(arm["lengths"]),tuple(arm["masses"]),arm["strength"],arm["damping"])
    prior_files=[study.FIT/"cases.json",study.control.ROOT/"cases.json",
                 Path("outputs/ease_unseen_estimator_v1/cases.json"),Path("outputs/ease_direction_novelaxis_v1/cases.json")]
    previous=[t["arm"] for path in prior_files for t in read(path)]
    new=[b["arm"] for b in read(ROOT/"bodies.json")]
    assert len({signature(a) for a in new})==len(new)
    assert not {signature(a) for a in new}.intersection(map(signature,previous))
    assert not {a["seed"] for a in new}.intersection(a["seed"] for a in previous)
    save(ROOT/"body_audit.json",dict(new_arms=len(new),sources=[str(p) for p in prior_files],unique_parameters=True,
            no_seed_or_parameter_overlap=True,axis_families=sorted({a["family"] for a in new})))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    for b in bodies:
        sample=[c for c in cases if c["body"]==b]
        vals=[sum(c["baseline"]["peak_mm"]>1 for c in sample),sum(c["opportunity"] for c in sample),sum(c["policies"]["prevention_gate"]["prevention"] for c in sample)]
        x=bodies.index(b)
        for j,(value,label,col) in enumerate(zip(vals,("E120 pushes","Preventions available","Preventions selected"),("#bec9d4","#42779d","#195b44"))):
            ax.bar(x+.24*(j-1),value,width=.24,color=col,label=label if x==0 else None)
    ax.set_xticks(range(len(bodies)),[str(b)[-3:] for b in bodies],rotation=45)
    ax.set_xlabel("Fitting arm (last three digits of body seed)")
    ax.set_ylabel("Distinct placements");ax.set_title("Which arms contributed preventable cube pushes?")
    ax.legend();fig.savefig(ROOT/"arm_counts.png",dpi=150);plt.close(fig)
    lines+=["","![Pushes and preventions by fitting arm](arm_counts.png)","","[Paired results](paired.json) · [Summary and per-arm results](summary.json) · [Success and failure videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    select_videos(cases,rows)
    print(cov,metrics["all"],flush=True)


def select_videos(cases,rows):
    examples={}
    for r in rows:
        if not r["eligible"]:continue
        c=cases[r["case"]];base=c["baseline"];sw=r["switched"]
        selected=c["policies"]["prevention_gate"]["k"]==r["checkpoint"]
        if prevention(r):category="gate_prevention" if selected else "missed_prevention"
        elif selected and base["success"] and not sw["success"]:category="gate_lost_success"
        elif base["peak_mm"]>1 and sw["peak_mm"]<=1 and not sw["success"]:category="push_prevented_task_failed"
        elif sw["collision"] and not base["collision"]:category="introduced_collision"
        elif selected and base["peak_mm"]<=1 and sw["peak_mm"]>1:category="introduced_push"
        elif not base["success"] and sw["success"]:category="task_rescue"
        elif sw["success"] and base["success"]:category="both_success"
        elif not sw["success"] and not base["success"]:category="both_fail"
        else:continue
        examples.setdefault(category,r)
    for sub in ("states","trials"):(ROOT/sub).mkdir(exist_ok=True)
    prior_records=ROOT/"video_records.json"
    videos={f"{v['case']}_{v['method']}_frozen_bias":v for v in read(prior_records)} if prior_records.exists() else {}
    for category,r in examples.items():
        case=r["case"];k=r["checkpoint"];c=cases[case]
        for method,folder,source in (("online",BASE,"e120_ensemble"),(f"after_{k}",ROOT/f"case_{case}"/f"after_{k}",f"after_{k}")):
            stem=f"{case}_{method}_frozen_bias"
            for ext,sub in (("xml","states"),("npz","states"),("json","trials")):
                shutil.copy2(folder/sub/f"{case}_{source}_frozen_bias.{ext}",ROOT/sub/f"{stem}.{ext}")
            videos[stem]=dict(case=case,mode="frozen_bias",method=method,reason=category,
                    gate_selected=c["policies"]["prevention_gate"]["k"]==(0 if method=="online" else k))
    save(ROOT/"video_records.json",list(videos.values()))


def finish():
    manifest=read(ROOT/"videos/manifest.json")["videos"]
    assert len(manifest)==len(read(ROOT/"video_records.json")) and {v["success"] for v in manifest}=={True,False}
    for v in manifest:assert v["all_saved_states_match_trace"] and fingerprint(ROOT/"videos"/v["file"])==v["sha256"]
    for p,h in {**read(ROOT/"locked.json"),**read(ROOT/"protocol.json")["weights"]}.items():assert fingerprint(p)==h
    for p,h in read(ROOT/"locked.json").items():
        if Path(p).suffix==".py":
            assert fingerprint(Path(__file__).with_name(Path(p).name))==h
    s=read(ROOT/"summary.json");z=s["groups"]["all"];cov=s["coverage"]
    section=f"\n## E185 expanded six-joint fitting cohort\n\n{len(read(ROOT/'bodies.json'))} bodies; {s['placements']} placements. E120 {z['online']['success']} successes. Baseline pushes {cov[0]} on {cov[1]} arms; paired useful preventions possible on {cov[2]} placements on {cov[3]} arms. Held-body prevention gate caught {z['prevention_gate']['prevented']} and achieved {z['prevention_gate']['success']} successes. Frozen recovery. Report: `{ROOT}/report.md`.\n"
    fwd=read(ROOT/"forward_summary.json")
    section+=f"\nThe model locked after round two found {fwd['prevention']['caught']} of {fwd['opportunities']} opportunities in the final {fwd['n']} placements. It completed {fwd['prevention']['success']} tasks compared with {fwd['online']['success']} for E120. Keep online E120 as the reference controller.\n"
    review=Path("outputs/ease_iteration_review_v1")
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),review/"report.md"):
        if "## E185 expanded " not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write(section)
    p=review/"WORKING_STATE.md";old=p.read_text(encoding="utf8")
    if not old.startswith("# Latest checkpoint: E185"):p.write_text("# Latest checkpoint: E185 complete\n"+section+"\n---\n"+old,encoding="utf8")
    studies=read(review/"studies.json")
    if not any(x["experiment"]=="E185" for x in studies):
        studies.append(dict(experiment="E185",folder=str(ROOT),report_exists=True,videos=len(manifest)));save(review/"studies.json",studies)
    shutil.copy2(__file__,ROOT/"source"/Path(__file__).name)
    forward_script=Path(__file__).with_name("push_forward_check.py")
    shutil.copy2(forward_script,ROOT/"source"/forward_script.name)
    save(ROOT/"status.json",dict(complete=True,placements=s["placements"],switch_branches=s["eligible_branches"],videos=len(manifest),coverage=cov))
    paths=[p for p in ROOT.iterdir() if p.is_file() and p.name!="result_hashes.json"]
    paths.extend((ROOT/"source").glob("*.py"))
    paths.extend(ROOT/"videos"/name for name in ("index.html","manifest.json","file_hashes.json"))
    save(ROOT/"result_hashes.json",{str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(paths)})


if __name__=="__main__":finish() if sys.argv[1:]==["finish"] else evaluate()
