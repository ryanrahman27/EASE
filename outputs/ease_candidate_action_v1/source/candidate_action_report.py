"""Summarize E186 ranking, paired decisions, uncertainty and replay evidence."""
import shutil
from pathlib import Path
import numpy as np
from .candidate_action_audit import BASE, OUT, MODELS, read, save, paths, digest, rank


def score_plot(contrast,pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.2,4.7),layout="constrained")
    order=list(MODELS)
    for rescue,color,label in [(False,"#b65f42","Switch lost E120 success"),(True,"#00786e","Clean rescue")]:
        group=[r for r in contrast if r["rescue"]==rescue]
        for n,r in enumerate(group):
            values=[pred[r["case"]][m] for m in order]
            ax.plot(range(3),values,color=color,alpha=.48,linewidth=1)
            ax.scatter(range(3),values,color=color,s=19,label=label if n==0 else None)
            if r["case"]==144:ax.annotate("Case 144",(2,values[2]),xytext=(-8,-1),textcoords="offset points",ha="right",color=color)
    ax.axhline(.10,color="#4b5360",ls="--",lw=1.2,label="Switch threshold")
    ax.set_xticks(range(3),["Motion history","+ Tool-to-goal error","+ Candidate commands"])
    ax.set_ylabel("Predicted difference in task success")
    ax.set_title("Held-arm scores for six rescues and eighteen harmful switches")
    ax.legend(frameon=False,loc="upper left")
    fig.savefig(OUT/"candidate_scores.png",dpi=165);plt.close(fig)


def paired_intervals(rows,pred):
    bodies=sorted({r["body"] for r in rows}); n=len(bodies)
    rng=np.random.default_rng(186)
    counts=rng.multinomial(n,[1/n]*n,size=20000)
    positives=[r for r in rows if r["rescue"]]; negatives=[r for r in rows if r["gain"]<0]
    def weights(selected):
        return counts[:,[bodies.index(r["body"]) for r in selected]]
    wp,wn=weights(positives),weights(negatives)
    den=wp.sum(1)*wn.sum(1); defined=den>0
    def aucs(col):
        diff=np.subtract.outer([pred[r["case"]][col] for r in positives],[pred[r["case"]][col] for r in negatives])
        num=((wp@((diff>0)+0.5*(diff==0)))*wn).sum(1)
        return num[defined]/den[defined]
    def interval(x):return np.percentile(x,[2.5,97.5]).tolist()
    def task_delta(body):
        return sum(r["gain"] for r in rows if r["body"]==body and pred[r["case"]]["history_actions"]>.10)
    return dict(draws=len(counts),defined_rank_draws=int(defined.sum()),
                action_minus_history_auc=interval(aucs("history_actions")-aucs("history")),
                action_minus_state_auc=interval(aucs("history_actions")-aucs("history_state")),
                action_minus_online_success_pp=interval(100*(counts@[task_delta(b) for b in bodies])/
                                                       (counts@[sum(r["body"]==b for r in rows) for b in bodies])))


def trajectory_detail(r):
    k=r["step"]; traces=[]
    for folder,stem in paths(r["case"]):
        traces.append(read(folder/"trials"/(stem+".json"))["trace"])
    assert traces[0][:k]==traces[1][:k]
    xy=np.array(read(BASE/"cases.json")[r["case"]]["xy"])
    details={}
    for h in (1,3,6,10):
        dist=[np.linalg.norm(np.array(t[k+h-1]["position"][:2])-xy) for t in traces]
        details[str(h)]=1000*(dist[0]-dist[1])
    return details


def main():
    summary=read(OUT/"summary.json"); contrast=read(OUT/"contrast_cases.json")
    allrows=[read(OUT/"rows"/f"{i}.json") for i in range(384)]
    pred={p["case"]:p["scores"] for p in read(OUT/"arm_predictions.json")}
    ci=paired_intervals(allrows,pred)
    save(OUT/"arm_bootstrap.json",ci)
    detail={r["case"]:trajectory_detail(r) for r in contrast}
    save(OUT/"observed_motion.json",detail)
    score_plot(contrast,pred)
    help_cases=[r for r in contrast if r["rescue"]]; harms=[r for r in contrast if r["gain"]<0]
    lines=["# E186 | Do candidate commands identify when to switch estimators?","",
           "## Finding","",
           "Both estimators favored switching on placement 144. Comparing candidate commands improved the ranking of rescues versus harms across held-out fitting arms. The fixed rule rescued case 144, missed the other five clean rescues, and had no net task gain in the later-placement replay. E120 remains the reference controller.","",
           "## Placement 144","",
           "After three completed descent commands, the tool was 130.2 mm laterally from the descent target. Over the preceding three commands the online and analytical motion prediction errors were 1.58 mm and 0.67 mm RMS, respectively. At the decision, the frozen protection layer changed the E120 joint command by 0.0847 rad in Euclidean norm. The analytical command passed through unchanged. The resulting candidates pointed about 71° apart in joint space. Scoring both candidates with the E120 map predicted 20.4 mm less remaining lateral error under the switch. The analytical map predicted 35.4 mm less. The saved first transition showed a 12.3 mm advantage. The online branch eventually displaced the cube 74.7 mm and failed. The switched branch completed the placement with less than 0.001 mm peak pre-close drift.","",
           "## Paired design","",
           "We reused all 384 E185 fitting placements on 16 six-joint arms. For each we checked identical pre-action joint and full simulation state, goal, frozen bias and estimator sufficient statistics. Both protected joint commands were available at the same decision. The observed outcomes are full continuations with E120 or with a permanent switch to the analytical estimator. Later behavior can contribute to the outcome. The task, interaction budgets and privileged geometry/recovery are inherited from E185. No simulator step is used to produce features for the selector.","",
           "The history control has six early-motion features. The state control adds measured lateral and signed vertical tool-to-goal error. The action model also adds the joint-command gap, cosine distance, signed norm and projection differences, and the difference in predicted remaining lateral and vertical error for each of the two estimated Jacobians. Both estimators score both bias-corrected candidate commands. Geometry enters indirectly through the frozen controller's proposals. Outcome labels use cube state. All models use the same standardized ridge objective, task-success difference target (+1, 0, −1), training placements including ties, penalty of 10 and switch threshold of 0.10. This target differs from the E185 push-prevention gate. Predictions for each arm exclude its own placements.","",
           "The enriched contrast contains all six E185 missed rescues where switching prevented an early push, completed the task and avoided forbidden collision, and all 18 E120 successes lost by switching at this checkpoint. Five other task wins count toward overall success but fall outside the strict clean-rescue definition. Both-direction comparisons below use the full matched baseline. Later-round results are a retrospective replay with all model fitting restricted to rounds one and two and other bodies.","",
           "| Evaluation | Decision inputs | Switches | Task success | Wins / losses vs E120 | Clean rescues | Collision episodes | New pushes | Contrast AUROC | Average precision |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names={"online":"E120","always":"Always switch","history":"History","history_state":"History + tool-to-goal error","history_actions":"History + tool-to-goal error + candidates"}
    for scheme,label in [("arm","All 384"),("later","Later 128")]:
        for m,v in summary[scheme].items():
            lines.append(f"| {label} | {names[m]} | {v['switches']} | {v['success']}/{v['n']} | {v['wins']} / {v['losses']} | {v['rescues']}/{v['positives']} | {v['collisions']} | {v['new_push']} | {v['auc']:.3f} | {v['average_precision']:.3f} |")
    same=summary["arm"]["history_actions"]["within_shared_arm_auc"]
    excluding={name:rank([pred[r["case"]][name] for r in help_cases if r["case"]!=144],[pred[r["case"]][name] for r in harms]) for name in MODELS}
    save(OUT/"excluding_case144.json",excluding)
    lo,hi=ci["action_minus_online_success_pp"];a,b=ci["action_minus_state_auc"]
    lines+=["",f"On these 24 contrast cases, average precision for a constant score is 0.25. Excluding case 144, AUROC was {excluding['history_actions']:.3f} for the action model, {excluding['history_state']:.3f} for the state control and {excluding['history']:.3f} for history alone. The six rescues came from {len(set(r['body'] for r in help_cases))} arms. Only one arm contributed both a clean rescue and a lost success. On that arm all three models had the same concordance, {same:.3f}. The pooled ranking may therefore reflect differences between bodies or placements. Nearby placement samples are correlated.",
            "",f"A paired whole-arm bootstrap with fixed cross-fitted scores gave a descriptive 95% interval of {a:+.3f} to {b:+.3f} for the action-minus-state AUROC difference and {lo:+.2f} to {hi:+.2f} percentage points for the task-success difference versus E120. The ranking interval used {ci['defined_rank_draws']} of 20,000 resamples with both kinds of outcomes. These intervals omit model-refitting uncertainty.",
            "","## Which placements looked different?","",
            "Positive lateral advantage means the analytical command leaves the tool closer to the common descent target. The two predicted columns are available before execution. The observed columns are diagnostic measurements after one or ten commands and never enter the gate. After ten commands the trajectories may already have diverged substantially. A score above 0.10 switches.","",
            "| Outcome of switching | Case | Body | Joint gap (rad) | Predicted XY advantage, E120 / analytical (mm) | Observed XY advantage, 1 / 10 commands (mm) | Action score |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in help_cases+harms:
        i=r["case"]; f=r["features"]; d=detail[i]
        lines.append(f"| {'Clean rescue' if r['rescue'] else 'Lost success'} | {i} | {r['body']} | {f['joint_gap_rad']:.3f} | {f['xy_advantage_online_mm']:.2f} / {f['xy_advantage_analytical_mm']:.2f} | {d['1']:.2f} / {d['10']:.2f} | {pred[i]['history_actions']:.3f} |")
    lines+=["","Cases 208 and 282 illustrate a different failure mode. Both Jacobians slightly favored E120 laterally on the first command, yet the analytical continuation eventually rescued both placements. On case 162 both maps favored the analytical candidate laterally and switching lost a successful placement. A one-step lateral score alone leaves both kinds of error.","",
            "## Publication assessment","",
            "The current evidence supports a simulation study of when learned and analytical controllers diverge during contact-rich transfer. In E181, the prospective 12-arm evaluation gave 34/48 successes for online E120, 35/48 for analytical and 32/48 for calibration-only E120 with matched protections. The paired body-level intervals included zero for both comparisons. E186 identifies a candidate-action signal on a previously inspected fitting cohort. A performance claim for learned adaptation needs a frozen policy evaluated on fresh arms, paired against analytical and history controls under equal budgets, with enough independent bodies to resolve a task-success difference of practical interest. An additional axis family or named arm would test breadth. The current experiments use simulated privileged geometry and contact protections.",
            "","[Synchronized success and failure videos](videos/index.html) · [Placement 144](videos/case_144.mp4) · [Scores](summary.json) · [Case-level commands](contrast_cases.json) · [Body-level intervals](arm_bootstrap.json)"]
    lines.insert(lines.index("## Which placements looked different?")+2,"![Paired model scores for rescue and harm cases](candidate_scores.png)\n")
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    shutil.copy2(__file__,OUT/"source"/Path(__file__).name)
    print(ci)


def finish():
    manifest=read(OUT/"videos/manifest.json")
    assert len(manifest)==24 and {r["online"]["success"] for r in manifest}=={True,False}
    for r in manifest:
        assert r["shown_states_verified"] and r["prefix_steps_verified"]>0
        assert r["online"]["success"]!=r["switched"]["success"]
        assert digest(OUT/"videos"/r["file"])==r["sha256"]
    protocol=read(OUT/"protocol.json")
    for f,h in {**protocol["frozen"],**protocol["inputs"]}.items():
        assert digest(Path(f))==h
    ledger=Path("outputs/ease_iteration_review_v1")
    title="## E186 candidate commands at the early-descent switch"
    section=title+"\n\nOn all 384 E185 placements, the action-aware selector completed 242 tasks versus 241 for E120. On the later 128, with fits limited to earlier placements on other bodies, it completed 69 versus 70. Among six clean rescues and eighteen lost successes the held-arm AUROC was 0.778 with candidate commands, 0.481 for motion history and tool-to-goal error, and 0.269 for history alone. Only case 144 crossed the switching threshold among the six rescues. E120 and recovery remain frozen. All 24 outcome contrasts have synchronized video pairs in `outputs/ease_candidate_action_v1/videos/index.html`. See `outputs/ease_candidate_action_v1/report.md`.\n"
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md"):
        if title not in p.read_text(encoding="utf8"):
            with p.open("a",encoding="utf8") as f:f.write("\n"+section)
    p=ledger/"WORKING_STATE.md"
    if title not in p.read_text(encoding="utf8"):
        p.write_text("# Latest checkpoint: E186 complete\n\n"+section+"\n---\n"+p.read_text(encoding="utf8"),encoding="utf8")
    studies=read(ledger/"studies.json")
    if not any(s["experiment"]=="E186" for s in studies):
        studies.append(dict(experiment="E186",folder=str(OUT),report_exists=True,videos=24));save(ledger/"studies.json",studies)
    save(OUT/"status.json",dict(complete=True,matched_placements=384,clean_rescues=6,harmful_switches=18,paired_videos=len(manifest)))
    save(OUT/"artifact_hashes.json",{str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="artifact_hashes.json"})


if __name__=="__main__":
    import sys
    main()
    if sys.argv[1:]==["finish"]:finish()
