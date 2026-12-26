"""Verify every E212 placement, pool matched outcomes, and render the locked video selection."""
import csv
from itertools import combinations
from pathlib import Path
import shutil

import numpy as np

from . import joint5_fresh_placements as panel
from .grasp_comparison_videos import render,gallery

ROOT=panel.ROOT
MODES=panel.MODES
read,save,digest=panel.base.read,panel.base.save,panel.base.digest
LABELS=dict(native="Native E120",excitation="Own-history scaling",half="Fixed 50%")


def folder(mode,case):
    return ROOT/mode/f"case_{case:02d}"


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(task):
    i=task["case"]
    name=panel.rule.prev.stem(i)
    row=dict(case=i,arm=task["arm"]["seed"],x_m=task["xy"][0],y_m=task["xy"][1],seed=task["calibration_seed"])
    controls={}
    summaries=[]
    for mode in MODES:
        path=folder(mode,i)
        outcome=read(path/"outcome.json")
        t=read(path/"trials"/(name+".json"))
        actions=read(path/"actions"/(name+".json"))
        with np.load(path/"states"/(name+".npz")) as f:
            states=f["states"]
        trace=t["trace"]
        assert outcome["arm"]==row["arm"] and t["case"]==i
        assert len(trace)==len(states)==len(actions)
        assert t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
        row[mode]=bool(outcome["success"])
        metrics={k:t[k] for k in ("success","grasped","lifted","collision")}
        assert all(outcome[k]==v for k,v in metrics.items())
        desc=[j for j,r in enumerate(trace) if r["phase"]=="descend"]
        close=next(j for j,v in enumerate(trace) if v["phase"]=="close")
        preclose=trace[close-1]
        summary=dict(case=i,arm=row["arm"],mode=mode,**metrics,task_commands=len(trace),descent_commands=len(desc),
                     preclose_height_mm=1000*preclose["position"][2],
                     preclose_xy_gap_mm=1000*np.linalg.norm(np.subtract(preclose["position"][:2],preclose["object"][:2])),
                     changed_estimates=0,changed_actions=0,first_change=None,median_scale=None,
                     checked_prechange_commands=0,history_observations_checked=0)
        if mode=="native":
            controls=dict(t=t,a=actions,s=states)
        else:
            hist=read(path/"history_decisions.json")
            indices=[j for j,r in enumerate(trace) if r["phase"] in ("approach","descend")]
            assert [r["global_command"]-1 for r in hist]==indices
            mt,err,scales=[],[],[]
            for n,(log,j) in enumerate(zip(hist,indices)):
                assert log["prior_samples"]==n
                used,tag,frac,loss=panel.rule.select(mode,log["native"],log["analytical"],mt,err)
                assert tag==log["chosen"]
                np.testing.assert_allclose([used,frac],[log["proposed"],log["independent_fraction"]],atol=1e-12)
                np.testing.assert_allclose(loss,log["past_mse"],atol=1e-10)
                active=log["command"]>=panel.rule.FIRST and log["eligible"]
                np.testing.assert_allclose(log["used"],used if active else log["native"],atol=1e-12)
                assert log["changed_estimate"]==bool(active and used!=log["native"])
                if active:
                    scales.append(.5+.5*frac if mode=="excitation" else .5)
                dq=states[j,:6]-actions[j]["q_before"]
                np.testing.assert_allclose(dq,log["measured_dq"],atol=1e-12)
                np.testing.assert_allclose(1000*(trace[j]["position"][0]-actions[j]["position_before"][0]),log["measured_x_mm"],atol=1e-10)
                mt.append(dq)
                err.append(log["errors_mm"])
            changes=[r for r in hist if r["changed_estimate"]]
            k=changes[0]["global_command"]-1 if changes else len(trace)
            old=controls["t"]
            assert old["calibration"]==t["calibration"] and old["initial_estimator"]==t["initial_estimator"]
            assert actions[:k]==controls["a"][:k] and trace[:k]==old["trace"][:k]
            np.testing.assert_array_equal(states[:k],controls["s"][:k])
            if changes:
                assert actions[k]["nominal_action"]==controls["a"][k]["nominal_action"]
            else:
                assert len(controls["s"])==len(states)
            summary.update(changed_estimates=len(changes),changed_actions=sum(r["max_delta_mrad"]>1e-5 for r in hist),
                           first_change=changes[0]["command"] if changes else None,
                           median_scale=float(np.median(scales)) if scales else None,
                           checked_prechange_commands=k,history_observations_checked=len(hist))
        summaries.append(summary)
    return row,summaries


def report(rows,episodes,pairs,arms,clips):
    n=len(rows)
    totals={m:sum(r[m] for r in rows) for m in MODES}
    different=sum(r["excitation"]!=r["half"] for r in rows)
    head=(f"Own-history scaling completed **{totals['excitation']}/{n}**, fixed 50% scaling completed **{totals['half']}/{n}**, "
          f"and native E120 completed **{totals['native']}/{n}**. "
          + (f"The two scaling rules produced identical placement outcomes on every case." if not different else
             f"The two scaling rules produced different placement outcomes on {different} cases."))
    lines=["# E212 · Prospective comparison on fresh placements","",
           head,"",
           f"All {n} placements and their calibration seeds were saved and hashed before simulation. The panel contains eight placements on the six-joint arm studied in case 100 and four each on two other fitting arms. No outcomes were used to replace placements, tune parameters or stop early.","",
           "| Frozen condition | Placed | Grasped | Lifted | Collision episodes |",
           "|---|---:|---:|---:|---:|"]
    for m in MODES:
        group=[r for r in episodes if r["mode"]==m]
        lines.append("| "+LABELS[m]+" | "+" | ".join(f"{sum(r[k] for r in group)}/{n}" for k in ("success","grasped","lifted","collision"))+" |")
    lines+=["","## Paired outcomes","","Each comparison uses the same arm, object placement, destination, home and calibration seed in both columns. A rescue means only the second method completed the placement. A loss means only the first completed it.","",
            "| First → second | Rescues (case IDs) | Losses (case IDs) | Both placed | Both failed | Net change |","|---|---|---|---:|---:|---:|"]
    def ids(group):
        return f"{len(group)} ({', '.join(map(str,group))})" if group else "0"
    for r in pairs:
        lines.append(f"| {LABELS[r['first']]} → {LABELS[r['second']]} | {ids(r['rescues'])} | {ids(r['losses'])} | {r['both_placed']} | {r['both_failed']} | {len(r['rescues'])-len(r['losses']):+d} |")
    lines+=["","## By arm","","| Simulated fitting arm | Placements | Native E120 placed | Own history placed | Fixed 50% placed |","|---|---:|---:|---:|---:|"]
    for a in arms:
        lines.append(f"| {a['arm']} | {a['placements']} | {a['native']} | {a['excitation']} | {a['half']} |")
    active=[r for r in episodes if r["mode"]=="excitation" and r["median_scale"] is not None]
    if active:
        med=[r["median_scale"] for r in active]
        lines+=["",f"On the {len(active)} placements with an eligible own-history decision, the per-placement median multiplier ranged from {min(med):.3f} to {max(med):.3f}. Fixed scaling always used 0.500."]
    lines+=["","## Methods and verification","",
            "The unchanged E211 rule scales only the joint-5-to-world-X entry used by the clearance solver, beginning at descent command 9. The multiplier is 0.5 plus half the fraction of recent joint-5 motion unexplained by the other joints. The fixed control uses 0.5. Native E120 already learns from the recipient's motion history. Recovery, probe schedule, constraints, estimator weights, online update, bias handling, task budgets and scoring use the same code across all three conditions.","",
            "We verified the recorded outcomes against each complete task trace, equal calibration and initial estimator, exact action and simulator-state prefixes through the command before the first estimate change, and equality of the incoming nominal action on that command. Logged scaling decisions were reproduced from previously completed motions. The full state and action sequence is available for every episode.","",
            "This is a test of fresh placements and calibration seeds on three known simulation bodies. Counts are paired and descriptive. The observations are clustered by arm, and the case 100 arm carries half of the panel weight.","",
            f"The gallery contains {len(clips)} phase-aligned comparisons. For each method pair and observed placement-outcome combination, the lowest case ID was selected by the locked protocol. All placements are included in the tables.","",
            "[Video gallery](videos/index.html) · [All paired outcomes](paired_outcomes.csv) · [Episode metrics](episodes.csv) · [Per-arm results](per_arm.csv) · [Pairwise contrasts](contrasts.json) · [Locked cases](cases.json) · [Protocol](protocol.json) · [Prospective lock](lock.json)"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    panel.confirm()
    rows,episodes=[],[]
    for task in read(ROOT/"cases.json"):
        row,totals=verify(task)
        rows.append(row)
        episodes.extend(totals)
    assert len(rows)==16 and len(episodes)==48
    write_csv(ROOT/"paired_outcomes.csv",rows)
    write_csv(ROOT/"episodes.csv",episodes)
    arms=[]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group=[r for r in rows if r["arm"]==arm]
        arms.append(dict(arm=arm,placements=len(group),**{m:sum(r[m] for r in group) for m in MODES}))
    write_csv(ROOT/"per_arm.csv",arms)
    videos=ROOT/"videos"
    videos.mkdir(exist_ok=True)
    pairs,clips=[],[]
    for first,second in combinations(MODES,2):
        def cases(a,b):
            return [r["case"] for r in rows if r[first]==a and r[second]==b]
        pairs.append(dict(first=first,second=second,rescues=cases(False,True),losses=cases(True,False),
                          both_placed=len(cases(True,True)),both_failed=len(cases(False,False))))
        for a,b in ((False,True),(True,False),(True,True),(False,False)):
            ids=cases(a,b)
            if not ids:
                continue
            i=ids[0]
            arm=rows[i]["arm"]
            name=panel.rule.prev.stem(i)
            specs=[(LABELS[m],folder(m,i),name) for m in (first,second)]
            title=f"E212   /   Arm {arm}   /   Placement {i}"
            clip=render(videos/f"{first}_{second}_{i:02d}.mp4",title,specs,
                        [("descend",8,"rule starts if eligible")],True)
            clips.append(dict(clip,caption=f"{title} · {LABELS[first]} ({'placed' if a else 'failed'}) vs {LABELS[second]} ({'placed' if b else 'failed'})"))
    save(ROOT/"contrasts.json",pairs)
    gallery(videos,"E212 · Fresh placement comparisons","Complete simulated episodes replayed from saved states on identical placements and calibration seeds. Each clip compares the two labeled methods.",clips)
    report(rows,episodes,pairs,arms,clips)
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for p in (Path(__file__),Path(panel.__file__),Path(panel.rule.__file__)):
        shutil.copyfile(p,src/p.name)
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(ROOT.rglob("*"))
                                   if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    main()
