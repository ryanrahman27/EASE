"""E229 paired inference, trajectory checks, and outcome-selected replays."""
import numpy as np

from . import absolute_tracking as study
from . import absolute_tracking_video as replay
from .online_recovery_results import rolling, rmse

ROOT = study.ROOT


def score(case, pose, methods):
    seed = case["seed"]*10+pose
    rows = [dict(seed=seed,body=case["seed"],pose=pose,family=case["family"],joint=j,conditions={})
            for j in study.SITES]
    with np.load(ROOT/"trials"/f"{seed}.npz") as p:
        travel = float(1000*np.linalg.norm(np.diff(p["cal_substeps"],axis=0),axis=1).sum())
        target = p["target"]
        audit = dict(seed=seed,travel_mm=travel,calibration_hash=str(p["cal_stamp"]))
        for method in methods:
            def errors(branch):
                return 1000*np.linalg.norm(p[f"{method}_{branch}_xyz"]-target,axis=1)
            prefix,sham = errors("pre"),errors(0)
            reference = rolling(prefix,sham)
            first = p[f"{method}_0_command"][0]
            for row in rows:
                j = row["joint"]
                np.testing.assert_array_equal(first,p[f"{method}_{j}_command"][0])
                true_error = errors(j)
                assert len(true_error)==60 and np.isfinite(true_error).all()
                excess = rolling(prefix,true_error)-reference
                row["conditions"][method] = {
                    "rmse_mm":rmse(true_error), "unchanged_mm":rmse(sham),
                    "penalty_mm":rmse(true_error)-rmse(sham), "pass":bool(excess.max()<=3),
                    "excess_mm":excess.tolist(), "error_mm":true_error.tolist()}
    return rows,audit


def summarize(rows,methods,families,draws):
    groups = [[r for r in rows if r["family"]==f] for f in families]
    assert len(set(map(len,groups)))==1 and all(groups)
    def table(key):
        return np.array([[[r["conditions"][m][key] for m in methods] for r in g] for g in groups])
    def interval(values):
        return dict(mean=float(values.mean()),ci95=np.percentile(values[draws].mean(axis=1),[2.5,97.5]).tolist())
    absolute = table("rmse_mm")
    family = absolute.mean(axis=1)
    penalty = table("penalty_mm").mean(axis=1)
    contrast = {}
    for i,method in enumerate(methods[1:],start=1):
        delta = family[:,i]-family[:,0]
        contrast[method] = dict(absolute_mm=interval(delta),
            relative_reduction_percent=float(100*delta.mean()/family[:,i].mean()),
            penalty_difference_mm=interval(penalty[:,i]-penalty[:,0]),
            E120_family_wins=int((delta>0).sum()),
            median_paired_difference_mm=float(np.median(absolute[:,:,i]-absolute[:,:,0])))
    return dict(n=len(rows),means_mm=family.mean(axis=0).tolist(),
        unchanged_mm=table("unchanged_mm").mean(axis=(0,1)).tolist(),
        pass_counts=table("pass").sum(axis=(0,1)).tolist(),comparisons=contrast,
        family_means_mm=dict(zip(families,family.tolist())))


def analyze():
    study.verify()
    selection = study.read(ROOT/"selection.json")
    assert study.read(ROOT/"selection_lock.json")["selection"]==study.digest(ROOT/"selection.json")
    assert selection["raw_hash"]==study.digest(ROOT/"development_scores.json")
    winner = selection["winner"]
    assert winner==min(selection["scores"],key=lambda m:(selection["scores"][m],m))
    protocol = study.read(ROOT/"protocol.json")
    families = protocol["families"]
    assert len(set(families))==20 and set(families).isdisjoint(protocol["excluded"])
    methods = list(dict.fromkeys(["E120",winner,study.ORIGINAL,study.MATCHED]))
    rows,audits = [],[]
    for c in study.read(ROOT/"cases.json"):
        for p in range(2):
            cases,audit = score(c,p,methods)
            rows.extend(cases)
            audits.append(audit)
    assert len(rows)==480 and len({x["calibration_hash"] for x in audits})==80
    draws = np.random.default_rng(229).integers(20,size=(20000,20))
    result = dict(methods=methods,winner=winner,travel_mm=float(np.mean([a["travel_mm"] for a in audits])),
        pooled=summarize(rows,methods,families,draws),
        by_joint={j:summarize([r for r in rows if r["joint"]==j],methods,families,draws) for j in study.SITES})
    study.save(ROOT/"results.json",result)
    study.save(ROOT/"per_episode.json",rows)
    study.save(ROOT/"calibration_audit.json",audits)
    print(result["pooled"]["means_mm"],result["pooled"]["comparisons"][winner],flush=True)
    return rows,winner


def videos(rows,winner):
    cases = {c["seed"]:c for c in study.read(ROOT/"cases.json")}
    folder = ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cards,clips = [],[]
    seen = set()
    for row in rows:
        pair = [row["conditions"][k] for k in ("E120",winner)]
        flags = tuple(x["pass"] for x in pair)
        if flags in seen:
            continue
        seen.add(flags)
        j = row["joint"]
        label = " / ".join("pass" if b else "fail" for b in flags)
        path = folder/f"joint{j}_{row['seed']}.webm"
        clip = replay.render(row,cases[row["body"]],j,f"J{j}   {label}",path)
        clips.append(dict(**clip,passes=flags,rmse_mm=[x["rmse_mm"] for x in pair]))
        cards.append(f"<section><h2>Joint {j} · Case {row['seed']}</h2><p>E120 {pair[0]['rmse_mm']:.2f} mm · Analytical {pair[1]['rmse_mm']:.2f} mm</p><video controls preload='metadata' width='816' src='{path.name}'></video></section>")
    study.save(folder/"manifest.json",clips)
    (folder/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>E229 tracking replays</title><main style='font:17px system-ui;max-width:860px;margin:40px auto'><h1>Tracking after a joint changes</h1><p>The two arms follow the same target from calibration onward. Each clip shows absolute tracking RMSE over 2.4 s after the hinge changes. Pass and fail labels refer to the secondary 3 mm band above each method’s unchanged error.</p>"+"".join(cards)+"</main></html>",encoding="utf8")
    print("Verified replays",len(clips),flush=True)


if __name__=="__main__":
    videos(*analyze())
