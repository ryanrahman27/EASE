"""E232 supplementary travel-only refinement of pairs outside the locked tolerance."""
import numpy as np
from . import travel_ik as study
from .travel_ik_results import stats


def refine(root):
    rows = [r for r in study.read(root/"per_episode.json") if r["mode"]=="matched"]
    cases = {c["seed"]:c for c in study.read(study.ROOT/"cases.json")}
    settings = study.read(root/"selection.json")
    out = root/"refinement"
    out.mkdir(exist_ok=True)
    models = {arm:study.prev.model_for(arm) for arm in study.prev.ARMS}
    fixes = []
    for r in rows:
        if r["travel_difference"]<=study.TOL:
            continue
        s,seed,arm = r["scenario"],r["seed"],r["arm"]
        trial = study.Trial(models[arm],cases[seed])
        with np.load(root/"trials"/f"{seed}.npz") as z:
            goal,key = float(z[s+"_goal"]),str(z[s+"_method"])
            history = z[s+"_schedule"].tolist()
        low,high = 0.,.04
        for cap,cost in history:
            if cost>goal:
                high = cap
            else:
                low = cap
        best = None
        for _ in range(32):
            cap = (low+high)/2
            run = trial.run(key,s,settings[arm][key]["pair"],cap)
            cost = run["travel"]
            history.append([cap,cost])
            mismatch = abs(cost-goal)/goal
            if mismatch<r["travel_difference"]:
                best = run
                r["travel_difference"] = mismatch
            if mismatch<=study.TOL:
                break
            if cost>goal:
                high = cap
            else:
                low = cap
        # Some caps give abrupt changes in realized travel (especially Panda).
        # Search alternate brackets using only cost, leaving the reference fixed.
        if r["travel_difference"]>study.TOL:
            rng = np.random.default_rng(seed)
            center = cap
            for _ in range(12):
                low,high = 0.,.04
                for j in range(18):
                    cap = min(.04,center*rng.uniform(.8,1.2)) if j==0 else (low+high)/2
                    run = trial.run(key,s,settings[arm][key]["pair"],cap)
                    cost = run["travel"]
                    history.append([cap,cost])
                    mismatch = abs(cost-goal)/goal
                    if mismatch<r["travel_difference"]:
                        best = run
                        r["travel_difference"] = mismatch
                    if mismatch<=study.TOL:
                        break
                    if cost>goal:
                        high = cap
                    else:
                        low = cap
                if r["travel_difference"]<=study.TOL:
                    break
        if best is not None:
            np.savez_compressed(out/f"{seed}_{s}.npz",**best)
            e = np.linalg.norm(best["xyz"]-trial.pack["target"],axis=1)*1000
            loss = float(np.sqrt(np.mean(e**2)))
            r["conditions"][key] = dict(rmse_mm=loss,passed=loss<=10,travel_rad=best["travel"],
                                         cap=best["cap"],absolute_mm=e.tolist())
        r["steps"] = len(history)
        fixes.append(dict(seed=seed,scenario=s,method=key,schedule=history))
    draws = np.random.default_rng(232).integers(32,size=(4,20000,32))
    result = {}
    for s in study.SCENARIOS:
        sub = [r for r in rows if r["scenario"]==s]
        result[s] = dict(overall=stats(sub,draws))
        for i,arm in enumerate(study.prev.ARMS):
            result[s][arm] = stats([r for r in sub if r["arm"]==arm],draws[i:i+1])
        print(root.name,s,result[s]["overall"],flush=True)
    study.save(out/"results.json",result)
    study.save(out/"per_episode.json",rows)
    study.save(out/"refined.json",fixes)


if __name__=="__main__":
    study.verify(True)
    for folder in (study.ROOT,study.ROOT/"accuracy_first"):
        refine(folder)
