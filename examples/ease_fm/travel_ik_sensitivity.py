"""E232 secondary comparison. Select by development accuracy alone, then match per path."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import travel_ik as study

ROOT = study.ROOT
SECOND = ROOT/"accuracy_first"


def main():
    study.verify(True)
    primary = study.read(ROOT/"selection.json")
    for arm,values in primary.items():
        for method in study.METHODS:
            entry = values[method]
            k = min(range(len(study.GRID)),key=lambda i:tuple(entry["grid_mm_rad"][i]))
            values[method] = dict(index=k,pair=list(study.GRID[k]),mean_mm_rad=entry["grid_mm_rad"][k])
    if not (SECOND/"selection_lock.json").exists():
        study.save(SECOND/"selection.json",primary)
        study.save(SECOND/"protocol.json",dict(label="E232 supplementary sensitivity analysis",
            reason="The locked development ceiling was infeasible for adaptive Panda and forced high-error settings for two more arms.",
            rule="Minimize mean development RMSE on the same 35 settings independently per arm and method, then travel and grid index. Freeze choices. Use the original test cohort, frozen evaluation and offline matched-travel algorithm unchanged. Same test set, no independent replication."))
        paths = [Path(__file__),ROOT/"selection_lock.json",SECOND/"protocol.json",SECOND/"selection.json"]
        study.save(SECOND/"selection_lock.json",{str(p):study.digest(p) for p in paths})
    assert study.read(SECOND/"selection.json")==primary
    for path,ref in study.read(SECOND/"selection_lock.json").items():
        assert study.digest(path)==ref
    (SECOND/"trials").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_arm,study.prev.ARMS))


def run_arm(arm):
    # Keep cohort and trial code identical to the primary comparison.
    cases = [c for c in study.read(ROOT/"cases.json") if c["arm"]==arm and c["split"]=="test"]
    study.ROOT = SECOND
    study.cohort = lambda *_:cases
    study.evaluate(arm)


if __name__=="__main__":
    main()
