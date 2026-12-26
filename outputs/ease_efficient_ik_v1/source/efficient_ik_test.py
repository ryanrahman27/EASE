"""Lock development-only operating points before E233 evaluation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

from . import efficient_ik as study

ROOT,save,read,digest = study.ROOT,study.save,study.read,study.digest
WEIGHTS = (0,1,3,8,20,50)
ARMS = study.FAMILIAR+study.EXTERNAL


def choose(rows):
    out = {}
    for k in study.METHODS:
        a = np.array([row[k] for row in rows])
        means = a.mean(axis=0)
        passes = (a[:,:,0]<=10).sum(axis=0)
        def best(w,priority):
            return int(min(range(len(means)),key=lambda i:(
                -int(passes[i]) if priority else 0,means[i,0]+w*means[i,1],means[i,0],i)))
        main = best(1,True)
        out[k] = dict(main=main,setting=study.GRID[main],points=[best(w,False) for w in WEIGHTS],
                      mean_mm_rad=means.tolist(),pass_count=passes.tolist())
        print(k,main,study.GRID[main],means[main],passes[main],out[k]["points"],flush=True)
    return out


def verify():
    for f,h in read(ROOT/"test_lock.json").items():
        assert digest(f)==h,f


def lock():
    if (ROOT/"test_lock.json").exists():
        return verify()
    study.prior.verify(True)
    assert read(ROOT/"dev_lock.json")["file"]==digest(study.__file__)
    dev = [ROOT/"development"/f"{c['seed']}.json" for a in study.FAMILIAR for c in study.prior.cohort(a,"development")]
    rows = [read(p) for p in dev]
    assert len(rows)==64 and {r["arm"] for r in rows}==set(study.FAMILIAR)
    assert [p.stem for p in dev]==[str(row["seed"]) for row in rows]
    selection = choose(rows)
    cases = [study.new_case(a,i) for a in ARMS for i in range(64 if a in study.EXTERNAL else 32)]
    assert len(cases)==len({c["path_hash"] for c in cases})==256
    assert not set(c["path_hash"] for c in cases).intersection(c["path_hash"] for c in read(study.prior.ROOT/"cases.json"))
    save(ROOT/"cases.json",cases)
    save(ROOT/"selection.json",selection)
    save(ROOT/"protocol.json",dict(study="E233",designs=ARMS,weights=WEIGHTS,
        development="E232 development only, 16 paths each on four familiar models. Development results inspected before this protocol. One setting per method across all designs. Same 60 settings per method. Choose maximum pass count then lowest mean RMSE in mm plus mean travel in rad, then RMSE and grid order. Secondary curves minimize RMSE plus weight times travel on development. Deduplicate settings. Never tune on test or enforce per-path travel by replay.",
        inputs="E232 initial pose distribution, one 120-step path, fixed 0.04 rad step cap. Both adaptive variants and the model controller get the same eight probes, encoder positions and tool position with 0.5 mm noise per coordinate. Probe-response scaling and optional delta smoothing for all. Conventional IK uses E231 moderate model errors. Also run accurate geometry at its primary setting. E232 accuracy-first adaptive per-arm reference on familiar models only.",
        primary="Two designs absent from development, UR5e and iiwa14. 64 fresh paths each. Compare memory against short incremental ridge by relative reduction in mean summed absolute encoder travel sampled at 25 Hz after calibration. Require paired 95% lower limit above zero and at least as many <=10 mm XYZ RMSE passes as short in the sample. Report losses and rescues. A separate noninferiority check uses lower 95% limit for pass difference above -5 percentage points, with paired exact conservative bounds for sparse outcomes.",
        secondary="Separate cohort of 32 fresh paths on each familiar design. Also compare memory to per-design E232 accuracy-first adaptive here. Report both transfer designs separately, moderate/exact model controls and 60-setting development tradeoffs at six fixed weights on fresh paths. Paired percentile bootstrap with 20000 draws within design, seed 233. No inference over unseen design populations.",
        videos="First observed paired pass combination per design in pose order for memory vs moderate model IK. Include first adaptive regression and rescue versus short if present. Full-mesh playback from saved commands."))
    paths = [Path(__file__),Path(study.__file__),Path(study.assets.__file__),Path(study.prior.old.__file__),
             Path(study.prior.__file__),Path(study.prev.__file__),study.ORIGINAL,ROOT/"dev_lock.json",ROOT/"cases.json",ROOT/"selection.json",ROOT/"protocol.json",*dev]
    paths.extend(p for p in sorted(study.assets.ROOT.rglob("*")) if p.is_file())
    for a in study.FAMILIAR:
        paths.extend(study.prev.model_xml(a,True)[1])
    save(ROOT/"test_lock.json",{str(p):digest(p) for p in paths})
    print("Locked all 256 test paths",flush=True)


def test(arm):
    m = study.model_for(arm)
    selection = read(ROOT/"selection.json")
    legacy = read(study.ORIGINAL)
    for c in read(ROOT/"cases.json"):
        if c["arm"]!=arm:
            continue
        path = ROOT/"trials"/f"{c['seed']}.npz"
        if path.exists():
            continue
        trial = study.prior.Trial(m,c)
        packed = dict(trial.pack)
        def store(key,r):
            packed.update({key+"_"+k:v for k,v in r.items()})
        for method,v in selection.items():
            ids = set([v["main"],*v["points"]])
            if method=="short":
                ids.add(selection["memory"]["main"])
            for i in sorted(ids):
                store(f"{method}_{i}",study.rollout(trial,method,study.GRID[i]))
        store("exact",study.rollout(trial,"measured",selection["measured"]["setting"],"exact"))
        if arm in study.FAMILIAR:
            store("legacy",trial.run("adaptive","moderate",legacy[arm]["adaptive"]["pair"]))
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,**packed)
        tmp.replace(path)
        if c["pose"]%16==15:
            print(arm,c["pose"]+1,flush=True)


if __name__=="__main__":
    lock()
    if "lock" not in sys.argv:
        (ROOT/"trials").mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(test,study.EXTERNAL+study.FAMILIAR))
        verify()
