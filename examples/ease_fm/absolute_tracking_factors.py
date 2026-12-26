"""Secondary 2x2 within incremental ridge. Lock before reading confirmation scores."""
from pathlib import Path

import numpy as np

from . import absolute_tracking as study

ROOT = study.ROOT
GRID = ["increment_32_1e-06","increment_12_1e-06","increment_32_0.0001","increment_12_0.0001"]


def run():
    study.verify()
    spec = ROOT/"factor_protocol.json"
    if not spec.exists():
        study.save(spec,dict(source=study.digest(__file__),selection=study.digest(ROOT/"selection.json"),
            grid=GRID,question="Secondary analysis of the two incremental-ridge factors on the same E229 cases. Contrast shortening the window (32 to 12) at each penalty and raising regularization (1e-6 to 1e-4) at each window. Mean paired reduction in absolute post-change RMSE with family bootstrap. No new primary comparison or model selection."))
    assert study.read(spec)["source"]==study.digest(__file__)
    bank = study.exp.track.noise.library()
    folder = ROOT/"factors"
    folder.mkdir(exist_ok=True)
    for case in study.read(ROOT/"cases.json"):
        for pose in range(2):
            seed = case["seed"]*10+pose
            path = folder/f"{seed}.npz"
            if path.exists():
                continue
            pack = study.trial(case,pose,GRID[1:3],[],bank)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**pack)
            tmp.replace(path)
    print("Completed both crossed analytical settings for all 80 cases.",flush=True)


def analyze():
    rows = []
    for case in study.read(ROOT/"cases.json"):
        for pose in range(2):
            seed = case["seed"]*10+pose
            with np.load(ROOT/"trials"/f"{seed}.npz") as primary, np.load(ROOT/"factors"/f"{seed}.npz") as extra:
                for key in ("cal_stamp","cal_substeps","sensor","target"):
                    np.testing.assert_array_equal(primary[key],extra[key])
                for joint in study.SITES:
                    errors = []
                    for k in GRID:
                        source = primary if k in (GRID[0],GRID[3]) else extra
                        delta = source[f"{k}_{joint}_xyz"]-primary["target"]
                        errors.append(float(1000*np.sqrt(np.mean(np.sum(delta**2,axis=1)))))
                    rows.append(dict(seed=seed,family=case["family"],joint=joint,rmse_mm=errors))
    families = study.read(ROOT/"protocol.json")["families"]
    rates = np.array([[r["rmse_mm"] for r in rows if r["family"]==f] for f in families])
    assert rates.shape==(20,24,4)
    means = rates.mean(axis=1)
    draws = np.random.default_rng(229).integers(20,size=(20000,20))
    paired = {}
    for name,a,b in [("shorten_weak",0,1),("shorten_strong",2,3),("regularize_long",0,2),("regularize_short",1,3)]:
        diff = means[:,a]-means[:,b]
        paired[name] = dict(mean=float(diff.mean()),ci95=np.percentile(diff[draws].mean(axis=1),[2.5,97.5]).tolist())
    study.save(ROOT/"factor_results.json",dict(order=GRID,means_mm=means.mean(axis=0).tolist(),reduction_mm=paired,rows=rows))


if __name__=="__main__":
    run()
