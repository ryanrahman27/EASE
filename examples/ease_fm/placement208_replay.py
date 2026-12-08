"""E191. Native-clock contact replays of the E190 placement-208 intervention."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import shutil
import sys
from time import time_ns
from unittest.mock import patch

import numpy as np

from . import calibration_panel as panel, contact_reversal as replay
from . import contact_reversal_metrics as metrics, training_estimator_core as core
from .calibration_components import snapshot
from .contact_reversal import archives, digest, read, save

ROOT = Path("outputs/ease_placement208_divergence_v1")
SOURCE = panel.ROOT / "historical_seeds" / "runs"
CASE = 208
SEEDS = (208, 1902)
CELLS = tuple(product(SEEDS, panel.SWAPS))
METHODS = ("E120", "switch")


def folder(seed, swap):
    return ROOT / "runs" / f"p208_s{seed}_{swap}"


def sources(seed, swap):
    other = next(s for s in SEEDS if s != seed)
    return dict(physical=seed, history=seed, motion=other if swap in ("motion","both") else seed,
                bias=other if swap in ("bias","both") else seed)


def run(cell):
    seed, swap = cell
    root = folder(seed, swap)
    ref = SOURCE / root.name
    audit = read(ref / "audit.json")
    if (root / "replication.json").exists():
        return
    if root.exists():
        previous=ROOT/"incomplete"
        previous.mkdir(exist_ok=True)
        root.rename(previous/f"{root.name}_{time_ns()}")
    for sub in ("states","trials","actions","planning","clearance"):
        (root / "online" / sub).mkdir(parents=True, exist_ok=True)
    for name in ("cases.json","round_0.json","locked.json","protocol.json","online/records.json"):
        shutil.copy2(ref / name, root / name)
    assert read(root / "cases.json")[CASE] == read(panel.BASE / "cases.json")[CASE]
    orig_cal = core.calibrate
    orig_rebuild = core.LocalPose.rebuild
    donor, stem, _ = archives(SOURCE / f"p208_s{audit['donor']}_native", CASE, "E120")
    donor_est = read(donor / "trials" / f"{stem}.json")["initial_estimator"]
    rebuilds = []
    active = {}

    def calibrate(env, home, estimator, original_seed):
        assert original_seed == 38000 + CASE
        active.clear()
        records = orig_cal(env, home, estimator, 38000 + seed)
        assert panel.signature(records) == audit["calibration"]["native_records"]
        assert panel.signature(snapshot(estimator)) == audit["calibration"]["native"]
        if swap in ("motion","both"):
            estimator.gram = np.array(donor_est["gram"])
            estimator.cross = np.array(donor_est["cross"])
        if swap in ("bias","both"):
            estimator.bias = np.array(donor_est["bias"])
        assert panel.signature(snapshot(estimator)) == audit["calibration"]["assigned"]
        rebuilds.append({})
        active.update(c=estimator, env=env, start=env.steps, history=list(estimator.history))
        return records

    def rebuild(estimator):
        if estimator is active.get("c") and not rebuilds[-1]:
            ids = {id(h) for h in active["history"]}
            rebuilds[-1].update(action=active["env"].steps-active["start"],
                                retained=sum(id(h) in ids for h in estimator.history))
        return orig_rebuild(estimator)

    with patch.object(core,"calibrate",calibrate), patch.object(core.LocalPose,"rebuild",rebuild):
        replay.run(CASE, CASE, root)
    assert len(rebuilds) == 2
    for method in METHODS:
        f, stem, log = archives(root, CASE, method)
        original, old_stem, old_log = archives(ref, CASE, method)
        assert read(f/"trials"/f"{stem}.json") == read(original/"trials"/f"{old_stem}.json")
        assert read(log) == read(old_log)
        np.testing.assert_array_equal(np.load(f/"states"/f"{stem}.npz")["states"],
                                      np.load(original/"states"/f"{old_stem}.npz")["states"])
        with patch.object(metrics,"SOURCE",panel.BASE):
            metrics.branch(CASE, CASE, method, root)
    save(root/"replication.json",dict(source=str(ref), components=sources(seed,swap),
         exact_trials_states_commands=True, first_history_rebuild=dict(zip(METHODS,rebuilds))))
    print(root.name, "replicated", flush=True)


def video(cell):
    from .contact_reversal_videos import render
    seed, swap = cell
    root = folder(seed, swap)
    who = sources(seed,swap)
    render(CASE, CASE, seed, root=root, where=ROOT/"videos", components=who,
           heading=f"P208  |  Start {seed}  |  Motion {who['motion']}  |  Bias {who['bias']}")
    manifest = ROOT/"videos"/f"{root.name}.json"
    save(manifest,read(manifest) | dict(physical_cal=seed, swap=swap))
    print(root.name, "video verified", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        for name in ("runs","source","videos"):
            (ROOT/name).mkdir(parents=True,exist_ok=True)
        frozen = read(panel.ROOT/"protocol.json")["frozen"]
        for path, sha in frozen.items():
            assert digest(Path(path)) == sha
        save(ROOT/"protocol.json",dict(study="E191", placement=CASE, body=1850110, source=str(SOURCE),
             conditions=CELLS, branches=METHODS, switch_after_descent_commands=3, frozen=frozen,
             timing="Zero-based task commands after 32 calibration probes. Each command has twenty 2 ms substeps."))
    assert mode in ("run","videos")
    with ProcessPoolExecutor(max_workers=4 if mode=="run" else 2) as pool:
        list(pool.map(run if mode=="run" else video,CELLS))
