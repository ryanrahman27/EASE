"""E228. Four-way matched-state ablation of post-change motion updates."""
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from . import joint_location_transfer as prior

exp = prior.old
read, save, digest = prior.read, prior.save, prior.digest
ROOT = Path("outputs/ease_matched_update_v1")
METHODS = ("E120", "ridge")
MODES = ("live", "fixed")
SITES = tuple(range(1, 7))


def lock():
    if (ROOT / "lock.json").exists():
        return verify()
    prior.verify()
    previous = read(prior.ROOT / "protocol.json")
    excluded = set(previous["families"] + previous["excluded_families"])
    pool = sorted({"ZX" + "".join(t) for t in itertools.product("XYZ", repeat=4)} - excluded)
    families = np.random.default_rng(228).permutation(pool)[:20].tolist()
    assert len(set(families)) == 20
    templates = read(exp.track.front.frozen.ROOT / "bodies.json")
    cases = []
    for i, family in enumerate(families):
        for body in range(2):
            seed = 2281000 + 2*i + body
            rng = np.random.default_rng(seed)
            template = templates[rng.integers(len(templates))]
            arm = template["arm"].copy()
            for key in ("lengths", "masses"):
                arm[key] = (np.asarray(arm[key])*rng.uniform(.88, 1.12, 6)).tolist()
            for key in ("strength", "damping"):
                arm[key] *= float(rng.uniform(.88, 1.12))
            arm.update(family="matched_" + family, seed=seed, split="held")
            base = np.clip(np.asarray(template["ik_start"])+rng.uniform(-.12,.12,6), -2.12, 2.12)
            second = np.clip(base+.55*rng.choice([-1,1],6)*rng.uniform(.6,1,6),-2.32,2.32)
            cases.append(dict(seed=seed, family=family, arm=arm, homes=[base.tolist(), second.tolist()]))
    save(ROOT / "cases.json", cases)
    save(ROOT / "protocol.json", dict(experiment="E228", families=families, excluded=sorted(excluded),
        sites=SITES, cases="20 fresh ZX-prefix six-joint families, two bodies and two poses per family-body design (80 arm–pose cases). All sites have equal weight. No exclusions, tuning or early stopping.",
        forks="One calibration and one 60-command exact-Jacobian prefix per pose. Privileged kinematics are confined to the prefix driver and diagnostic measurements. Both methods get the same measured q and noisy XYZ history, with their own E227 initializers. Restore the full integration snapshot at the handoff to each branch. Apply E227's pose-preserving +60 degree tilt to one hinge, or no tilt. Live and fixed conditions keep live Cartesian feedback; fixed retains the pre-change motion map. Identical noise draws, targets and budgets.",
        primary="For each condition compare five-command rolling true XYZ RMSE with its own unchanged branch throughout 60 post-change commands (2.4 s), including 4 prefix observations in the first window. Any excess greater than 3 mm fails. Primary is (E120 live minus E120 fixed pass rate) minus (ridge live minus ridge fixed pass rate), averaged equally over sites 1–6, poses, bodies, then families.",
        inference="20,000 paired whole-family percentile bootstrap draws, seed 228. Positive 95% lower bound supports differential benefit. Separately report E120's within-method gain and live versus live contrast. Only the interaction is primary. Joint-specific estimates, mean absolute RMSE and unchanged-reference sensitivity are descriptive.",
        replays="Show the first case in each observed E120 live/fixed pass/fail combination in cohort, pose and joint order. Show the matching ridge comparison for each. Also include the first live E120 success and failure at joint 4 when available."))
    files = [Path(__file__), ROOT/"protocol.json", ROOT/"cases.json", prior.ROOT/"lock.json"]
    save(ROOT / "lock.json", {str(path):digest(path) for path in files})


def verify():
    prior.verify()
    for path, expected in read(ROOT/"lock.json").items():
        assert digest(path) == expected, path


def rollout(case, pose, models, bank, ridge_rule):
    seed = case["seed"]*10 + pose
    env = exp.track.environment(case)
    cq, xyz, observed, cal_state, stamp = exp.track.calibrate(env, case, pose, seed)
    full_path, replay_stamp = prior.audit.capture(exp.track.environment(case), case, pose, seed)
    assert replay_stamp == stamp
    np.testing.assert_allclose(full_path[::20], xyz, atol=1e-12, rtol=0)
    target = exp.track.targets(env, seed, cq[-1])
    noise = np.random.default_rng([seed,72]).normal(0, .0005, (2*exp.PHASE,3))
    q, obs = [cq[-1]], [observed[-1]]
    prefix = exp.segment(env, exp.Estimator("exact",None,None,cq,observed), q, obs, target, noise[:exp.PHASE])
    state = exp.snapshot(env)
    maps = exp.track.noise.methods(cq, observed, bank, models)
    pack = dict(target=target, noise=noise, cal_stamp=stamp, cal_state=cal_state, cal_xyz=xyz,
                cal_q=cq, cal_obs=observed, cal_substeps=full_path, switch_state=state,
                prefix_q=q, prefix_obs=obs, prefix_xyz=prefix["xyz"], prefix_state=prefix["state"],
                prefix_command=prefix["command"])
    for method in METHODS:
        estimator = exp.Estimator(method,models,maps["E120" if method=="E120" else ridge_rule],cq,observed)
        motion_map = estimator.estimate(env, q, obs)
        pack[method+"_handoff_map"] = motion_map
        for site in (0,*SITES):
            for mode in MODES:
                twin = exp.track.environment(case)
                mujoco.mj_setState(twin.model, twin.data, state, exp.STATE)
                np.testing.assert_array_equal(exp.snapshot(twin), state)
                mujoco.mj_forward(twin.model, twin.data)
                prior.tilt(twin, site)
                for attr in ("qpos", "qvel", "ctrl"):
                    np.testing.assert_array_equal(getattr(twin.data,attr), getattr(env.data,attr))
                branch = exp.segment(twin,estimator,q.copy(),obs.copy(),target,noise[exp.PHASE:],
                                     fixed=motion_map if mode=="fixed" else None)
                name = f"{method}_{mode}_{site}"
                for k,v in branch.items():
                    pack[f"{name}_{k}"] = v
                np.testing.assert_array_equal(branch["command"][0], pack[f"{method}_live_0_command"][0])
                np.testing.assert_array_equal(branch["state"][0], pack[f"{method}_live_{site}_state"][0])
    return pack


def worker(jobs):
    torch.set_num_threads(1)
    _, loaded, _ = exp.track.front.frozen.old.broad.setup()
    models = [loaded[f"reference_{i}"] for i in range(3)]
    rule = read(exp.track.noise.ROOT/"lock.json")["rules"]["position/zero"]
    bank = exp.track.noise.library()
    for case,pose in jobs:
        path = ROOT/"trials"/f"{case['seed']*10+pose}.npz"
        if path.exists():
            continue
        result = rollout(case, pose, models, bank, rule)
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **result)
        tmp.replace(path)


def run():
    verify()
    (ROOT/"trials").mkdir(exist_ok=True)
    jobs = [(c,p) for c in read(ROOT/"cases.json") for p in range(2)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,[jobs[i::3] for i in range(3)]))
    assert all((ROOT/"trials"/f"{c['seed']*10+p}.npz").exists() for c,p in jobs)
    print(f"Completed {len(jobs)} common-prefix cases.", flush=True)


if __name__ == "__main__":
    {"lock":lock, "run":run}[sys.argv[1]]()
