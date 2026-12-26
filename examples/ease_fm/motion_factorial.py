"""E234. Run develop, freeze, test, in order, from the repository root."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import mujoco

from . import efficient_ik as study
from . import efficient_ik_test as old

ROOT = Path("outputs/ease_motion_factorial_v1")
save, read, digest = study.save, study.read, study.digest
METHODS = {"L1S": (1, 12), "L1L": (1, None), "L2S": (2, 12), "L2L": (2, None)}
SETTING = (1., .15, 0.)
DISCOUNT = .96
RIDGE = .0001


class Estimate:
    def __init__(self, n, lag, window):
        self.n, self.lag, self.window = n, lag, window
        self.G = np.eye(n)*RIDGE
        self.C = np.zeros((n, 3))

    def update(self, q, x, t):
        # E233 calls update at t=2,...,127. Include the first probe for lag one.
        if t == 2 and self.lag == 1:
            self.update(q, x, 1)
        def pair(k):
            u = q[k, :self.n]-q[k-self.lag, :self.n]
            v = x[k]-x[k-self.lag]
            return np.outer(u, u), np.outer(u, v)
        a, b = pair(t)
        self.G *= DISCOUNT
        self.G += a
        self.G.flat[::self.n+1] += 4e-6  # (1 - .96) * .0001
        self.C *= DISCOUNT
        self.C += b
        if self.window and t-self.window >= self.lag:
            a, b = pair(t-self.window)
            self.G -= DISCOUNT**self.window*a
            self.C -= DISCOUNT**self.window*b


def protocol():
    return dict(study="E234", methods=METHODS, discount=DISCOUNT, ridge=RIDGE,
                gain_damping_smoothing=SETTING, mujoco=mujoco.__version__, numpy=np.__version__,
                controls="E233 servo, 8 common probes then 120 commands. Lag in commands. Window counts displacement pairs. No retuning.",
                outcomes="Travel rad and XYZ RMSE mm. Secondary pass at <=10 mm. Average paired differences for lag two minus one, long minus short, and difference of lag effects (long minus short).",
                inference="20,000 paired path resamples by design, equal weight, seed 234, pointwise percentile intervals. Separate arm estimates.",
                video="First example per arm and pass combination of L2L vs L2S in pose order.")


def inputs():
    return [Path(__file__), Path(study.__file__), Path(study.prior.__file__),
            Path(study.prev.__file__), study.ROOT/"test_lock.json", ROOT/"protocol.json"]


def verify(lock):
    for f, h in read(ROOT/lock).items():
        assert digest(f) == h, f
    assert read(ROOT/"protocol.json")["mujoco"] == mujoco.__version__
    assert read(ROOT/"protocol.json")["numpy"] == np.__version__


def run(cases, folder):
    dest = ROOT/folder
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    models = {}
    for c in cases:
        a, seed = c["arm"], c["seed"]
        if a not in models:
            models[a] = study.model_for(a)
        path = dest/f"{seed}.npz"
        if not path.exists():
            trial = study.prior.Trial(models[a], c)
            p = dict(trial.pack)
            for name, (lag, window) in METHODS.items():
                # Reuse the exact, locked E233 simulation and controller in a single process.
                with patch.object(study, "Motion", lambda n: Estimate(n, lag, window)):
                    out = study.rollout(trial, "memory", SETTING)
                p.update({name+"_"+k:v for k,v in out.items()})
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **p)
            tmp.replace(path)
        with np.load(path) as p:
            assert study.prev.base.exp.track.checksum(p["target"]) == c["path_hash"]
            scores = {k:[float(study.prior.rmse(p[k+"_xyz"], p["target"])),float(p[k+"_travel"])] for k in METHODS}
            if folder == "development":
                archived = read(study.ROOT/f"development/{seed}.json")["memory"][33]
                np.testing.assert_allclose(scores["L2L"], archived, rtol=0, atol=1e-8)
        rows.append(dict(arm=a, seed=seed, scores=scores, sha256=digest(path)))
        if len(rows)%16 == 0:
            print(a, len(rows), flush=True)
    save(ROOT/(folder+".json"), rows)
    for k in METHODS:
        val = np.array([r["scores"][k] for r in rows])
        print(k, "mm, rad", val.mean(0), "passes", (val[:,0]<=10).sum(), "/", len(rows))


def develop():
    ROOT.mkdir(exist_ok=True)
    if not (ROOT/"dev_lock.json").exists():
        old.verify()
        assert study.GRID[33] == SETTING
        save(ROOT/"protocol.json", protocol())
        save(ROOT/"dev_lock.json", {str(f):digest(f) for f in inputs()})
    verify("dev_lock.json")
    run([c for a in study.FAMILIAR for c in study.prior.cohort(a,"development")], "development")


def freeze():
    verify("dev_lock.json")
    if (ROOT/"test_lock.json").exists():
        return verify("test_lock.json")
    dev = read(ROOT/"development.json")
    assert len(dev)==64 and all(sum(r["arm"]==a for r in dev)==16 for a in study.FAMILIAR)
    cases = [dict(study.new_case(a, 10000+i), pose=i) for a in study.EXTERNAL for i in range(64)]
    prior = [c for f in (study.ROOT/"cases.json", study.ROOT/"pace/cases.json",
                         study.prior.ROOT/"cases.json") for c in read(f)]
    for key in ("path_hash","seed"):
        values = {c[key] for c in cases}
        assert len(values)==128 and values.isdisjoint(c[key] for c in prior)
    save(ROOT/"cases.json", cases)
    files = inputs()+[ROOT/k for k in ("dev_lock.json","development.json","cases.json")]
    save(ROOT/"test_lock.json", {str(f):digest(f) for f in files})
    print("Locked", digest(ROOT/"test_lock.json"))


def test():
    verify("test_lock.json")
    run(read(ROOT/"cases.json"), "trials")


if __name__ == "__main__":
    {"develop":develop, "freeze":freeze, "test":test}[sys.argv[1]]()
