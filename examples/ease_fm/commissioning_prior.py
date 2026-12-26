"""E221 tests an empirical prior on the local joint-to-XYZ map across arms."""
import sys
from pathlib import Path

import numpy as np

from . import commissioning_frontier as front

ROOT = Path("outputs/ease_commissioning_prior_v1")
KEY = "held4_0_8"
SCALES = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
FLOORS = (.02, .2)


def estimates(split):
    library = np.stack([np.load(p)["prototype"].ravel()
                        for p in sorted((front.ROOT / "library").glob("*.npz"))])
    center = library.mean(axis=0)
    covariance = np.cov(library.T)
    covariance /= np.trace(covariance) / len(center)
    eye = np.eye(len(center))
    precisions = {}
    for kind, shape in (("full", covariance), ("diagonal", np.diag(covariance.diagonal()))):
        for floor in FLOORS:
            for strength in SCALES:
                name = f"{kind}/{floor:g}/{strength:g}"
                precisions[name] = strength * np.linalg.inv((1-floor)*shape + floor*eye)
    body_scores = {name: [] for name in precisions}
    idx = [i for i, (_, key) in enumerate(front.condition_indices()) if key == KEY]
    for i in range(front.SPLITS[split]):
        with np.load(front.ROOT / split / f"body_{i:02d}.npz") as bank:
            x, y = bank["qx"], bank["qy"]
            gram, cross = bank["gram"][idx], bank["cross"][idx]
            for name, precision in precisions.items():
                repetition_errors = []
                for g, c in zip(gram, cross):
                    params = np.linalg.solve(np.kron(g, np.eye(3)) + precision,
                                             c.ravel() + precision @ center)
                    residual = x @ params.reshape(6, 3) - y
                    repetition_errors.append(1000*np.sqrt(np.mean(np.sum(residual**2, axis=1))))
                body_scores[name].append(np.mean(repetition_errors))
    return {name: np.array(values) for name, values in body_scores.items()}


def lock():
    target = ROOT / "lock.json"
    if target.exists():
        return
    assert not list((front.ROOT / "confirmation").glob("*.npz"))
    dev = estimates("development")
    rules = {kind: min((k for k in dev if k.startswith(kind)), key=lambda k: dev[k].mean())
             for kind in ("full", "diagonal")}
    rules["classical"] = front.read(front.ROOT / "selection.json")["rules"][KEY]["classical"]
    front.save(target, dict(
        source=front.digest(__file__), e220_selection=front.digest(front.ROOT / "selection.json"),
        condition=KEY, rules=rules, dev_mm={k: float(v.mean()) for k, v in dev.items()},
        protocol="Secondary mechanism test locked before any E220 confirmation simulation. On the same 48 arms compare full covariance, estimated only from 24 library bodies, with both the E220 development-selected non-neural estimator and a diagonal covariance fitted on the identical data. Hyperparameters fixed on 24 separate development arms. Center and scaling from library only. Require both paired differences positive at the lower 2.5th bootstrap percentile plus 0.1 mm and 10% mean improvement over each. Report native and E120 alongside. An eight-command versus 32-command comparison is descriptive. No extra target measurements, family labels or neural network used by the new estimator."))
    print(rules)


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        lock()
