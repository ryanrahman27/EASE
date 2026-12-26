"""E196 retrospective, matched three-choice switch evaluation. Run from repository root."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


SOURCE = Path("outputs/ease_rescue_timing_v1")
ROOT = Path("outputs/ease_three_way_switch_v1")
ACTIONS = ("baseline", "a3", "a6")
FEATURES = ("offset_x", "offset_y", "offset_z", "gap_xy", "gap_across", "gap_along",
            "tilt", "velocity_x", "velocity_y", "velocity_z", "last_velocity_x",
            "last_velocity_y", "last_velocity_z", "speed_xy", "closing_speed_xy",
            "velocity_across", "velocity_along", "projected_gap_xy", "projected_across",
            "projected_along")
MARGIN = 0.05
PENALTY = 100


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def features(rows):
    return np.array([[r["features"][key] for key in FEATURES] for r in rows])


def summarize(rows):
    gains = sum(r["chosen_success"] and not r["baseline"] for r in rows)
    losses = sum(r["baseline"] and not r["chosen_success"] for r in rows)
    counts = {a: sum(r[a] for r in rows) for a in ACTIONS}
    success = sum(r["chosen_success"] for r in rows)
    assert success == counts["baseline"] + gains - losses
    return dict(n=len(rows), **counts, completed=success, gains=gains, losses=losses,
                oracle=sum(any(r[a] for a in ACTIONS) for r in rows),
                choices=dict(Counter(r["choice"] for r in rows)))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    inputs = [SOURCE / "rows.json", SOURCE / "fresh/analysis_rows.json"]
    protocol = dict(experiment="E196", design="Retrospective evaluation of saved matched continuations",
                    train="All eligible E185 placements on arms other than the evaluated arm",
                    evaluation=["E185 out-of-arm", "E187 later placements", "E195 fresh placement archive"],
                    features=FEATURES, decision="End of descent command 3. Commit to E120, switch at 3, or switch at 6.",
                    target="Paired full-task completion difference, switch minus baseline",
                    ridge_alpha=PENALTY, minimum_gain=MARGIN, tie="Equal eligible switching scores select a3",
                    primary="Complete placements and paired gains/losses vs E120 on the 71 archived E195 placements",
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    save(ROOT / "protocol.json", protocol)
    rows = read(inputs[0]) + read(inputs[1])
    assert len({(r["cohort"],r["case"]) for r in rows}) == len(rows)
    assert all(r["k6"] == r["k3"] + 3 and r.get("eligible_six", True) for r in rows)
    predictions, folds = [], []
    for arm in sorted({r["body"] for r in rows}):
        train = [r for r in rows if r["cohort"] == "E185" and r["body"] != arm]
        test = [r for r in rows if r["body"] == arm]
        scaler = StandardScaler().fit(features(train))
        target = [[int(r[a]["success"]) - int(r["baseline"]["success"]) for a in ACTIONS[1:]] for r in train]
        model = Ridge(alpha=PENALTY).fit(scaler.transform(features(train)), target)
        folds.append(dict(held=arm, trained_on=sorted({r["body"] for r in train}), n=len(train),
                          scale=scaler.scale_.tolist(), mean=scaler.mean_.tolist(),
                          coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist()))
        for r, scores in zip(test, model.predict(scaler.transform(features(test)))):
            choice = ACTIONS[1 + int(np.argmax(scores))] if max(scores) > MARGIN else "baseline"
            predictions.append(dict(cohort=r["cohort"], case=r["case"], arm=arm, choice=choice,
                                    a3_gain=scores[0], a6_gain=scores[1], chosen_success=r[choice]["success"],
                                    **{a:r[a]["success"] for a in ACTIONS}))
    save(ROOT / "folds.json", folds)
    predictions.sort(key=lambda r:(r["cohort"],r["case"]))
    save(ROOT / "predictions.json", predictions)
    summaries = {}
    for cohort, expected in [("E185", (374,239,232,230)), ("E187",(283,159,160,150)), ("Fresh",(71,36,34,24))]:
        subset = [r for r in predictions if r["cohort"] == cohort]
        result = summarize(subset)
        assert tuple(result[k] for k in ("n", *ACTIONS)) == expected
        summaries[cohort] = dict(overall=result, by_arm={arm:summarize([r for r in subset if r["arm"]==arm])
                                                        for arm in sorted({r["arm"] for r in subset})})
    save(ROOT / "summary.json", summaries)
    for cohort, group in summaries.items():
        print(cohort, group["overall"])


if __name__ == "__main__":
    main()

