"""Summarize locked commissioning tests with the body as the sampling unit."""
from collections import defaultdict

import numpy as np

from . import commissioning_frontier as front
from . import commissioning_prior as prior


def make_report():
    front.verify()
    selection = front.read(front.ROOT / "selection.json")
    lock = front.read(front.ROOT / "selection_lock.json")
    assert front.digest(front.ROOT / "selection.json") == lock["selection"]
    for file, sha in lock["development"].items():
        assert front.digest(file) == sha, file
    plock = front.read(prior.ROOT / "lock.json")
    assert plock["source"] == front.digest(prior.__file__)
    assert plock["e220_selection"] == lock["selection"]
    cases = [c for c in front.read(front.ROOT / "cases.json") if c["split"] == "confirmation"]
    groups = defaultdict(list)
    for c in cases:
        groups[c["family"]].append(c["id"])
    assert sorted(map(len, groups.values())) == [12]*4
    rng = np.random.default_rng(220)
    bootstrap = np.column_stack([rng.choice(ids, size=(20000, len(ids))) for ids in groups.values()])

    def compare(candidate, comparator):
        diff = comparator - candidate
        lo, hi = np.percentile(diff[bootstrap].mean(axis=1), [2.5, 97.5])
        gain = diff.mean()
        return dict(candidate_mm=candidate.mean(), comparator_mm=comparator.mean(), gain_mm=gain,
                    interval_mm=[lo, hi], percent=100*gain/comparator.mean(),
                    wins=int((diff > 0).sum()), meets_gate=bool(lo > 0 and gain >= .1 and gain >= .1*comparator.mean()),
                    family_gain_mm={name: diff[ids].mean() for name, ids in groups.items()})

    scores = front.errors("confirmation")
    bank_data = {}
    motion = []
    for c in cases:
        with np.load(front.ROOT / "confirmation" / f"body_{c['id']:02d}.npz") as data:
            for k in data.files:
                assert np.isfinite(data[k]).all(), (c["id"], k)
            motion.append(1000*np.sqrt(np.mean(np.sum(data["qy"]**2, axis=1))))
            for idx, (_, key) in enumerate(front.condition_indices()):
                row = bank_data.setdefault(key, defaultdict(list))
                for k in ("travel", "excursion", "contact","joint_travel"):
                    row[k].append(float(data[k][idx]))
    summary = {}
    for key, opts in scores.items():
        rules = selection["rules"][key]
        classical, learned = rules["classical"], rules["learned"]
        summary[key] = dict(
            classical=classical, learned=learned, means_mm={k: v.mean() for k, v in opts.items()},
            raw_vs_native=compare(opts["E120"], opts["native"]),
            raw_vs_classical=compare(opts["E120"], opts[classical]),
            selected_vs_classical=compare(opts[learned], opts[classical]),
            calibration={k: np.mean(v) for k,v in bank_data[key].items()})
    primary, selected = selection["primary"], selection["selected"]
    a, b = summary[primary]["raw_vs_classical"], summary[selected]["selected_vs_classical"]
    standard32 = scores["held4_0_32"][selection["rules"]["held4_0_32"]["classical"]]
    standard8 = scores[primary]
    short = compare(standard8[selection["rules"][primary]["learned"]], standard32)
    results = dict(arms=len(cases), target_motion_rms_mm=np.mean(motion), primary=a, selected=b,
                   eight_vs_32=short, eight_noninferior=bool(short["interval_mm"][0] > -.1),
                   conditions=summary)
    front.save(front.ROOT / "results.json", results)
    front.save(front.ROOT / "per_body.json", dict(cases=cases, results={
        key:{name:v.tolist() for name,v in opts.items()} for key,opts in scores.items()}))

    prior_scores = prior.estimates("confirmation")
    rules = plock["rules"]
    full = prior_scores[rules["full"]]
    conditions = {"E120":standard8["E120"], "native":standard8["native"],
                  "prototype":standard8[rules["classical"]], "diagonal":prior_scores[rules["diagonal"]],
                  "full":full, "native32":scores["held4_0_32"]["native"], "best32":standard32}
    comparisons = {k: compare(full,v) for k,v in conditions.items() if k != "full"}
    front.save(prior.ROOT / "results.json", dict(comparisons=comparisons,
        meets_gate=all(comparisons[k]["meets_gate"] for k in ("prototype","diagonal")),
        methods_mm={k:v.mean() for k,v in conditions.items()},
        per_body_mm={k:v.tolist() for k,v in conditions.items()}))

    def comparison(label, stats):
        lo,hi = stats["interval_mm"]
        return (f"| {label} | {stats['candidate_mm']:.3f} | {stats['comparator_mm']:.3f} | "
                f"{stats['gain_mm']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {stats['wins']}/48 |")

    tab = ["| Comparison | Candidate RMSE (mm) | Comparator RMSE (mm) | Comparator minus candidate (mm), 95% interval | Arms improved |",
           "|---|---:|---:|---:|---:|"]
    lines = ["# E220 · How much calibration does a new six-joint arm need?", "",
        "All 48 confirmation bodies completed the paired simulation. Each was a new draw around one of 12 earlier body and home-pose templates in four familiar axis families. Selection used 24 separate development bodies. The prototype library used 24 other bodies with 24 labeled movements each. E120 used its existing frozen training checkpoints. Every method received the same target-body calibration observations and predicted Cartesian translation on the same 24 independently issued query movements, conditional on measured joint displacement. The mean per-arm RMS size of those query movements was "
        f"{np.mean(motion):.2f} mm. This measures single-posture kinematics in simulation.", "",
        *tab, comparison("Raw E120 vs best non-neural, 8 standard clean commands (primary)",a),
        comparison(f"Best E120 variant vs best non-neural, {selected} (locked on development)", b),
        comparison("Raw E120 vs native analytical, 8 standard clean commands",summary[primary]["raw_vs_native"]),
        comparison("Selected E120 variant at 8 vs best non-neural at 32, standard clean",short), "",
        "Positive differences favor the candidate. Bounds resample complete arms within each fixed axis family, retaining both calibration repeats and all query movements. Each of the two E220 superiority tests uses a one-sided 2.5% lower tail, plus a minimum mean reduction of 0.10 mm and 10%. For the secondary 8-versus-32 comparison the lower bound must exceed −0.10 mm.",
        "", "## All calibration conditions", "",
        "| Schedule | XYZ noise SD (mm) | Commands | Travel (mm) | Native (mm) | E120 (mm) | Best non-neural (mm) | Best E120 variant (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,s in summary.items():
        sched, sigma, k = key.split("_")
        m = s["means_mm"]
        lines.append(f"| {sched} | {float(sigma)*1000:g} | {k} | {s['calibration']['travel']:.1f} | {m['native']:.3f} | {m['E120']:.3f} | {m[s['classical']]:.3f} | {m[s['learned']]:.3f} |")
    lines.extend(["","Each standard target is held for four commands. The orthogonal schedule refreshes direction on each command. Travel is mean cumulative gripper travel over calibration. Both include passive motion. A command lasts 40 ms. The 0.5 mm noise condition adds independent noise to absolute XYZ positions before differencing. The analytical baseline also adapts online without a target-arm model.",
                  "", "The reference ensemble predicts translation. The bounded action correction, controller protections and grasp recovery were outside this measurement. No robot hardware or complete pick-and-place episodes were exercised. Methods have different offline experience. A family-matched prototype can be especially strong when the posture resembles a library example.",
                  "", "[Protocol](protocol.json) · [Development selection](selection.json) · [All metrics](results.json) · [Per-arm errors](per_body.json) · [E221 mechanism check](../ease_commissioning_prior_v1/report.md)"])
    (front.ROOT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    lines = ["# E221 · Transferring a prior over joint-to-gripper motion", "",
             "Can other arms tell us how a new arm moves along weakly observed directions? The full prior fits the mean and joint covariance of 18 local motion coefficients on 24 library arms. The diagonal ablation retains marginal variances. The prototype method selects one library arm using calibration residuals. None receives the target arm family. The full and diagonal methods use an analytical regularized update after each calibration prefix. All three use the same library. Hyperparameters were locked before E220 confirmation began.", "",
             *tab, *[comparison("Full prior (8 commands) vs "+k, s) for k,s in comparisons.items()],"",
             "The mechanism criterion requires both a meaningful advantage over the prototype and over the diagonal ablation. Descriptive comparisons against 32 commands have a different interaction budget. All 48 bodies, query motions, statistics and scope match E220.", "",
             "[Design and selected parameters](lock.json) · [Per-arm results](results.json) · [E220 commissioning report](../ease_commissioning_frontier_v1/report.md)"]
    (prior.ROOT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("E220",a,b,short,"E221",comparisons,flush=True)


if __name__ == "__main__":
    make_report()
