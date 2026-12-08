"""Publish the verified placement-208 measurements to the local research ledger."""
import os
from pathlib import Path
import shutil
import numpy as np

from . import placement208_analysis as analysis, placement208_replay as replay
from . import contact_reversal, contact_reversal_metrics, contact_reversal_videos
from .placement208_replay import ROOT, CELLS, METHODS, folder, read, save, digest


def main():
    rows=read(ROOT/"results.json")
    cases={(r["start"],r["swap"],r["method"]):r for r in rows}
    contrasts=read(ROOT/"contrasts.json")
    starts=read(ROOT/"start_states.json")
    assert len(cases)==16 and len(contrasts)==48
    assert all(r["rebuild"]["retained"]==0 and r["route"] is None for r in rows)
    assert all((r["ready"] is not None)==r["grasped"]==r["lifted"]==r["outcome"]["success"] for r in rows)
    assert all(r["outcome"]["success"] or (r["aborted"] and r["last_close_good"]==0) for r in rows)
    assert not any(r["outcome"]["collision"] for r in rows)
    videos=ROOT/"videos"
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Placement 208 contact replays</title><style>body{background:#152026;color:#eef3f2;max-width:1050px;margin:32px auto;padding:0 20px;font:16px/1.45 system-ui}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(400px,100%),1fr));gap:20px}figure{margin:0}figcaption{margin-bottom:5px}video,img{width:100%;border-radius:6px}a{color:#9ae2d5}</style><h1>Placement 208 contact replays</h1><p>Online E120 is on the left. On the right, the same controller switches to the analytical estimator after three descent commands. Both views share a command clock within each video.</p><p><a href="../report.md">Technical report</a> · <a href="../contact_drift.png">Cube displacement by condition</a></p>']
    lines=["# E191 · Why the winner flips in one direction on placement 208","",
           "The analytical switch won all four comparisons from calibration start 208. From start 1902, the motion swap rescued online E120. Adding the joint-bias swap then made the analytical branch push the cube beyond grasp readiness. The two effects together produced the sole E120 win.","",
           "## Experiment","",
           "We replayed E185 fitting placement 208 on simulated six-joint arm 1850110. Each physical start received 32 probes, followed by the native estimator, the other start’s motion matrices, its frozen six-joint command bias, or both. The recipient kept its post-probe positions, velocities and transition buffer. Every condition paired continuous E120 with E120 switching permanently to the analytical estimator after three descent commands. The recovery controller, protections, release behavior, weights and phase budgets were frozen. This placement was selected for its known one-way reversal in the E190 supplementary panel.","",
           "## Outcome and first loaded contact","",
           "Time is measured from the common switch opportunity within each pair. Positive pad force above 1e-8 N marks contact. Loaded time sums all 2 ms ticks with robot–cube contact before the first close command. Peak displacement is horizontal distance from the initial cube placement, measured at every physics tick. Close-entry displacement is measured at the end of the previous command. E190 sampled peaks once per 40 ms command.","",
           "| Start | Swap | Controller | First pad contact, phase and time | Loaded before close | Peak before close | At close entry | Pick and place |",
           "|---:|---|---|---|---:|---:|---:|---|"]
    manifests=[]
    for seed,swap in CELLS:
        d=folder(seed,swap)
        manifest=read(videos/(d.name+".json"))
        assert read(d/"replication.json")["exact_trials_states_commands"]
        assert manifest["physical_cal"]==seed and manifest["verified_rendered_states"]
        assert digest(videos/manifest["file"])==manifest["sha256"]
        result=[]
        for method in METHODS:
            r=cases[seed,swap,method]; e=r["first_contact"]
            assert manifest[method]==r["outcome"]
            ok="success" if r["outcome"]["success"] else "failure"
            result.append(ok)
            label=e["pads"][0].removeprefix("gripper_").removesuffix("_pad")
            lines.append(f"| {seed} | {swap} | {method} | {label}, {e['phase']}, {e['ms_from_switch']} ms | {r['preclose_loaded_ms']} ms | {r['peak_preclose_mm']:.2f} mm | {np.linalg.norm(r['entry_drift_xy_mm']):.2f} mm | {ok} |")
        if swap=="native":
            html.append(f"<h2>Physical calibration {seed}</h2><section>")
        html.append(f'<figure><figcaption><b>{swap.capitalize()}</b> · E120 {result[0]} · analytical switch {result[1]}</figcaption><video controls preload="none" poster="{d.name}.jpg" src="{manifest["file"]}"></video></figure>')
        if swap=="both":
            html.append("</section>")
        manifests.append(manifest)
    (videos/"index.html").write_text("\n".join(html+["</html>"]),encoding="utf8")
    save(videos/"manifest.json",manifests)
    lines+=["","![Pre-close cube motion aligned to each switch](contact_drift.png)","",
            "## Where the motion first separates","",
            "Each of the three interventions changed the executed joint command on the first approach action. The table compares each swap with its native control from the same physical state and on the same post-calibration clock. Actions are zero-based. A contact difference is the first native tick at which the two paths had different sets of loaded robot geometries on the cube.","",
            "| Start | Swap | Controller | First changed command | First tool gap >1 mm | First contact difference (action / substep) |",
            "|---:|---|---|---:|---:|---|"]
    for c in contrasts:
        a,b=c["left"],c["right"]
        if a[0]==b[0] and a[1]=="native" and b[1]!="native" and a[2]==b[2]:
            f=c["first"];contact=f["contact"]
            lines.append(f"| {a[0]} | {b[1]} | {b[2]} | {f['distinct_executed']['a']} | {f['tool_1mm']['a']} | {contact['a']} / {contact['substep']} |")
    lines+=["","## What changes the winner","",
            "On start 1902, adding bias to the motion-only swap changed the first approach command by 0.00209 rad in joint-vector norm. The tool paths separated by more than 1 mm at action 4. Both analytical branches switched at action 83. The first difference in loaded contacts was at action 91, substep 9. The motion-only path touched the upper cube edge at x = −10.5 mm relative to the initial cube center. The combined swap touched 12 ms later with contact points at x = −3.6 and −2.7 mm on that side of the cube. Its left pad then stayed loaded intermittently for 710 ms over a 1,312 ms span, versus 102 ms total for motion alone. By closing, the cube was 22.4 mm from its placement, and the tool center was 24.7 mm behind the cube along y. The frozen 8 mm drift check kept the gripper open. The motion-only analytical run entered closing with 1.7 mm of drift and completed the task.","",
            "With both components on start 1902, E120 and the analytical branch shared every saved state before action 83. Their executed commands first differed there by 0.0219 rad, and the tool separated by more than 1 mm in that command. The analytical left pad contacted at +350 ms. E120 contacted at +428 ms, spent 84 ms loaded before close and arrived at close with 1.44 mm of cube drift. E120 closed, lifted and placed.","",
            f"The physical starts already differed by {starts['tool_gap_mm']:.2f} mm at the tool after calibration (joint-position difference {starts['joint_gap_rad']:.4f} rad, joint-velocity difference {starts['joint_velocity_gap_rad_s']:.4f} rad/s). Holding both estimator components at their calibration-208 values gives a particularly informative comparison. Both starts switched at action 83. The tool was 13.8 mm short of the original cube center along y on physical start 208 and 30.0 mm short on start 1902. The analytical left pad loaded for 2 ms on start 208 and 710 ms on start 1902. In the reciprocal transplant onto start 208, the analytical path reached closing before touching the cube, while E120 pushed it 22.99 mm before closing. All four conditions on start 208 therefore retained the analytical win.","",
            "The initial raw history contained zero surviving calibration entries at the first local-history rebuild in every branch. Before that rebuild, the local estimator updated its motion statistics incrementally. The observed asymmetry is consistent with the interaction of post-probe arm state, estimated motion and command bias along the approach. This replay does not isolate a particular joint or establish a switch rule for other placements. All failures reached the lift check without a qualified grasp. No recovery route was activated and no run registered a disallowed collision.","",
            "## Reproducibility and artifacts","",
            "All 16 trial records, per-command controller logs and saved position/velocity arrays matched the E190 archive exactly under its runtime settings. A preliminary run with single-thread numerical overrides differed at floating-point precision and was excluded. Every video frame selected from the simulation was verified against saved cube and tool coordinates. The eight paired videos cover all nine successful and seven failed trajectories.","",
            "[Success and failure videos](videos/index.html) · [Per-branch measurements](results.json) · [48 matched contrasts](contrasts.json) · [Start states](start_states.json) · [Protocol](protocol.json)",""]
    successes=sum(r["outcome"]["success"] for r in rows)
    assert successes==9
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf8")
    ledger=Path("outputs/ease_iteration_review_v1")
    title="## E191 · Placement 208 contact divergence"
    entry=title+"\n\nOn start 1902 the motion swap rescued E120. Adding bias increased the analytical branch’s pre-close pad loading from 102 to 710 ms and peak cube drift from 4.41 to 22.60 mm. All four conditions on start 208 retained the analytical win. All 16 trajectories reproduced E190 exactly with recovery frozen. "
    for p in (Path(__file__).with_name("TECHNICAL_REPORT.md"),ledger/"report.md",ledger/"WORKING_STATE.md"):
        link=Path(os.path.relpath(ROOT,p.parent)).as_posix()
        note=entry+f"[Report]({link}/report.md) · [Eight paired videos]({link}/videos/index.html)\n"
        old=p.read_text(encoding="utf8")
        if title not in old:
            if p.name=="WORKING_STATE.md":
                p.write_text("# Latest checkpoint: E191 complete\n\n"+note+"\n---\n"+old,encoding="utf8")
            else:
                with p.open("a",encoding="utf8") as stream:stream.write("\n"+note)
    ledger_rows=read(ledger/"studies.json")
    if not any(r["experiment"]=="E191" for r in ledger_rows):
        save(ledger/"studies.json",ledger_rows+[dict(experiment="E191",folder=ROOT.as_posix(),report_exists=True,videos=8)])
    for src in (__file__,replay.__file__,analysis.__file__,contact_reversal.__file__,contact_reversal_metrics.__file__,contact_reversal_videos.__file__):
        shutil.copy2(src,ROOT/"source"/Path(src).name)
    save(ROOT/"status.json",dict(complete=True,verified_trajectories=16,success=successes,failure=16-successes,paired_videos=8))
    paths=[p for p in ROOT.rglob("*") if p.is_file() and "incomplete" not in p.parts and p.name!="result_hashes.json"]
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():digest(p) for p in paths})


if __name__=="__main__":
    main()
