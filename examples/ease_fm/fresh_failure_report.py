"""Build E214's per-placement diagnostic report and stage-by-stage cube trace."""
from collections import Counter
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .fresh_failure_compare import ROOT,read,save,track,audit


def main():
    pairs=read(ROOT/"comparisons.json")
    lifted=read(ROOT/"lifted_cube.json")
    native=[r for r in pairs if r["mode"]=="native"]
    checked=read(ROOT/"jobs.json")
    nclips=len(read(ROOT/"videos/manifest.json"))
    q=lifted["native"]["fresh"]
    ts=track("fresh","native",3)
    start=ts["spans"]["close"][0]*20
    seconds=np.arange(1,len(ts["xyz"])-start+1)*.002
    xyz=ts["xyz"][start:]
    fig,axs=plt.subplots(2,1,figsize=(9,5.2),sharex=True,layout="constrained")
    axs[0].plot(seconds,1000*xyz[:,2],color="#007568")
    axs[0].set_ylabel("Cube height (mm)")
    axs[1].plot(seconds,1000*np.linalg.norm(xyz[:,:2]-ts["task"]["target"],axis=1),color="#344b67")
    axs[1].axhline(25,color="#658461",ls="--",label="25 mm scoring tolerance")
    axs[1].set(xlabel="Seconds from start of close",ylabel="Horizontal target error (mm)")
    for ax in axs:
        for ev,label,color in ((ts["spans"]["release"][0]*.04,"Release","#8f6e36"),(q["first_bad"]["elapsed_ms"]*.001,"First forbidden contact","#af4337")):
            ax.axvline(ev-start*.002,color=color,ls=":",label=label)
        ax.spines[["right","top"]].set_visible(False)
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Fresh placement 3 · Native E120 cube trajectory")
    fig.savefig(ROOT/"case03_cube.png",dpi=160)
    plt.close(fig)
    text=["# E214 · Why the 12 fresh placements failed","",
          "**Eleven cubes never received a finger-close command. The twelfth cube reached the target and was released there, but a subsequent arm–finger collision failed the episode.** This split occurred under native E120, unconditional own-history scaling and the frozen history gate. All comparisons use the original task scoring.","",
          "## First observable separation under native E120","",
          "For each fresh case, its control is the nearest successful E212 placement on the same simulated six-joint arm with the same home and controller condition. Commands are numbered starting at one within the indicated phase. Contact times are relative to that phase. The first motion event is a sustained difference in task-relative pose error; its onset need not be the cause of the final outcome.","",
          "| Fresh case | Successful E212 control | Pick distance (mm) | First sustained motion difference | First pad difference | Entry checks missed |",
          "|---:|---:|---:|---|---|---|"]
    for r in native:
        e=r["event"];p=r["first_pad_difference"];cc=r["control"]
        text.append(f"| {r['case']} | {cc['case']} | {cc['distance_mm']:.1f} | {e['phase']} {e['phase_command']}, {', '.join(e['signals'])} | {p['phase']} +{p['phase_ms']} ms | {', '.join(r['handoff']['entry_failed_checks']) or 'All passed'} |")
    text+=["","Seven of the 12 first motion events were horizontal approach errors. Of the five first seen during descent, four were height errors and one was a gripper-axis error. Ten occurred before descent command 9, the earliest scaling decision. Native case 8 was the one pair whose pad contacts first differed during descent: its right pad touched the cube 2,454 ms into descent, while the control had no pad contact at that phase time. The other 11 pairs first differed in pad contact during close. Native case 7 also had a forbidden pad–arm contact 4 ms into descent.","",
           "## Why 11 grasps never formed","",
           "In all 11 native misses, the handoff failed the close-readiness checks and the actual finger target stayed open through the entire close phase. All 11 entered close outside the tool-axis limit. Nine also missed horizontal alignment and seven missed height. Across the allowed retries, orientation was outside tolerance on every attempt in eight cases, horizontal alignment in eight, and height in six. Counts overlap. Case 10 is the cleanest orientation example: orientation alone blocked the first check and never came within tolerance. Case 1 eventually satisfied orientation, while its horizontal error persisted. A fleeting pad touch with an open gripper is possible; the simulator requires both pads on the cube at the same 2 ms substep to score a grasp.","",
           "| Frozen condition | First in approach | First in descent | No geometry threshold crossing | Never commanded close |",
           "|---|---:|---:|---:|---:|"]
    for m in ("native","excitation","gate"):
        rr=[r for r in pairs if r["mode"]==m]
        c=Counter(r["event"]["phase"] if r["event"] else "none" for r in rr)
        text.append(f"| {m} | {c['approach']} | {c['descend']} | {c['none']} | {sum(not r['handoff']['ever_closed'] for r in rr)}/12 |")
    text+=["","## Fresh placement 3 · cube placed physically, episode failed on retreat","",
           "Native E120 established bilateral contact, lifted and transported the cube, and lowered it over the destination. The last pad contact occurred 4 ms into release. The cube touched the table 64 ms into release. At the end of settling it was **0.576 mm** from the target center at a height of **214.928 mm**, with no finger contact and effectively zero velocity.","",
           "The only failed scoring predicate was the episode-wide forbidden-contact check. The first forbidden contact occurred on **retreat command 2, 72 ms into retreat**. The left finger pad touched two arm geometries, attached to MuJoCo bodies **link1** and **link2**. At that instant the cube was already at its final target error. The gate followed the native branch exactly. Under unconditional scaling the same contact type first occurred 48 ms into retreat; the cube ended 1.385 mm from the center. Both remained within the 25 mm placement radius. These are scored failures under the original collision rule.","",
           "![Height and horizontal placement error through release and retreat](case03_cube.png)","",
           "| Native phase end | Cube height (mm) | XY error (mm) | Bilateral contact substeps | Forbidden contact substeps |",
           "|---|---:|---:|---:|---:|"]
    for r in q["timeline"][3:]:
        text.append(f"| {r['phase']} | {r['end_z_mm']:.2f} | {r['end_xy_error_mm']:.2f} | {r['bilateral_ticks']} | {r['bad_ticks']} |")
    text+=["","## Measurement and comparison limits","",
           "The E202 detector flags 8 mm excess horizontal or cube drift error, 12 mm excess height error, or 0.08 excess tool-axis error over three consecutive matched commands. In approach, horizontal excess also requires a 0.20 excess fraction of initial horizontal gap remaining; height is omitted. Unequal phase endpoints are checked separately. The close controller itself uses different absolute thresholds: horizontal gap ≤8 mm, height error ≤12 mm, tool-axis error <0.08 and cube displacement ≤8 mm, measured relative to the applicable grasp goal. We reproduced the controller's readiness decisions at entry and on every attempted retry.","",
           "Nearest successful native controls were 55–184 mm away in the workspace and used different calibration seeds. The earliest flagged phase agreed across all three eligible native successful controls for 8/12 cases. Location and seed differences limit causal interpretation of the onset comparisons. The commanded aperture, contact events, and terminal score predicates are direct replay measurements. Alternative controls and half/double detector thresholds are recorded for every pair.","",
           f"There are 36 method-by-placement comparisons. We passively replayed {len(checked)} distinct failure and control trajectories, verified the saved states and task traces exactly, and checked every 40 ms contact summary and bilateral grasp flag against 2 ms substeps. For each of the 12 gate episodes we verified the full original trajectory against its selected branch. E120 weights, online update, recovery and interaction budget remained frozen as in E213.","",
           f"[All {nclips} videos](videos/index.html) · [Placement 3 release and retreat close-up](videos/case03_retreat.mp4) · [Per-case first divergences](first_divergences.csv) · [Readiness checks and alternative controls](comparisons.json) · [Complete score and lifted-cube timelines](lifted_cube.json) · [Protocol](protocol.json)"]
    (ROOT/"report.md").write_text("\n".join(text)+"\n",encoding="utf8")
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for name in ("fresh_failure_audit","fresh_failure_compare","fresh_failure_videos","fresh_failure_report"):
        shutil.copyfile(Path(__file__).with_name(name+".py"),src/(name+".py"))
    inputs=[audit.FRESH/"lock.json",audit.OLD/"lock.json",audit.FRESH/"result_hashes.json",audit.OLD/"result_hashes.json"]
    for group,mode,i in checked:
        p=audit.archive(group,mode,i)
        name=audit.rule.prev.stem(i)
        inputs.extend(p/sub/(name+ext) for sub,ext in (("trials",".json"),("states",".npz"),("states",".xml")))
    save(ROOT/"input_hashes.json",{str(p):audit.base.digest(p) for p in inputs})
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():audit.base.digest(p) for p in sorted(ROOT.rglob("*"))
                                  if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    main()
