"""Create the E207 figure, per-arm table, verification manifest, and experiment summary."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .descent_command_motion import ROOT, read, save, sha


def main():
    events = pd.read_csv(ROOT/"first_divergences.csv")
    steps = pd.read_csv(ROOT/"descent_steps.csv")
    joints = pd.read_csv(ROOT/"joint_contributions.csv")
    matched = events[events.alignment != "phase endpoints"].copy()
    matched["command_larger"] = matched.command_component_norm_mm > matched.state_component_norm_mm
    matched.groupby(["panel","arm"]).agg(matched_pairs=("case","size"),
        command_larger=("command_larger","sum"),median_command_mm=("command_component_norm_mm","median"),
        median_state_mm=("state_component_norm_mm","median")).join(
        events.groupby(["panel","arm"]).size().rename("all_pairs")).to_csv(ROOT/"per_arm.csv")
    c = steps[steps.case==100]
    j = joints[joints.case==100].groupby("joint").mean(numeric_only=True)
    fig,(left,right) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for side,label,color in [("f","No grasp","#b14935"),("g","Successful placement","#11796e")]:
        z = np.r_[c.iloc[0][side+"_pre_mm_z"],c[side+"_pos_mm_z"]]
        left.plot(range(len(z)),z,label=label,color=color,linewidth=2.5)
    left.set(xlabel="Descent command",ylabel="Gripper height in world frame (mm)",
             title="Height before the first flagged command",xticks=[0,3,6,9,12,15,18])
    left.legend(frameon=False)
    right.bar(j.index,j.joint_effect_z_mm,color=["#536979" if v!=4 else "#b14935" for v in j.index])
    right.set(xlabel="Joint",ylabel="Contribution to lost descent (mm)",
              title="Command 18, failed minus successful command",xticks=list(j.index))
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(ROOT/"case_100_motion.png",dpi=160)
    plt.close(fig)
    summary = dict(pairs=len(events),arms=int(events.arm.nunique()),matched_events=len(matched),
                   unequal_endpoints=len(events)-len(matched),grasp_side_placed=int(events.grasp_side_placed.sum()),
                   paired_steps=len(steps),native_replays=2*len(steps),
                   command_larger=int(matched.command_larger.sum()),
                   median_matched={k:float(matched[k].median()) for k in
                      ("cmd_difference_mrad","measured_joint_difference_mrad","gripper_motion_difference_mm",
                       "command_component_norm_mm","state_component_norm_mm")},
                   max_native_errors={key:max(steps[t+"_"+key].max() for t in ("f","g"))
                       for key in ("native_error_mm","native_error_mrad","native_axis_error")})
    save(ROOT/"summary.json",summary)
    clips=read(ROOT/"videos/manifest.json")
    assert len(clips)==23
    assert {(c["panel"],c["case"]) for c in clips}==set(zip(events.panel,events.case))
    for clip in clips:
        assert sha(ROOT/"videos"/clip["file"])==clip["sha256"]
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for name in ("descent_command_motion","descent_motion_videos","grasp_comparison_videos","descent_motion_report"):
        shutil.copyfile(Path(__file__).with_name(name+".py"),src/(name+".py"))
    save(ROOT/"result_hashes.json",{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob("*"))
                                    if p.is_file() and p.name!="result_hashes.json"})


if __name__=="__main__":
    main()
