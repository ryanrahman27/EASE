"""E232 figures, archival and independent check of saved replay coverage."""
import platform
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from . import travel_ik as study

ROOT = study.ROOT
SECOND = ROOT/"accuracy_first"
INK,TEAL,RUST = "#17334D","#007871","#AE4A27"


def figure():
    fixed = study.read(SECOND/"results.json")["frozen"]["moderate"]
    matched = study.read(ROOT/"refinement/results.json")["moderate"]
    plt.rcParams.update({"text.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"font.size":11})
    fig,axes = plt.subplots(1,2,figsize=(12.4,6.2))
    fig.subplots_adjust(left=.127,right=.962,top=.735,bottom=.23,wspace=.44)
    fig.text(.04,.907,"Tracking on fresh, non-repeating paths",size=21,weight="bold")
    fig.text(.04,.833,"E232    /    Moderate calibration errors    /    32 paths per arm    /    Lower error is better",size=12)
    for ax,source,title,limit in zip(axes,[matched,fixed],
          ["Matched joint travel","Accuracy-first tuning, original step limit"],[62,8.6]):
        ax.set_title(title,loc="left",pad=15,fontsize=13,weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#DCE5ED")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set(ylim=(-.58,4.6),xlim=(0,limit),yticks=range(5),
               yticklabels=["Kinova Gen3","Panda","OpenArm","PiperX","Mean"])
        ax.set_xlabel("Mean position RMSE (mm)",labelpad=10)
        for i,key in enumerate(["overall",*study.prev.ARMS]):
            for j,c in enumerate([RUST,TEAL]):
                val = source[key]["error"]["means"][j]
                y = 4-i+.16-.32*j
                ax.barh(y,val,height=.25,color=c)
                ax.text(val+.018*limit,y,f"{val:.2f}",va="center",fontsize=9,color=c,weight="bold")
    fig.text(.04,.105,"Adaptive IK",color=RUST,weight="bold")
    fig.text(.18,.105,"Conventional IK",color=TEAL,weight="bold")
    fig.text(.37,.105,"Both receive the same tool sensor noise. The two panels use different scales.",fontsize=10)
    fig.text(.04,.044,"Left: offline refinement to within 0.5% travel per path.    Right: fixed gains and damping selected for accuracy, with unequal travel.".replace("Left:","Left panel shows").replace("Right:","Right panel shows"),fontsize=10)
    fig.savefig(ROOT/"comparison.png",dpi=135)
    plt.close(fig)


def verify_videos(folder,mode,scenarios):
    rows = study.read(folder.parent/"per_episode.json")
    clips = study.read(folder/"manifest.json")
    index = (folder/"index.html").read_text(encoding="utf8")
    wanted = {}
    for r in rows:
        if r["mode"]==mode and r["scenario"] in scenarios:
            wanted.setdefault((r["arm"],r["scenario"],tuple(r["conditions"][k]["passed"] for k in study.METHODS)),r)
    assert len(wanted)==len(clips)
    for c in clips:
        path = folder/c["file"]
        assert study.digest(path)==c["sha256"] and c["file"] in index and path.with_suffix(".jpg").exists()
        row = wanted.pop((c["arm"],c["scenario"],tuple(c["passed"])))
        assert row["seed"]==c["seed"] and c["frames"]==160
        if mode=="matched":
            assert row["travel_difference"]<=study.TOL
    assert not wanted
    return dict(count=len(clips),maximum_replay_error_m=max(c["max_replay_error_m"] for c in clips))


def main():
    study.verify(True)
    figure()
    checks = dict(matched=verify_videos(ROOT/"videos","matched",study.SCENARIOS),
                  fixed=verify_videos(SECOND/"frozen_videos","frozen",["moderate"]))
    for folder in (ROOT,SECOND):
        refined = study.read(folder/"refinement/results.json")
        for s in study.SCENARIOS:
            assert refined[s]["overall"]["within_tolerance"]==128
    study.save(ROOT/"checks.json",checks)
    print(checks)
    source = ROOT/"source"
    source.mkdir(exist_ok=True)
    for path in [*Path(__file__).parent.glob("travel_ik*.py"),Path(study.prev.__file__),
                 Path(study.old.__file__),Path(study.prev.__file__).with_name("known_arm_tracking_video.py")]:
        shutil.copyfile(path,source/path.name)
    study.save(ROOT/"runtime.json",dict(python=platform.python_version(),numpy=np.__version__,
                                       mujoco=mujoco.__version__,opencv=cv2.__version__,matplotlib=matplotlib.__version__))


if __name__=="__main__":
    main()
