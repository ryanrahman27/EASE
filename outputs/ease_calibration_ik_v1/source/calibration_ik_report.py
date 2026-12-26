"""Rebuild the E231 figure, supplementary cost comparison and reproducibility archive."""
import platform
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import cv2
from . import calibration_ik as study

ROOT = study.ROOT
INK,TEAL,RUST = "#16314B","#00796F","#B24C27"


def additional(rows):
    draws = np.random.default_rng(231).integers(32,size=(4,20000,32))
    def measure(v):
        a = np.array(v).reshape(4,32,2)
        means = a.mean(axis=(0,1))
        sampled = np.mean([x[idx].mean(axis=1) for x,idx in zip(a,draws)],axis=0)
        return dict(mean=means.tolist(),difference=float(means[0]-means[1]),
                    ci95=np.percentile(sampled[:,0]-sampled[:,1],[2.5,97.5]).tolist(),
                    ratio=float(means[0]/means[1]),
                    ratio_ci95=np.percentile(sampled[:,0]/sampled[:,1],[2.5,97.5]).tolist())
    out = {}
    for s in ("exact","moderate","large"):
        pairs = [[r["conditions"][method] for method in study.METHODS[:2]] for r in rows if r["scenario"]==s]
        out[s] = dict(travel_rad=measure([[x["joint_travel_rad"] for x in pair] for pair in pairs]),
                      lap_mm=[measure([[x["loops_mm"][i] for x in pair] for pair in pairs]) for i in range(2)],
                      pass_rate=measure([[float(x["passed"]) for x in pair] for pair in pairs]))
    study.save(ROOT/"supplement.json",out)
    return out


def figure(result,extra):
    plt.rcParams.update({"text.color":INK,"xtick.color":INK,"ytick.color":INK,
                         "font.size":11,"axes.labelcolor":INK,"axes.titlecolor":INK})
    fig,(ax,br) = plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={"width_ratios":[1.55,1]})
    fig.subplots_adjust(left=.136,right=.955,top=.74,bottom=.26,wspace=.48)
    fig.text(.04,.90,"Tracking accuracy and joint travel",fontsize=21,weight="bold")
    fig.text(.04,.82,"E231   /   128 simulated paths   /   Moderate calibration errors   /   Both controllers observe the tool",fontsize=12)
    for g in (ax,br):
        for sp in g.spines.values():
            sp.set_visible(False)
        g.set_axisbelow(True)
        g.grid(axis="x",color="#DFE6EC")
        g.tick_params(length=0,pad=7)
    ax.set_title("Adaptive minus model IK  (mm RMSE)",loc="left",weight="bold",pad=17)
    ax.axvline(0,color=INK,lw=1.3)
    ax.set(ylim=(-.55,4.55),xlim=(-2,1.6),xticks=[-2,-1,0,1],
           yticks=range(5),yticklabels=["Kinova Gen3","Panda","OpenArm","PiperX","Mean"])
    for i,k in enumerate([result["overall"],*result["arms"].values()]):
        r = k["moderate"]["adaptive_minus_measured"]
        x = r["mean"]
        lo,hi = r["ci95"]
        c = TEAL if x<0 else RUST
        ax.errorbar(x,4-i,xerr=[[x-lo],[hi-x]],fmt="D" if i==0 else "o",color=c,lw=2.5,capsize=4)
        ax.text(x,4-i+.20,f"{x:+.2f}",color=c,weight="bold",ha="center")
    ax.set_xlabel("Lower favors adaptive IK",labelpad=11)
    br.set_title("Mean joint travel  (rad)",loc="left",weight="bold",pad=17)
    travel = extra["moderate"]["travel_rad"]["mean"]
    br.set(ylim=(-.6,1.6),xlim=(0,4.25),yticks=[1,0],yticklabels=["Adaptive","Model IK"])
    br.barh([1,0],travel,height=.32,color=[TEAL,INK])
    for i,v in enumerate(travel):
        br.text(v+.09,1-i,f"{v:.2f}",va="center",weight="bold")
    br.set_xlabel("Sum of absolute joint changes",labelpad=11)
    fig.text(.04,.098,"Bars on the left show paired 95% intervals across poses within each fixed design. Travel is measured at 25 Hz.",fontsize=10.5)
    fig.text(.04,.047,"Static errors in the IK model only    /    2° per joint    /    4° base yaw    /    20 mm tool offset",fontsize=10.5)
    fig.savefig(ROOT/"comparison.png",dpi=160)
    plt.close(fig)


def main():
    study.verify()
    result = study.read(ROOT/"results.json")
    extra = additional(study.read(ROOT/"per_episode.json"))
    figure(result,extra)
    source = ROOT/"source"
    source.mkdir(exist_ok=True)
    for p in [*Path(__file__).parent.glob("calibration_ik*.py"),Path(study.prev.__file__),
              Path(study.prev.__file__).with_name("known_arm_tracking_video.py")]:
        shutil.copyfile(p,source/p.name)
    study.save(ROOT/"runtime.json",dict(python=platform.python_version(),numpy=np.__version__,
               mujoco=mujoco.__version__,opencv=cv2.__version__,matplotlib=matplotlib.__version__))
    print(extra["moderate"])


if __name__=="__main__":
    main()
