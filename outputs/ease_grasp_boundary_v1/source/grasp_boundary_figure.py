"""Plot one narrowed, fixed-calibration grasp pair through descent."""
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .grasp_boundary_report import ROOT,PANELS,read,save,digest,endpoint_trace


def main():
    pairs=read(ROOT/"paired_results.json")
    # Illustrative fixed-seed case with a sustained vertical separation and a full placement.
    r=next(r for r in pairs if r["panel"]=="E198" and r["failure"]==100)
    tasks=read(PANELS[r["panel"]]/"cases.json")
    fig,axes=plt.subplots(2,1,figsize=(7.5,5),sharex=True,layout="constrained")
    for key,label,col in [("failed_endpoint","No grasp","#af422a"),("grasp_endpoint","Grasp and placement","#276b65")]:
        rec,_=endpoint_trace(r[key],tasks[r["failure"]],tasks[r["control"]])
        ids=np.flatnonzero(rec["phase"]=="descend")
        time=np.arange(1,len(ids)+1)*.04
        axes[0].plot(time,rec["cube_gap"][ids],c=col,label=label,lw=1.8)
        axes[1].plot(time,rec["xyz"][ids,2]*1000,c=col,lw=1.8)
    e=r["first"];assert e["phase"]=="descend"
    for ax in axes:
        ax.axvline(e["phase_command"]*.04,ls=":",c="#333333")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False);axes[0].set_ylabel("Lateral gap to cube (mm)")
    axes[1].axhspan(228,252,color="#326347",alpha=.09,label="Nominal height tolerance")
    axes[1].legend(frameon=False);axes[1].set_ylabel("Gripper height (mm)");axes[1].set_xlabel("Time since descent began (s)")
    fig.suptitle(f"Same arm and calibration, cube locations {r['final_mm']:.1f} mm apart")
    fig.savefig(ROOT/"pair_100_descent.png",dpi=170);plt.close(fig)
    report=ROOT/"report.md";s=report.read_text(encoding="utf8")
    if "(pair_100_descent.png)" not in s:
        s+=f"\n## Example from arm {r['arm']}\n\nFor E198 pair 100, the first sustained threshold crossing was in height at descent command {e['phase_command']} ({e['phase_command']*.04:.2f} s after descent began; dotted line). Before closing, horizontal gripper-to-cube gaps were {r['near_failure']['preclose']['cube_gap_mm']:.1f} mm on the failure and {r['near_grasp']['preclose']['cube_gap_mm']:.1f} mm on the completed placement.\n\n![Descent trajectories of fixed-calibration pair 100](pair_100_descent.png)\n"
        report.write_text(s,encoding="utf8")
    shutil.copyfile(__file__,ROOT/"source"/Path(__file__).name)
    hashes=read(ROOT/"result_hashes.json")
    for k in ["report.md","pair_100_descent.png","source/"+Path(__file__).name]:hashes[k]=digest(ROOT/k)
    save(ROOT/"result_hashes.json",hashes)


if __name__=="__main__":main()

