"""Plot the two geometric entry errors on 29 matched native E120 trials."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .grasp_divergence_replay import ROOT,read,save,digest


def main():
    pairs=read(ROOT/"paired_results.json")
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.9),layout="constrained")
    for ax,key,limit,title in zip(axes,("xy_mm","height_mm"),(8,12),("Horizontal error","Absolute height error")):
        ax.axhspan(0,limit,color="#e6f1ec")
        for panel,color in [("E198","#275c88"),("E199","#bb591e")]:
            values=[(r["native_control"]["metrics"][key],r["native_failure"]["metrics"][key]) for r in pairs if r["panel"]==panel]
            for g,f in values:ax.plot([0,1],[g,f],color=color,alpha=.32,linewidth=.8)
            ax.scatter([0]*len(values),[g for g,_ in values],color=color,s=13,label=panel)
            ax.scatter([1]*len(values),[f for _,f in values],color=color,s=13)
        ax.axhline(limit,ls="--",lw=.9,color="#53665d");ax.set(xlim=(-.30,1.30),ylim=(0,None),title=title,
            xticks=[0,1],xticklabels=["Grasp control","No-grasp failure"],ylabel="Error at close entry (mm)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False,loc="upper left")
    fig.suptitle("Same-arm grasp pairs at the start of closing")
    fig.savefig(ROOT/"close_entry_errors.png",dpi=170)
    plt.close(fig)
    report=ROOT/"report.md";s=report.read_text(encoding="utf8")
    if "(close_entry_errors.png)" not in s:
        s=s.replace("## Same-placement calibration intervention","![Horizontal and vertical error at close entry](close_entry_errors.png)\n\nEach line connects one failure to its selected same-arm control. Green bands mark the corresponding geometric tolerances. Controls can repeat.\n\n## Same-placement calibration intervention")
        report.write_text(s,encoding="utf8")
    import shutil
    from pathlib import Path
    shutil.copyfile(__file__,ROOT/"source"/Path(__file__).name)
    hashes=read(ROOT/"result_hashes.json")
    for path in ("close_entry_errors.png","report.md","source/"+Path(__file__).name):hashes[path]=digest(ROOT/path)
    save(ROOT/"result_hashes.json",hashes)


if __name__=="__main__":main()

