"""E233 paired outcomes, servo diagnostics and vector figures for RoMoCo."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OLD = Path("outputs/ease_efficient_ik_v1")
OUT = Path("outputs/ease_motion_factorial_v1")
PAPER = Path("papers/ease-romoco")
ink, teal, rust, grid = "#172b43", "#006f73", "#b14a18", "#d6dee4"
mpl.rcParams.update({"pdf.fonttype":42,"font.size":8,"axes.spines.right":False,
    "axes.spines.top":False,"axes.edgecolor":grid,"axes.labelcolor":ink,
    "xtick.color":ink,"ytick.color":ink,"text.color":ink,"lines.linewidth":1.25,
    "xtick.major.size":2,"ytick.major.size":2,"legend.frameon":False})


def save_csv(name, rows):
    with (OUT/name).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired():
    with (OLD/"paths.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    pairs = []
    fig,ax = plt.subplots(1,2,figsize=(6.9,2.45),sharey=True)
    for a,arm in zip(ax,["UR5e","iiwa14"]):
        db = {(int(r["seed"]),r["method"]):r for r in rows if r["arm"]==arm}
        ids = sorted(i for i,k in db if k=="short")
        assert len(ids)==64
        for i in ids:
            b,c = db[i,"short"],db[i,"memory"]
            dl,de = [float(b[k])-float(c[k]) for k in ("travel_rad","rmse_mm")]
            pairs.append(dict(arm=arm,seed=i,saved_rad=dl,error_reduction_mm=de,
                      improved_both=int(dl>0 and de>0),pass_change=int(c["passed"])-int(b["passed"])))
        x,y = np.array([[p["saved_rad"],p["error_reduction_mm"]] for p in pairs[-64:]]).T
        good = (x>0)&(y>0)
        print(arm, (x>0).sum(),good.sum(),np.median(x))
        a.axhline(0,color=ink,lw=.7)
        a.axvline(0,color=ink,lw=.7)
        for mask,color,mark in ((good,teal,"o"),(~good,rust,"^")):
            a.scatter(x[mask],y[mask],s=19,marker=mark,c=color,edgecolors="white",lw=.4,zorder=3)
        a.set(xlim=(-.32,2.72),ylim=(-15,37),xticks=[0,.5,1,1.5,2,2.5],yticks=[-10,0,10,20,30])
        a.grid(axis="y",color=grid,lw=.45)
        a.set_axisbelow(True)
        a.set_title(("UR5e" if arm=="UR5e" else "iiwa 14")+f"     {(x>0).sum()}/64 less travel    ·    {good.sum()}/64 both",fontsize=8.4,weight="bold",pad=5)
    ax[0].set_ylabel("RMSE reduction (mm)")
    fig.supxlabel("Joint travel saved (rad)     /     one-step minus two-step",fontsize=8,y=.015)
    fig.subplots_adjust(left=.093,right=.995,top=.89,bottom=.205,wspace=.09)
    fig.savefig(PAPER/"paired.pdf")
    plt.close(fig)
    save_csv("paired_e233.csv",pairs)
    candidates = [(float(r["rmse_mm"]),int(r["seed"])) for r in rows if r["arm"]=="UR5e" and r["method"]=="memory"]
    median = np.median([v for v,_ in candidates])
    return min(candidates,key=lambda z:(round(abs(z[0]-median),10),z[1]))[1]


def diagnostics(seed):
    log, trace = [], []
    for cohort in ("primary","pace"):
        folder = OLD if cohort=="primary" else OLD/"pace"
        with (folder/"paths.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        for r in rows:
            arm,k,i = r["arm"],r["method"],int(r["seed"])
            if arm not in ("UR5e","iiwa14") or k not in ("memory","exact","measured"):
                continue
            fast = float(r["duration_s"])==4.8
            if cohort=="primary":
                f = OLD/f"trials/{i}.npz"
                key = dict(memory="memory_33",exact="exact",measured="measured_30")[k]
            else:
                f = folder/f"{i}.npz"
                key = ("1_" if fast else "2_")+k
            with np.load(f) as p:
                cmd = p[key+"_command"]
                q = np.vstack([p["cal_state"][-1],p[key+"_state"]])
                diff = cmd-q[:-1]
                hit = np.any(abs(diff)>=.04-1e-10,axis=1)
                assert np.max(abs(diff))<.04000001
                target = p["target" if fast else "slow_target"]
                actual = p[key+"_xyz"]
                assert abs(np.linalg.norm(actual-target)*1000/np.sqrt(len(cmd))-float(r["rmse_mm"]))<1e-8
                # Oracle time shift for description only. Compare the same samples for each shift.
                residual = [1000*np.sqrt(np.mean(np.sum((actual[6:]-target[6-h:len(cmd)-h])**2,axis=1))) for h in range(7)]
                log.append(dict(cohort=cohort,**r,commands=len(hit),hits=int(hit.sum()),fraction=hit.mean(),
                        best_shift=int(np.argmin(residual)),unshifted_mm=residual[0],best_shift_mm=min(residual)))
                if i==seed:
                    j = np.argmax(np.ptp(target,axis=0))
                    ref = p["cal_xyz"][-1,j]
                    x,y = 1000*(target[:,j]-ref),1000*(actual[:,j]+p["noise"][:,j]-ref)
                    trace.extend(dict(seed=i,method=k,time_s=(t+1)/25,axis="XYZ"[j],target_mm=x[t],
                                      observed_mm=y[t],at_limit=int(hit[t])) for t in range(len(hit)))
                    print(log[-1],"XYZ"[j])
    save_csv("servo_e233.csv",log)
    save_csv("trace_e233.csv",trace)
    for cell in sorted(set((r["cohort"],r["arm"],r["duration_s"],r["method"]) for r in log)):
        a = [r for r in log if (r["cohort"],r["arm"],r["duration_s"],r["method"])==cell]
        print(cell, np.round(np.mean([[r[k] for k in ["fraction","best_shift","unshifted_mm","best_shift_mm"]] for r in a],0),4),
              "median shift",np.median([r["best_shift"] for r in a]))
    fig,(a,b) = plt.subplots(2,1,figsize=(3.38,2.58),sharex=True,gridspec_kw={"height_ratios":[3,1]})
    for k,col,ls,label in [("memory",teal,"-","Two-step"),("exact",rust,"--","Exact IK")]:
        z = [r for r in trace if r["method"]==k]
        t = np.array([r["time_s"] for r in z])
        if k=="memory":
            a.plot(t,[r["target_mm"] for r in z],color=ink,lw=1.15,label="Target")
        a.plot(t,[r["observed_mm"] for r in z],ls,color=col,lw=1.2,label=label)
        hits = np.array([r["at_limit"] for r in z],bool)
        b.vlines(t[hits],int(k=="memory")-.29,int(k=="memory")+.29,color=col,lw=1.35)
    a.set_ylabel(z[0]["axis"]+" offset (mm)")
    a.legend(loc="lower center",bbox_to_anchor=(.5,.99),ncol=3,fontsize=7.3,columnspacing=.85,handlelength=1.65,handletextpad=.4)
    a.grid(axis="y",lw=.45,color=grid)
    b.set(ylim=(-.5,1.5),yticks=[0,1],yticklabels=["Exact IK","Two-step"],xlabel="Time (s)",xlim=(0,4.82),xticks=np.arange(0,4.81,.8))
    fig.subplots_adjust(left=.195,right=.97,top=.855,bottom=.19,hspace=.17)
    fig.savefig(PAPER/"trace.pdf")
    plt.close(fig)


def diagram():
    fig,a = plt.subplots(figsize=(3.4,1.83))
    a.set(xlim=(0,100),ylim=(0,55))
    a.axis("off")
    def box(x,y,w,h,s,c):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.15,rounding_size=1.2",edgecolor=c,facecolor=c+"0b",lw=.85))
        a.text(x+w/2,y+h/2,s,color=c,ha="center",va="center",fontsize=7.6)
    def edge(x,y,r,s):
        a.annotate("",xy=(r,s),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=.86,color=ink,shrinkA=0,shrinkB=0))
    box(1,39,39,14,"Eight probes\nJoint response $s$",ink)
    box(1,17,39,16,"Displacements\nRidge fit $B_t$",teal)
    box(55,34,44,17,"Damped inverse\nStep and joint limits",ink)
    box(55,12,44,13,"Simulated arm\n40 ms per step",rust)
    edge(40,46,55,46)
    a.plot([40,47,47],[25,25,37.5],lw=.86,color=ink)
    edge(47,37.5,55,37.5)
    edge(77,34,77,25)
    a.text(80,29.5,"$q^{cmd}$",va="center")
    a.plot([77,77,21],[12,3,3],lw=.86,color=ink)
    edge(21,3,21,17)
    a.text(48,5,"Angles and tool position",ha="center",fontsize=7.2)
    a.text(76,52.3,"Target error",ha="center",fontsize=7.4)
    fig.subplots_adjust(0,0,1,1)
    fig.savefig(PAPER/"controller.pdf")
    plt.close(fig)


def interaction():
    with (OUT/"means.csv").open() as fp:
        db = {(r["arm"],r["condition"]):float(r["travel_rad"]) for r in csv.DictReader(fp)}
    fig,axes = plt.subplots(1,2,sharey=True,figsize=(3.39,2.04))
    for a,arm in zip(axes,["UR5e","iiwa14"]):
        for lag,c,shape,ls in [("1",ink,"s","--"),("2",teal,"o","-")]:
            y = [db[arm,"L"+lag+h] for h in ["S","L"]]
            a.plot([0,1],y,ls,marker=shape,ms=4,color=c,
                   label="One command" if lag=="1" else "Two commands")
            for i,v in enumerate(y):
                a.annotate(f"{v:.2f}",(i,v),xytext=(0,5 if lag=="1" else -11),
                           ha="center",textcoords="offset points",color=c,fontsize=7)
        a.set(xlim=(-.28,1.28),ylim=(3,5.02),xticks=[0,1],xticklabels=["12 pairs","Full"])
        a.set_title("UR5e" if arm=="UR5e" else "iiwa 14",fontsize=8,weight="bold")
        a.grid(axis="y",color=grid,lw=.5)
    axes[0].set_ylabel("Mean travel (rad)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,fontsize=7.4)
    fig.subplots_adjust(left=.19,right=.987,top=.739,bottom=.15,wspace=.15)
    fig.savefig(PAPER/"interaction.pdf")
    plt.close(fig)


if __name__=="__main__":
    diagnostics(paired())
    diagram()
    interaction()
