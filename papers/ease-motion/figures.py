"""Build the paper's vector figures from E233 records, without simulation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"outputs"/"ease_efficient_ik_v1"
data = json.loads((OUT/"results.json").read_bytes())
pace = json.loads((OUT/"pace/per_episode.json").read_bytes())
ink,teal,orange,blue = "#17334D","#007970","#B45324","#3458A1"
plt.rcParams.update({"pdf.fonttype":42,"font.size":9.5,"text.color":ink,"axes.labelcolor":ink,
                     "axes.titlecolor":ink,"xtick.color":ink,"ytick.color":ink})
keys = ["short","memory","measured"]
colors = [orange,teal,blue]
labels = ["One-step ridge","Two-step ridge","Model IK"]
markers = ["^","o","s"]


def style(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#dce4eb",lw=.6)
    ax.tick_params(length=0,pad=4)


def save(fig,name):
    for directory in (HERE,OUT):
        fig.savefig(directory/f"{name}.png",dpi=200,bbox_inches="tight",pad_inches=.05)
    fig.savefig(HERE/f"{name}.pdf",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def tradeoff():
    fig,axs = plt.subplots(1,2,figsize=(7.25,2.95))
    fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.78,wspace=.19)
    for ax,group,title in zip(axs,["familiar","external"],["Four development designs","Two held-out designs"]):
        style(ax)
        ax.set_title(title,weight="bold",pad=6)
        ax.set_xlim(2.1,4.7)
        ax.set_ylim((0,8.3) if group=="familiar" else (9,20.5))
        ax.set_xticks([2.5,3,3.5,4,4.5])
        for k,c,m in zip(keys,colors,markers):
            pts = {z["index"]:z for z in data[group]["curves"][k]}
            for z in pts.values():
                ax.scatter(z["travel_rad"],z["rmse_mm"],s=32,marker=m,edgecolor=c,facecolor="white",lw=1)
            r = data[group]["methods"][k]
            ax.scatter(r["travel_rad"],r["rmse_mm"],s=63,marker=m,edgecolor="white",lw=.6,facecolor=c,zorder=5)
    axs[0].set_ylabel("Mean position RMSE (mm)")
    fig.text(.51,.07,"Mean joint travel per path (rad)",ha="center")
    handles = [Line2D([],[],marker=m,ls="",color=c,label=l) for c,m,l in zip(colors,markers,labels)]
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,handletextpad=.35,borderaxespad=0)
    save(fig,"tradeoff")


def timing():
    fig,axs = plt.subplots(1,2,figsize=(7.25,2.60))
    fig.subplots_adjust(left=.10,right=.985,bottom=.20,top=.84,wspace=.20)
    for ax,arm,title in zip(axs,["UR5e","iiwa14"],["UR5e  /  six joints","KUKA iiwa 14  /  seven joints"]):
        style(ax)
        ax.set_title(title,weight="bold",pad=16)
        records = [r for r in pace if r["arm"]==arm]
        e = np.array([r["conditions"]["memory"]["common_mm"] for r in records]).reshape(-1,2)
        assert e.shape==(32,2)
        ax.set(xlim=(-.27,1.27),ylim=(0,1.05*max(e.max(),13)),xticks=[0,1],xticklabels=["4.8 seconds","9.6 seconds"])
        ax.axhline(10,color=orange,ls="--",lw=1.3)
        for row in e:
            ax.plot([0,1],row,"o-",color=teal,lw=.85,alpha=.36,ms=3)
        ax.plot([0,1],e.mean(axis=0),color=ink,marker="D",ms=5,lw=2)
        for j in range(2):
            ax.text(j,1.03, f"{(e[:,j]<=10).sum()}/32",transform=ax.get_xaxis_transform(),
                    ha="center",color=teal,weight="bold",fontsize=8)
    axs[0].set_ylabel("Position RMSE (mm)")
    save(fig,"pace")


if __name__=="__main__":
    tradeoff()
    timing()
