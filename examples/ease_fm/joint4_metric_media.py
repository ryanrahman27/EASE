"""Render E209 outcomes, annotated descent replays and the motion-channel attribution figure."""
import csv
from contextlib import ExitStack

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from .grasp_comparison_videos import render,gallery
from .joint4_metric_attribution import ROOT, prev, CHANNELS

LABELS=("World X","World Y","World Z","Tool axis X","Tool axis Y","Tool axis Z")


def main():
    with (ROOT/"metric_contributions.csv").open() as f:
        rows=list(csv.DictReader(f))
    values=np.array([[float(r[c+"_mrad"]) for c in CHANNELS] for r in rows])
    cmds=np.array([int(r["command"]) for r in rows])
    h=max(abs(values.ravel()))
    fig,axes=plt.subplots(2,1,figsize=(10,6.3),layout="constrained",sharex=True,
                          gridspec_kw={"height_ratios":[1,1.5]})
    for key,label in (("miss_issued_mrad","Miss"),("success_issued_mrad","Success")):
        axes[0].plot(cmds,[float(r[key]) for r in rows],label=label)
    axes[0].set_ylabel("Issued J4 (mrad)")
    axes[0].legend(frameon=False,ncol=2)
    im=axes[1].imshow(values.T,origin="upper",aspect="auto",extent=[8.5,100.5,5.5,-.5],
                      cmap="RdBu_r",vmin=-h,vmax=h)
    axes[1].set(yticks=range(6),yticklabels=LABELS,xlabel="Descent command")
    fig.colorbar(im,ax=axes[1],label="Contribution to J4 difference (mrad)")
    for ax in axes:
        ax.axvline(59.5,color="#555555",linestyle="--",linewidth=1)
    axes[0].set_title("Case 100 · The successful arm starts its recovery route at command 60")
    fig.savefig(ROOT/"descent_metric.png",dpi=160)
    plt.close(fig)

    vids=ROOT/"videos"
    vids.mkdir(exist_ok=True)
    specs=[(label,ROOT/"baseline"/side,prev.stem(prev.PAIR[side]["case"])) for side,label in
           zip(prev.SIDES,("Missed grasp","Successful placement"))]
    full=render(vids/"complete_pair.mp4","Case 100   /   frozen E120",specs,
                [("descend",8,"issued J4 separates"),("descend",16,"compare motion estimates"),
                 ("descend",59,"right arm starts recovery route")],True)
    focus=vids/"descent_estimates.mp4"
    frames=0
    with ExitStack() as stack:
        tracks=[]
        for label,folder,name in specs:
            m=mujoco.MjModel.from_xml_path(str(folder/"states"/(name+".xml")))
            d=mujoco.MjData(m)
            renderer=mujoco.Renderer(m,height=224,width=384)
            stack.callback(renderer.close)
            logs=prev.read(folder/"descent.json")
            trial=prev.read(folder/"trials"/(name+".json"))
            with np.load(folder/"states"/(name+".npz")) as f:
                states=f["states"]
            cam=mujoco.MjvCamera()
            cam.lookat[:]=[*trial["trace"][0]["object"][:2],.28]
            cam.distance,cam.azimuth,cam.elevation=.72,128,-24
            tracks.append((label,m,d,renderer,logs,states,cam,trial))
        with imageio.get_writer(focus,fps=15,codec="libx264",quality=7,macro_block_size=16) as out:
            for idx,r in enumerate(rows[:16]):
                k=int(r["command"])
                frame=np.full((448,768,3),(18,28,38),np.uint8)
                def line(s,x,y,size=.50,color=(230,236,239)):
                    cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
                line(f"Case 100   /   Descent command {k}   /   frozen E120",14,25,.6)
                for t,(label,m,d,ren,logs,states,cam,trial) in enumerate(tracks):
                    rec=logs[k-1]
                    i=rec["global_command"]-1
                    d.qpos[:],d.qvel[:]=states[i,:m.nq],states[i,m.nq:]
                    mujoco.mj_forward(m,d)
                    np.testing.assert_allclose(d.site_xpos[m.site("grasp_center").id],trial["trace"][i]["position"],atol=1e-11)
                    x=384*t
                    line(label,x+13,50)
                    ren.update_scene(d,cam)
                    frame[59:283,x:x+384]=ren.render()
                    line(f"J4 issued {1000*rec['executed_command'][3]:+.1f} mrad",x+14,307)
                line("Effect of each motion estimate on the joint-4 command",14,339,.53)
                for j,(label,v) in enumerate(zip(LABELS,values[idx])):
                    x=14+(j//3)*384
                    line(f"{label:<11} {v:+6.1f} mrad",x,365+22*(j%3),.47)
                line("Positive shifts the missed arm toward a more positive joint-4 command.",14,434,.43)
                count=30 if k in (9,17,18) else 8
                for _ in range(count):
                    out.append_data(frame)
                frames+=count
    with imageio.get_reader(focus) as rd:
        assert rd.count_frames()==frames and rd.get_data(frames-1).shape==(448,768,3)
    gallery(vids,"E209 · E120 motion estimates on case 100",
            "Both clips replay the original simulated states. The close-up shows descent commands 9–24 in slow motion. Each channel value measures a contribution to the clearance solver output in offline swaps. The complete episodes carry the original grasp and placement scores.",
            [dict(file=focus.name,frames=frames,sha256=prev.frozen.digest(focus),caption="Joint 4 at first divergence"),
             dict(full,caption="Full missed grasp and successful placement")])


if __name__=="__main__":
    main()
