"""Synchronized, event-labeled contact replays for E188."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import sys
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio

from .contact_reversal import ROOT, archives, scene_dir, read, save, digest
from .contact_reversal_metrics import branch


def render(xy,cal,memory,*,root=None,where=None,heading=None,components=None):
    if root is None:
        root=scene_dir(xy,cal) if cal==memory else ROOT/f"xy_{xy}_state_{cal}_memory_{memory}"
    if where is None:where=ROOT/"videos"
    if heading is None:heading=f"Placement {xy}   |   Calibration state {cal} / history {memory}"
    basename=root.name
    tracks=[]
    for method in ("E120","switch"):
        folder,stem,log=archives(root,cal,method)
        if not (root/f"{method}_events.json").exists():branch(xy,cal,method,root)
        ev=read(root/f"{method}_events.json")
        trial=read(folder/"trials"/(stem+".json"))
        m=mujoco.MjModel.from_xml_path(str((folder/"states"/(stem+".xml")).resolve()))
        d=mujoco.MjData(m);ren=mujoco.Renderer(m,height=352,width=448)
        obj=m.body("object").id;site=m.site("grasp_center").id
        cam=mujoco.MjvCamera();cam.lookat[:]=[*trial["trace"][0]["object"][:2],.26]
        cam.distance=.68;cam.azimuth=128;cam.elevation=-25
        states=np.load(folder/"states"/(stem+".npz"))["states"]
        tracks.append((ev,trial,m,d,ren,obj,site,cam,states,read(root/f"{method}_steps.json")))
    sw=tracks[0][0]["switch"];assert sw==tracks[1][0]["switch"]
    np.testing.assert_array_equal(tracks[0][8][:sw],tracks[1][8][:sw])
    focus={sw}
    for ev,*_ in tracks:
        focus.update(ev["events"][k]["action"] for k in ("planning_attempted","first_contact","close_ready") if k in ev["events"])
    end=max(len(tr[8]) for tr in tracks)-1
    i=0;indices=[]
    while i<end:
        slow=any(abs(i-n)<=7 for n in focus)
        stride=1 if slow else (2 if i<115 else 6)
        indices.append((i,stride));i=min(end,i+stride,min((k-7 for k in focus if k-7>i),default=end))
    indices.append((end,1))
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    file=where/f"{basename}.mp4";writer=imageio.get_writer(file,fps=12.5,codec="libx264",quality=8,macro_block_size=16)
    frames=0
    try:
        for idx,stride in indices:
            im=Image.new("RGB",(896,464),"#142027");dr=ImageDraw.Draw(im)
            dr.text((12,5),f"{heading}   |   Action {idx}   |   {stride/2:g}x",fill="white",font=font)
            for j,(ev,t,m,d,ren,obj,site,cam,st,meta) in enumerate(tracks):
                h=min(idx,len(st)-1); row=t["trace"][h]
                d.qpos[:]=st[h,:m.nq];d.qvel[:]=st[h,m.nq:];mujoco.mj_forward(m,d)
                np.testing.assert_allclose(d.xpos[obj],row["object"],rtol=0,atol=1e-12)
                np.testing.assert_allclose(d.site_xpos[site],row["position"],rtol=0,atol=1e-12)
                ren.update_scene(d,cam);off=448*j;im.paste(Image.fromarray(ren.render()),(off,49))
                dr.text((off+12,27),"Online E120" if j==0 else f"E120 to analytical at action {sw}",fill="#b4e6df",font=font)
                events=ev["events"]
                triggered=events.get("planning_attempted",{}).get("action",end+1)<=h
                planner=("route found" if "route_active" in events else "route unavailable") if triggered else "no route requested"
                pads=", ".join(s.replace("gripper_","").replace("_"," ") for s in meta[h]["pads"]) or "none"
                label=row["phase"] if h<len(st)-1 else ("Finished: success" if t["success"] else "Finished: failure")
                dr.text((off+12,403),f"{label}  |  {planner}",fill="white",font=font)
                dr.text((off+12,424),f"Cube contact: {pads}  |  XY drift {meta[h]['drift_mm']:.1f} mm",fill="#eed6a4",font=font)
            if idx==sw:im.save(where/f"{basename}.jpg",quality=88)
            writer.append_data(np.asarray(im));frames+=1
        for _ in range(12):writer.append_data(np.asarray(im));frames+=1
    finally:
        writer.close()
        for tr in tracks:tr[4].close()
    reader=imageio.get_reader(file)
    try:assert reader.count_frames()==frames
    finally:reader.close()
    record=dict(placement=xy,physical_cal=cal,file=file.name,frames=frames,sha256=digest(file),
         E120=tracks[0][0]["outcome"],switch=tracks[1][0]["outcome"],verified_rendered_states=True)
    if components is None:record["memory"]=memory
    else:record["components"]=components
    save(where/f"{basename}.json",record)


if __name__=="__main__":render(*map(int,sys.argv[1:]))
