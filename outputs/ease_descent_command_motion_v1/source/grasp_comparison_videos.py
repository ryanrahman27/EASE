"""Phase-aligned E202 crossed and E203 treatment replays from exact saved states."""
import os
os.environ.setdefault("MUJOCO_GL","glfw" if os.name=="nt" else "egl")
from pathlib import Path
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from .grasp_divergence_replay import ROOT,PANELS,read,save,digest,jobpath,stem
from .lower_approach_panel import ROOT as LOWER

PHASES=("approach","descend","probe","close","lift","transport","lower","release","retreat","settle")


def render(file,title,specs,markers=(),show_motion=False):
    tracks=[]
    actions=[]
    for label,folder,name in specs:
        t=read(folder/"trials"/(name+".json"))
        with np.load(folder/"states"/(name+".npz")) as pack: states=pack["states"]
        m=mujoco.MjModel.from_xml_path(str(folder/"states"/(name+".xml")))
        camera=mujoco.MjvCamera();camera.lookat[:]=[*t["trace"][0]["object"][:2],.28]
        camera.distance,camera.azimuth,camera.elevation=.78,128,-24
        phase=np.array([v["phase"] for v in t["trace"]])
        indices={p:np.flatnonzero(phase==p) for p in PHASES}
        assert len(states)==len(phase) and all(len(idx) for idx in indices.values())
        tracks.append((label,t,states,m,mujoco.MjData(m),mujoco.Renderer(m,height=176,width=320),camera,indices,m.body("object").id,m.site("grasp_center").id))
        if show_motion:
            actions.append(read(folder/"actions"/(name+".json")))
    frames=0
    height=528 if len(tracks)==4 else 304
    if show_motion:
        assert len(tracks)==2
        height=368
    try:
        with imageio.get_writer(file,fps=15,codec="libx264",quality=6,macro_block_size=16) as writer:
            for phase in PHASES:
                end=max(len(t[7][phase]) for t in tracks)-1
                events={min(end,max(0,step)):label for ph,step,label in markers if ph==phase}
                steps=sorted({*range(0,end,4 if phase in ("descend","close") else 8),end,*events})
                for k in steps:
                    im=np.full((height,640,3),(20,29,35),np.uint8)
                    def draw(msg,x,y,size=.45,color=(231,236,236)):
                        cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
                    draw(title,8,20,.52)
                    draw(f"{phase}  /  command {k+1}"+("   |   "+events[k] if k in events else ""),8,43,.45,(255,203,125))
                    for j,(label,t,states,m,d,ren,cam,indices,obj,site) in enumerate(tracks):
                        arr=indices[phase];h=arr[min(k,len(arr)-1)]
                        d.qpos[:],d.qvel[:]=states[h,:m.nq],states[h,m.nq:]
                        mujoco.mj_forward(m,d)
                        entry=t["trace"][h]
                        np.testing.assert_allclose(d.xpos[obj],entry["object"],atol=1e-10,rtol=0)
                        np.testing.assert_allclose(d.site_xpos[site],entry["position"],atol=1e-10,rtol=0)
                        x=(j%2)*320;y=55+(j//2)*229
                        draw(label,x+6,y+13,.41)
                        ren.update_scene(d,cam);im[y+22:y+198,x:x+320]=ren.render()
                        if phase=="settle" and h==len(states)-1:
                            msg="Placed" if t["success"] else ("Grasped; task failed" if t["grasped"] else "No grasp")
                        else:
                            msg=f"pad count {entry['pads']}"+("  /  phase end held" if k>=len(arr) else "")
                        draw(msg,x+6,y+215,.44)
                        if show_motion:
                            a=actions[j][h]
                            issued=1000*np.array(a["executed_command"])
                            measured=1000*(states[h,:len(issued)]-a["q_before"])
                            travel=1000*(np.array(entry["position"])-a["position_before"])
                            for line,(prefix,values) in enumerate([("cmd mrad",issued),("dq   mrad",measured),("XYZ    mm",travel)]):
                                draw(prefix+"   "+"  ".join(f"{v:+.1f}" for v in values),x+6,y+239+20*line,.37)
                            draw(f"At {phase} command {min(k+1,len(arr))}",x+6,y+300,.4)
                    repeat=8 if k in events else 1
                    for _ in range(repeat):writer.append_data(im);frames+=1
            for _ in range(12):writer.append_data(im);frames+=1
    finally:
        for t in tracks:t[5].close()
    with imageio.get_reader(file) as rd:
        assert rd.count_frames()==frames and rd.get_data(frames-1).shape==(height,640,3)
    return dict(file=file.name,frames=frames,sha256=digest(file))


def gallery(folder,title,description,clips):
    save(folder/"manifest.json",clips)
    html=[f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>body{{max-width:800px;margin:2em auto;font:16px system-ui}}video{{width:100%}}</style><h1>{title}</h1><p>{description}</p>']
    for c in clips:
        assert digest(folder/c["file"])==c["sha256"]
        html.append(f'<h2>{c["caption"]}</h2><video controls preload="none" src="{c["file"]}"></video>')
    (folder/"index.html").write_text("\n".join(html),encoding="utf8")


def pairs():
    folder=ROOT/"videos";folder.mkdir(exist_ok=True)
    clips=[]
    for r in read(ROOT/"paired_results.json"):
        p=r["panel"];i=r["failure"];j=r["control"]
        configs=[(f"Failure XY {i} / native calibration",i,i),(f"Successful XY {j} / native calibration",j,j),
                 (f"Failure XY {i} / calibration from {j}",i,j),(f"Successful XY {j} / calibration from {i}",j,i)]
        specs=[(s,jobpath(p,xy,seed),stem(xy)) for s,xy,seed in configs]
        e=r["first"];markers=[]
        if e:
            k=e["phase_command"]-1
            if e["alignment"]=="phase endpoints":
                k=max(sum(v["phase"]==e["phase"] for v in read(d/"trials"/(n+".json"))["trace"]) for _,d,n in specs[:2])-1
            markers.append((e["phase"],k,"native geometry separation"))
        contact=r["first_pad_separation"]
        if contact:markers.append((contact["phase"],(contact["phase_ms"]-1)//40,"native pad contacts differ"))
        name=f"{p}_failure_{i}_control_{j}.mp4";title=f"{p}  /  arm {r['arm']}  /  placements {i} and {j}"
        c=render(folder/name,title,specs,markers)
        clips.append(dict(c,panel=p,failure=i,control=j,caption=title))
        print("Rendered",name,flush=True)
    gallery(folder,"Where the grasps separate","Top row shows the two native E120 trials. Bottom row swaps calibration seeds. Phases start together; a shorter phase holds its final state. Geometry markers compare the top row. Pad counts in the video are unions over 40 ms; the per-case results separately identify simultaneous contacts at 2 ms.",clips)


def treatment(rows):
    folder=LOWER/"videos";folder.mkdir(exist_ok=True);clips=[]
    for p,b in PANELS.items():
        rr=[r for r in rows if r["panel"]==p]
        chosen={}
        for label,test,limit in [
            ("Gained placement",lambda r:r["lower"]["success"] and not r["native"]["success"],8),
            ("Lost placement",lambda r:r["native"]["success"] and not r["lower"]["success"],8),
            ("Gained grasp",lambda r:r["lower"]["grasped"] and not r["native"]["grasped"],4),
            ("Lost grasp",lambda r:r["native"]["grasped"] and not r["lower"]["grasped"],4),
            ("Task success",lambda r:r["lower"]["success"],1),("Task failure",lambda r:not r["lower"]["success"],1)]:
            for r in [v for v in rr if test(v)][:limit]:chosen.setdefault(r["case"],(r,label))
        for i,(r,label) in chosen.items():
            specs=[("E120 / original 330 mm approach",b/"online",stem(i)),
                   ("E120 / lower 300 mm approach",LOWER/p/f"case_{i}",f"{i}_lower_approach_frozen_bias")]
            title=f"{p}  /  arm {r['body']}  /  case {i}  /  {label}"
            c=render(folder/f"{p}_{i}.mp4",title,specs)
            clips.append(dict(c,caption=title,panel=p,case=i,lower_success=r["lower"]["success"]))
    gallery(folder,"Changing the approach height","Simulated states on identical placements and calibration seeds. Each phase starts together and holds at its endpoint when shorter. The right arm is the experimental candidate.",clips)


if __name__=="__main__":pairs()

