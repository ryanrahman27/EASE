"""Render the recorded E198 MuJoCo states, grouped by arm and actual outcome."""
import os
os.environ.setdefault("MUJOCO_GL","glfw" if os.name=="nt" else "egl")
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from pathlib import Path
from prospective_calibration_panel import ROOT, digest, read, save


def render(row, folder, specs=None):
    case=row["case"];tracks=[]
    if specs is None:
        specs=[]
        for key,step in (("baseline",0),("a3",3),("a6",6)):
            branch=step if row["eligible"] else 0
            path=ROOT/f"case_{case}/after_{branch}" if branch else ROOT/"online"
            stem=f"{case}_after_{branch}_frozen_bias" if branch else f"{case}_e120_ensemble_frozen_bias"
            title=("E120" if step==0 else f"Switch at {step}") if branch or not step else "Fallback to E120"
            specs.append((key,title,path,stem))
    for key,title,path,stem in specs:
        trial=read(path/"trials"/(stem+".json"))
        assert trial["body"]==row["body"] and trial["success"]==row["success"][key]
        m=mujoco.MjModel.from_xml_path(str(path/"states"/(stem+".xml")))
        with np.load(path/"states"/(stem+".npz")) as pack:
            state=pack["states"]
        assert len(state)==len(trial["trace"])
        tracks.append((m,mujoco.MjData(m),mujoco.Renderer(m,height=208,width=288),state,trial["trace"],
                       m.body("object").id,m.site("grasp_center").id))
    cam=mujoco.MjvCamera()
    cam.lookat[:]=[*tracks[0][4][0]["object"][:2],.28]
    cam.distance,cam.azimuth,cam.elevation=.90,128,-26
    last=max(len(t[3]) for t in tracks)-1
    indices=sorted({*range(0,last,6),last,*[v for v in (row["k3"],row["k6"]) if v is not None and v<=last]})
    video=folder/f"arm_{row['body']}_case_{case}.mp4"
    with imageio.get_writer(video,fps=15,codec="libx264",quality=7,macro_block_size=16) as writer:
        for i in indices:
            frame=np.full((304,864,3),27,np.uint8)
            def label(s,x,y,color=(237,239,241)):
                cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
            label(f"Arm {row['body']}   |   Placement {case}   |   {row['category']}   |   {i*.04:.2f} s",10,22)
            for j,(m,d,renderer,states,trace,obj,site) in enumerate(tracks):
                h=min(i,len(states)-1)
                d.qpos[:],d.qvel[:]=states[h,:m.nq],states[h,m.nq:]
                mujoco.mj_forward(m,d)
                np.testing.assert_allclose(d.xpos[obj],trace[h]["object"],atol=1e-10,rtol=0)
                np.testing.assert_allclose(d.site_xpos[site],trace[h]["position"],atol=1e-10,rtol=0)
                renderer.update_scene(d,cam)
                x=j*288
                frame[57:265,x:x+288]=renderer.render()
                key,title=specs[j][:2]
                chosen=key==row["choice"]
                label(title+("  [selected]" if chosen else ""),x+8,47,(129,224,194) if chosen else (237,239,241))
                status=trace[h]["phase"] if h<len(states)-1 else ("Placed" if row["success"][key] else "Task failed")
                label(status,x+8,288)
            writer.append_data(frame)
        for _ in range(10):writer.append_data(frame)
    for t in tracks:t[2].close()
    with imageio.get_reader(video) as reader:
        assert reader.count_frames()==len(indices)+10
        reader.get_data(len(indices)+9)
    return dict(case=case,body=row["body"],category=row["category"],success=row["chosen_success"],choice=row["choice"],
                file=video.name,sha256=digest(video),frames=len(indices)+10)


def main():
    rows=read(ROOT/"paired.json")
    selected={r["case"]:r for r in read(ROOT/"video_selection.json")}
    for body in sorted({r["body"] for r in rows}):
        for success in (True,False):
            if any(r["body"]==body and r["chosen_success"]==success for r in selected.values()):
                continue
            matches=[r for r in rows if r["body"]==body and r["chosen_success"]==success]
            if matches:
                r=matches[0]
                selected[r["case"]]=dict(category="Task completed" if success else "Task failed",**r)
    folder=ROOT/"videos";folder.mkdir(exist_ok=True)
    manifest=[]
    for r in sorted(selected.values(),key=lambda r:r["case"]):
        clip=render(r,folder);manifest.append(clip)
        print("Rendered case",r["case"],flush=True)
    assert {(r["body"],r["chosen_success"]) for r in rows}=={(v["body"],v["success"]) for v in manifest}
    save(folder/"manifest.json",manifest)
    study=read(ROOT/'protocol.json')['study']
    html=[f'<!doctype html><meta charset="utf-8"><title>{study} fitting-arm replays</title><style>body{{max-width:950px;margin:2em auto;font:16px system-ui}}video{{width:100%}}</style><h1>Frozen calibration decisions on fitting arms</h1><p>The marked branch is the calibration rule’s choice. Videos replay actual simulated states at accelerated speed. Success and failure examples are included for each arm wherever observed.</p>']
    for c in manifest:
        html.append(f'<h2>Arm {c["body"]} · case {c["case"]}</h2><p>{c["category"]}</p><video preload="none" controls src="{c["file"]}"></video>')
    (folder/"index.html").write_text("\n".join(html),encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        ROOT=Path(sys.argv[1])
    main()

