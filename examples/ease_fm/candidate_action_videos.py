"""Synchronized E186 replays of every clean rescue and every lost success."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import sys
import shutil
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from .candidate_action_audit import BASE, OUT, paths, read, save, digest


def cases():
    paired=read(BASE/"paired.json")
    selected=[c for c in paired if (c["policies"]["after_3"]["prevention"] and not c["baseline"]["success"]) or
              (c["baseline"]["success"] and not c["policies"]["after_3"]["outcome"]["success"])]
    return sorted(selected,key=lambda c:(c["case"]!=144,c["baseline"]["success"],c["case"]))


def render(c, *, replay_base=None, output_folder=None, file_stem=None, title=None):
    i=c["case"]; folder=OUT/"videos" if output_folder is None else output_folder
    file_stem=file_stem or f"case_{i}"
    title=title or f"Placement {i}"
    dst=folder/f"{file_stem}.mp4"; record=folder/f"{file_stem}.json"
    if record.exists() and digest(dst)==read(record)["sha256"]:
        return
    base=BASE if replay_base is None else replay_base
    k=read(base/f"case_{i}/after_3/result.json")["switch"]
    branches=[]
    source_paths=paths(i) if replay_base is None else (
        (base/"online",f"{i}_e120_ensemble_frozen_bias"),(base/f"case_{i}/after_3",f"{i}_after_3_frozen_bias"))
    for root,stem in source_paths:
        t=read(root/"trials"/(stem+".json"))
        model=mujoco.MjModel.from_xml_path(str((root/"states"/(stem+".xml")).resolve()))
        data=mujoco.MjData(model)
        states=np.load(root/"states"/(stem+".npz"))["states"]
        assert len(states)==len(t["trace"])
        site=model.site("grasp_center").id; obj=model.body("object").id
        cam=mujoco.MjvCamera(); cam.lookat[:]=[.27,.01,.30];cam.distance=1.5;cam.azimuth=125;cam.elevation=-24
        branches.append((model,data,mujoco.Renderer(model,height=304,width=448),states,t,cam,site,obj))
    np.testing.assert_array_equal(branches[0][3][:k],branches[1][3][:k])
    start=max(0,k-12); end=max(len(b[3]) for b in branches)-1
    # 12.5 fps, normal speed near the decision; 4x later. Include both endpoints.
    cut=min(k+50,end)
    indices=sorted({*range(start,cut,2),*range(cut,end,8),end})
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    writer=imageio.get_writer(dst,fps=12.5,codec="libx264",quality=7,macro_block_size=16)
    frames=0
    try:
        for idx in indices:
            canvas=Image.new("RGB",(896,384),"#131d22"); draw=ImageDraw.Draw(canvas)
            speed="1x" if idx<cut else "4x"
            when="Shared history" if idx<k else "After estimator decision"
            draw.text((12,5),f"{title}   |   {when}   |   {(idx-k)*.04:+.2f} s   |   {speed}",font=font,fill="white")
            for j,(m,d,r,states,t,cam,site,obj) in enumerate(branches):
                h=min(idx,len(states)-1)
                d.qpos[:]=states[h,:m.nq];d.qvel[:]=states[h,m.nq:];mujoco.mj_forward(m,d)
                row=t["trace"][h]
                np.testing.assert_allclose(d.site_xpos[site],row["position"],atol=1e-12,rtol=0)
                np.testing.assert_allclose(d.xpos[obj],row["object"],atol=1e-12,rtol=0)
                r.update_scene(d,camera=cam);canvas.paste(Image.fromarray(r.render()),(448*j,49))
                name="Online E120" if j==0 else "Switch to analytical after 3 commands"
                draw.text((448*j+12,27),name,font=font,fill="#b6dfe6")
                label=row["phase"] if h<len(states)-1 else ("Finished / success" if t["success"] else "Finished / failure")
                draw.text((448*j+12,357),label,font=font,fill="white")
            if idx==indices[0]:canvas.save(folder/f"{file_stem}.jpg",quality=85)
            writer.append_data(np.asarray(canvas));frames+=1
        for _ in range(12):
            writer.append_data(np.asarray(canvas));frames+=1
    finally:
        writer.close()
        for b in branches:b[2].close()
    reader=imageio.get_reader(dst)
    try: assert reader.count_frames()==frames
    finally: reader.close()
    save(record,dict(case=i,file=dst.name,sha256=digest(dst),frames=frames,
                     prefix_steps_verified=k,shown_states_verified=True,
                     online=c["baseline"],switched=c["policies"]["after_3"]["outcome"]))
    print(i,flush=True)


def gallery():
    folder=OUT/"videos"; records=[read(folder/f"case_{c['case']}.json") for c in cases()]
    assert len(records)==24 and sum(not r["online"]["success"] for r in records)==6
    html=['<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>E186 paired pick-and-place replays</title>',
          '<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;background:#141c20;color:#eef5f3;font:16px/1.5 system-ui}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:1rem}figure{margin:0;padding-bottom:1rem}video{width:100%}a{color:#acd9ef}</style>',
          '<h1>When does switching rescue a placement?</h1><p>Each clip compares the same initial state under E120 (left) and a permanent switch to the analytical estimator (right). Time zero labels the first frame after the selected command, which spans 40 ms. Playback accelerates after two seconds. A finished branch holds its last frame.</p><a href="../report.md">Technical report</a>']
    for rescued,title in [(True,"Six rescued placements"),(False,"Eighteen placements lost by switching")]:
        html.append(f"<h2>{title}</h2><section>")
        for r in records:
            if r["online"]["success"]==rescued:continue
            i=r["case"]; assert digest(folder/r["file"])==r["sha256"]
            html.append(f'<figure id="case-{i}"><figcaption>Placement {i} · pre-close cube drift {r["online"]["peak_mm"]:.1f} → {r["switched"]["peak_mm"]:.1f} mm</figcaption><video controls preload="none" poster="case_{i}.jpg" src="{r["file"]}"></video></figure>')
        html.append("</section>")
    (folder/"index.html").write_text("\n".join(html)+"</html>",encoding="utf8")
    save(folder/"manifest.json",records)
    shutil.copy2(__file__,OUT/"source"/"candidate_action_videos.py")


if __name__=="__main__":
    if sys.argv[1]=="gallery":gallery()
    else:
        for case in cases()[int(sys.argv[1])::int(sys.argv[2])]:render(case)
