"""Three-way, clock-aligned videos for the E194 timing comparison."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
from concurrent.futures import ProcessPoolExecutor
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .delayed_grasp_analysis import ROOT,ARCHIVES,branch,read,save
from .candidate_action_audit import digest


def render(row):
    cohort,i=row["cohort"],row["case"]
    d=ROOT/"videos";name=f"{cohort}_{i}";file=d/f"{name}.mp4"
    paths=[(ARCHIVES[cohort]/"online",f"{i}_e120_ensemble_frozen_bias")]
    paths.extend((branch(cohort,i,j),f"{i}_after_{j}_frozen_bias") for j in (3,6))
    tracks=[]
    for (folder,stem),key in zip(paths,("baseline","a3","a6")):
        t=read(folder/"trials"/f"{stem}.json")
        m=mujoco.MjModel.from_xml_path(str(folder/"states"/f"{stem}.xml"));data=mujoco.MjData(m)
        ren=mujoco.Renderer(m,height=272,width=352);cam=mujoco.MjvCamera()
        cam.lookat[:]=[*t["trace"][0]["object"][:2],.28];cam.distance=.88;cam.azimuth=128;cam.elevation=-26
        with np.load(folder/"states"/f"{stem}.npz") as pack:states=pack["states"]
        assert len(states)==len(t["trace"]) and all(t[k]==row[key][k] for k in ("success","lifted","grasped"))
        tracks.append((t,m,data,ren,cam,states,m.body("object").id,m.site("grasp_center").id))
    k3,k6=row["k3"],row["k6"]
    for j,k in [(1,k3),(2,k6)]:np.testing.assert_array_equal(tracks[0][5][:k],tracks[j][5][:k])
    end=max(len(t[5]) for t in tracks)-1;cut=min(k6+50,end)
    idxs=sorted({*range(max(0,k3-7),min(end,k6+10),1),*range(k6+10,cut,2),*range(cut,end,7),k3,k6,end})
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    frames=0
    with imageio.get_writer(file,fps=15,codec="libx264",quality=7,macro_block_size=16) as writer:
        for idx in idxs:
            im=Image.new("RGB",(1056,368),"#142127");draw=ImageDraw.Draw(im)
            draw.text((12,6),f"{cohort} placement {i}   |   {row['tags'][0]}   |   {(idx-k3+1)*40:+d} ms from early decision",font=font,fill="white")
            for j,(t,m,data,ren,cam,states,obj,site) in enumerate(tracks):
                h=min(idx,len(states)-1);sample=t["trace"][h];x=j*352
                data.qpos[:]=states[h,:m.nq];data.qvel[:]=states[h,m.nq:];mujoco.mj_forward(m,data)
                np.testing.assert_allclose(data.xpos[obj],sample["object"],rtol=0,atol=1e-12)
                np.testing.assert_allclose(data.site_xpos[site],sample["position"],rtol=0,atol=1e-12)
                ren.update_scene(data,cam);im.paste(Image.fromarray(ren.render()),(x,54))
                draw.text((x+10,32),("E120 throughout","Switch after 3 commands","Switch after 6 commands")[j],font=font,fill="#abded5")
                phase=sample["phase"] if h<len(states)-1 else ("Placed" if t["success"] else "Task failed")
                control="analytical" if (j==1 and idx>=k3) or (j==2 and idx>=k6) else "E120"
                draw.text((x+10,336),f"{phase}   |   {control}",font=font,fill="white")
            if idx==k3:im.save(d/f"{name}.jpg",quality=88)
            writer.append_data(np.asarray(im));frames+=1
        for _ in range(12):writer.append_data(np.asarray(im));frames+=1
    for track in tracks:track[3].close()
    rdr=imageio.get_reader(file)
    try:assert rdr.count_frames()==frames
    finally:rdr.close()
    item=row|dict(file=file.name,sha256=digest(file),frames=frames,prefix_verified=[k3,k6],displayed_states_verified=True)
    save(d/f"{name}.json",item)
    return item


def main():
    clips=read(ROOT/"video_selection.json");d=ROOT/"videos"
    with ProcessPoolExecutor(max_workers=3) as pool:items=list(pool.map(render,clips))
    html=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Descent timing and grasp recovery</title><style>body{background:#142127;color:#f1f4f3;font:16px/1.5 system-ui;max-width:1040px;margin:2em auto;padding:0 1em}video{width:100%}figure{margin:1.5em 0}a{color:#a1ddcc}</style><h1>Does waiting preserve the grasp?</h1><p>Each clip shows the same fitting placement under three frozen continuations. The middle arm switches 120 ms before the right arm. Example labels use the primary gripper-only warning threshold. Playback slows around the decisions and accelerates in later task phases.</p><a href="../report.md">Technical report</a>']
    for item in items:
        outcomes=["placed" if item[k]["success"] else ("lifted, task failed" if item[k]["lifted"] else "no lift") for k in ("baseline","a3","a6")]
        html.append(f'<figure><figcaption><b>{item["cohort"]} placement {item["case"]} · {", ".join(item["tags"])}</b><br>E120 {outcomes[0]} · switch at three {outcomes[1]} · switch at six {outcomes[2]}</figcaption><video preload="none" controls poster="{item["file"][:-4]}.jpg" src="{item["file"]}"></video></figure>')
    assert {v[k]["success"] for v in items for k in ("baseline","a3","a6")}=={True,False}
    (d/"index.html").write_text("\n".join(html)+"</html>",encoding="utf8");save(d/"manifest.json",items)


if __name__=="__main__":main()
