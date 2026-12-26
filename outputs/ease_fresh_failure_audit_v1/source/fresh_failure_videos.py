"""E214. Full paired outcome videos and a substep replay of the decisive retreat contact."""
from collections import defaultdict
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from .fresh_failure_compare import ROOT,read,save,track,audit
from .grasp_comparison_videos import gallery,render


def retreat(vid):
    tr=track("fresh","native",3)
    p,name=tr["p"],tr["name"]
    evidence=read(ROOT/"lifted_cube.json")["native"]["fresh"]
    first=evidence["first_bad"]["elapsed_ms"]//2
    actions=read(p/"actions"/(name+".json"))
    with np.load(p/"states"/(name+".npz")) as f:states=f["states"]
    m=mujoco.MjModel.from_xml_path(str(p/"states"/(name+".xml")))
    d,view=mujoco.MjData(m),mujoco.MjData(m)
    ids=[m.geom("gripper_left_pad").id,3,4]
    colors=m.geom_rgba[ids].copy()
    cam=mujoco.MjvCamera()
    cam.lookat[:]=[*tr["task"]["target"],.267]
    cam.distance,cam.azimuth,cam.elevation=.58,135,-18
    ren=mujoco.Renderer(m,height=320,width=640)
    release=tr["spans"]["release"]
    retreat=tr["spans"]["retreat"]
    frames=0
    try:
        with imageio.get_writer(vid,fps=24,codec="libx264",quality=7,macro_block_size=16) as out:
            for i in range(release[0]-1,retreat[5]+1):
                pre=states[i-1]
                mujoco.mj_resetData(m,d)
                d.qpos[:],d.qvel[:]=pre[:m.nq],pre[m.nq:]
                mujoco.mj_forward(m,d)
                d.ctrl[:6]=np.asarray(actions[i]["q_before"])+actions[i]["executed_command"]
                d.ctrl[6:]=tr["ctl"][i]["aperture"]
                stride=2 if i in range(retreat[0],retreat[3]+1) or i in release[:3] else 20
                for j in range(20):
                    mujoco.mj_step(m,d)
                    tick=i*20+j+1
                    bad=tr["bad"][tick-1]
                    if (j+1)%stride and tick!=first:continue
                    view.qpos[:],view.qvel[:]=d.qpos,d.qvel
                    mujoco.mj_forward(m,view)
                    m.geom_rgba[ids]=colors
                    if bad:m.geom_rgba[ids]=[.98,.20,.08,1.]
                    ren.update_scene(view,cam)
                    im=np.full((416,640,3),(22,32,39),np.uint8)
                    im[42:362]=ren.render()
                    ph=tr["ctl"][i]["phase"]
                    phase_ms=2*(tick-20*tr["spans"][ph][0])
                    def text(s,y,color=(230,237,236)):
                        cv2.putText(im,s,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
                    text(f"Fresh placement 3   /   Native E120   /   {ph} +{phase_ms} ms",27)
                    gap=1000*np.linalg.norm(view.xpos[m.body("object").id,:2]-tr["task"]["target"])
                    text(f"Cube XY error {gap:.2f} mm   |   tolerance 25 mm",382)
                    if bad:msg="Forbidden contact: left pad and arm link(s)"
                    elif tick>=first:msg="Cube released on target; earlier collision retained by scorer"
                    elif tr["table"][tick-1]:msg="Cube in contact with table"
                    elif tr["mask"][tick-1]:msg="Finger contact with cube"
                    else:msg="Cube moving after release"
                    text(msg,405,(250,169,125) if bad else (213,222,221))
                    repeat=36 if tick==first else 1
                    for _ in range(repeat):out.append_data(im)
                    frames+=repeat
                np.testing.assert_allclose(d.qpos,states[i,:m.nq],atol=1e-8,rtol=0)
                np.testing.assert_allclose(d.qvel,states[i,m.nq:],atol=1e-7,rtol=0)
    finally:
        ren.close()
    with imageio.get_reader(vid) as f:
        assert f.count_frames()==frames and f.get_data(frames-1).shape==(416,640,3)
    return dict(file=vid.name,frames=frames,sha256=audit.base.digest(vid),caption="Placement 3 · On-target release and forbidden retreat contact")


def main():
    vids=ROOT/"videos"
    vids.mkdir(exist_ok=True)
    groups=defaultdict(list)
    for r in read(ROOT/"comparisons.json"):
        c=r["control"]
        groups[r["case"],r["branch"],c["case"],c["branch"]].append(r)
    clips=[retreat(vids/"case03_retreat.mp4")]
    lookup=[]
    for (i,m,n,cm),records in groups.items():
        f=track("fresh",m,i)
        c=track("old",cm,n)
        r=records[0];e=r["event"];pad=r["first_pad_difference"]
        markers=[]
        if e:
            k=e["phase_command"]-1
            if e["alignment"]=="phase endpoints":k=max(len(t["spans"][e["phase"]]) for t in (f,c))-1
            markers.append((e["phase"],k,"motion: "+"/".join(e["signals"])))
        if pad:markers.append((pad["phase"],pad["command"]-1,"first pad-contact difference"))
        if i==3:markers.append(("retreat",1,"forbidden contact after release"))
        specs=[(f"Fresh {i} / {m}",f["p"],f["name"]),(f"Placed control {n} / {cm}",c["p"],c["name"])]
        title=f"E214  /  Fresh {i:02d} and successful placement {n:02d}"
        file=f"fresh_{i:02d}_{m}_control_{n:02d}_{cm}.mp4"
        clip=render(vids/file,title,specs,markers,True)
        modes=", ".join(v["mode"] for v in records)
        clips.append(dict(clip,caption=f"Fresh {i} vs successful E212 {n} · {modes}"))
        lookup.extend(dict(case=i,mode=v["mode"],file=file) for v in records)
    save(vids/"by_case.json",lookup)
    gallery(vids,"E214 · Fresh failures beside successful same-arm grasps","The first video shows the lifted cube's release and retreat in detail. Each full comparison aligns phases and holds the shorter endpoint. Markers align the first sustained motion difference or the command containing the first pad difference. Colors in the detail replay highlight the recorded forbidden contact.",clips)


if __name__=="__main__":
    main()
