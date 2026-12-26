"""Render placement 7's calibration from the executed E217 commands."""
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from . import contact_phase_guards as study


def render_calibration(vid):
    path=vid/"release_fresh_07_calibration.mp4"
    p=study.folder("release","fresh",7)
    stem=study.e216.audit.rule.prev.stem(7)
    trial=study.read(p/"trials"/(stem+".json"))
    task=study.read(study.e216.audit.FRESH/"fresh_cases.json")[7]
    m=mujoco.MjModel.from_xml_path(str(p/"states"/(stem+".xml")))
    d=mujoco.MjData(m)
    mujoco.mj_resetData(m,d)
    d.qpos[:6]=task["home"]
    d.ctrl[:6]=task["home"]
    mujoco.mj_forward(m,d)
    arm=[m.body(f"link{i}").geomadr[0] for i in (1,2)]
    table=m.geom("table").id
    colors=m.geom_rgba[arm].copy()
    cam=mujoco.MjvCamera()
    cam.lookat[:]=np.mean(d.geom_xpos[arm],axis=0)
    cam.azimuth,cam.elevation,cam.distance=130,-15,.67
    ren=mujoco.Renderer(m,width=640,height=320)
    frames=0
    try:
        with imageio.get_writer(path,fps=20,codec="libx264",quality=7,macro_block_size=16) as out:
            for step,rec in enumerate(trial["calibration"],1):
                d.ctrl[:6]=d.qpos[:6]+rec["command"]
                observed=set()
                touched=set()
                for j in range(20):
                    mujoco.mj_step(m,d)
                    for c in d.contact[:d.ncon]:
                        pair={int(c.geom1),int(c.geom2)}
                        if table in pair: touched.update(pair.intersection(arm))
                    if (j+1)%5: continue
                    observed.update(touched)
                    m.geom_rgba[arm]=colors
                    for link in touched: m.geom_rgba[link]=[1.,.16,.06,1.]
                    ren.update_scene(d,cam)
                    im=np.full((400,640,3),(22,31,38),np.uint8)
                    im[40:360]=ren.render()
                    cv2.putText(im,f"E217   /   Placement 7 calibration   /   Command {step:02d} of 32",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,237,236),1,cv2.LINE_AA)
                    msg="Table contact on "+", ".join(m.body(int(m.geom_bodyid[x])).name for x in sorted(touched)) if touched else "No arm/table contact in this interval"
                    cv2.putText(im,msg,(12,385),cv2.FONT_HERSHEY_SIMPLEX,.58,(245,185,140) if touched else (208,222,225),1,cv2.LINE_AA)
                    out.append_data(im);frames+=1
                    touched.clear()
                mujoco.mj_forward(m,d)
                np.testing.assert_allclose(d.site("grasp_center").xpos,rec["position"],atol=1e-9,rtol=0)
                assert observed=={int(k) for pair in rec["bad"] for k in pair if k!="table"}
    finally:
        ren.close()
    with imageio.get_reader(path) as f:
        assert f.count_frames()==frames and f.get_data(frames-1).shape==(400,640,3)
    return dict(file=path.name,frames=frames,sha256=study.e216.audit.base.digest(path),
                caption="Fresh 7 · Calibration commands 14–17 · Arm links contact the table before approach")
