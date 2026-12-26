"""Paired executed-state video of a useful and a costly library rejection."""
import copy

import cv2
import mujoco
import numpy as np

from . import commissioning_axis_shift as study
from . import commissioning_frontier as front
from . import commissioning_noise as noise


def run():
    folder=study.ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cases=front.read(study.ROOT/"pairs.json")
    def choose():
        for c in cases:
            pair=front.read(study.ROOT/"pairs"/f"body_{c['id']:02d}.json")
            for rep in range(2):
                o,s=pair["original"][rep],pair["shift"][rep]
                if (o["abstained"] and s["abstained"] and o["mm"]["ridge"]>o["mm"]["prototype"]
                    and s["mm"]["ridge"]<s["mm"]["prototype"]):
                    return c,rep,pair
        raise ValueError("No paired example with both outcomes")
    case,rep,pair=choose()
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    front.AXES.update(front.read(study.ROOT/"axes.json"))
    bank=noise.library()
    tracks=[]
    for layout in ("original","shift"):
        arm=copy.deepcopy(case["arm"])
        if layout=="shift":arm["family"]="shift_"+case["family"]
        env=front.PickPlace(front.Arm(**arm),[.35,0.],[.35,.06])
        home=np.array(case["home"])
        q,p,z,states=noise.eight(env,home,case["seed"],rep)
        fit=np.einsum("ti,pij->ptj",q-q.mean(axis=0),bank)
        obs=p+.0005*z
        residual=fit-(obs-obs.mean(axis=0))
        mismatch=np.min(np.sum(residual**2,axis=(1,2)))/.0005**2
        np.testing.assert_allclose(mismatch,pair[layout][rep]["mismatch"])
        x,y,_=noise.queries(env,home,case["seed"])
        methods=noise.methods(q,obs,bank,[])
        rules=front.read(noise.ROOT/"lock.json")["rules"]
        for display,method in (("ridge","position/zero"),("prototype","position/prototype")):
            error=1000*np.sqrt(np.mean(np.sum((x@methods[rules[method]]-y)**2,axis=1)))
            np.testing.assert_allclose(error,pair[layout][rep]["mm"][display])
        camera=mujoco.MjvCamera()
        camera.lookat[:]=.5*(p[0]+np.array([0.,0.,.24]))
        camera.azimuth,camera.elevation,camera.distance=132,-17,max(.90,np.linalg.norm(p[0])*1.7)
        tracks.append((env,mujoco.Renderer(env.model,height=240,width=416),camera,p,states))
    path=folder/"matched_layouts.webm"
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),12,(864,448))
    assert writer.isOpened()
    frames=0
    try:
        for i in range(9):
            im=np.full((448,864,3),(29,23,18),np.uint8)
            def text(msg,x,y,scale=.54):
                cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(226,234,237),1,cv2.LINE_AA)
            text(f"Same arm parameters, different third joint  /  pair {case['id']}",14,26,.7)
            for j,layout in enumerate(("original","shift")):
                env,renderer,camera,xyz,states=tracks[j]
                env.data.qpos[:]=states[i]
                mujoco.mj_forward(env.model,env.data)
                np.testing.assert_allclose(env.data.site_xpos[env.site],xyz[i],atol=1e-10,rtol=0)
                renderer.update_scene(env.data,camera)
                left=10+j*430
                text(["Original joint axes","Altered third joint axis"][j],left,60,.63)
                im[75:315,left:left+416]=renderer.render()[:,:,::-1]
                r=pair[layout][rep]
                if i<8:
                    text(f"Calibration command {i} / 8",left,352)
                    text("Identical target sequence and sensor noise",left,383,.46)
                else:
                    text("Prototype rejected",left,346,.62)
                    text(f"Keep prototype: {r['mm']['prototype']:.2f} mm error",left,375)
                    text(f"Use fallback:     {r['mm']['ridge']:.2f} mm error",left,401)
            text("Prediction error is RMS over 24 query motions at home. Executed calibration shown in slow motion.",12,435,.45)
            for _ in range(48 if i==8 else 6):
                writer.write(im)
                frames+=1
    finally:
        writer.release()
        for t in tracks:t[1].close()
    reader=cv2.VideoCapture(str(path))
    n=0
    while True:
        ok,im=reader.read()
        if not ok:break
        assert im.shape==(448,864,3)
        n+=1
    reader.release()
    assert frames==n
    front.save(folder/"manifest.json",dict(videos=[dict(file=path.name,pair=case["id"],rep=rep,frames=n,
        sha256=front.digest(path),selection="first pair and repeat where rejection costs on the familiar layout and helps on the shifted layout")]))
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Matched joint-axis replays</title><main style="max-width:900px;margin:48px auto;font:18px system-ui"><h1>When to reuse another arm’s motion model</h1><video controls style="width:100%" src="matched_layouts.webm"></video><p>The first matched pair in which the fixed rule rejected the prototype in both layouts, improving prediction on one and worsening it on the other. The same eight command targets and noise draws were used for both.</p></main>',encoding="utf8")


if __name__=="__main__":
    run()
