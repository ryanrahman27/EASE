"""Render synchronized measured trajectories from archived pick-and-place traces."""
import hashlib

import cv2
import imageio.v2 as imageio
import numpy as np

from three_way_switch import ACTIONS, read


def render(row, tag, source, folder, *, archive, late_archive, cohort):
    case=row["case"]
    tracks=[]
    for step, key in zip((0,3,6), ACTIONS):
        base=(late_archive if step==6 and late_archive else archive)
        base=base/f"case_{case}/after_{step}" if step else base/"online"
        stem=f"{case}_after_{step}_frozen_bias" if step else f"{case}_e120_ensemble_frozen_bias"
        trial=read(base/"trials"/(stem+".json"))
        assert trial["success"]==row[key] and trial["body"]==row["arm"] and trial["case"]==case
        tracks.append(trial["trace"])
    for j,k in ((1,source["k3"]),(2,source["k6"])):
        assert tracks[0][:k]==tracks[j][:k]
    target=read(archive/"cases.json")[case]["target"]
    xyz=[np.array([[p["position"],p["object"]] for p in track]) for track in tracks]
    points=np.concatenate([a.reshape(-1,3) for a in xyz]+[np.array([[*target,xyz[0][0,1,2]]])])
    center=(points.min(axis=0)+points.max(axis=0))/2
    span=max(np.ptp(points,axis=0).max()*1.10,.16)
    end=max(map(len,tracks))-1
    steps=sorted({*range(0,end,6),source["k3"],source["k6"],end})
    file=folder/f"{cohort}_{case}.mp4"
    def label(im,s,x,y,size=.49,color=(226,230,233)):
        cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    colors=((95,205,241),(255,169,83))
    with imageio.get_writer(file,fps=15,codec="libx264",quality=7,macro_block_size=16) as writer:
        for i in steps:
            im=np.full((560,960,3),(21,28,35),np.uint8)
            label(im,f"{cohort}  /  arm {row['arm']}  /  placement {case}  /  {tag}",15,25,.56)
            label(im,"Measured tool path",15,51,color=colors[0])
            label(im,"Measured cube path",195,51,color=colors[1])
            label(im,"+  placement target (top view)",394,51)
            label(im,f"t = {i*.04:.2f} s",819,51)
            for j,key in enumerate(ACTIONS):
                left=j*320
                h=min(i,len(tracks[j])-1)
                trace=tracks[j][h]
                title=("Keep E120","Switch at 3","Switch at 6")[j]
                label(im,title+("  [selected]" if row["choice"]==key else ""),left+12,82,.55)
                for axis,y0,labeltext in ((1,187,"Top   X/Y"),(2,403,"Side   X/Z")):
                    def project(coords):
                        v=(coords[..., [0,axis]]-center[[0,axis]])*np.array([184,-184])/span
                        return np.rint(v+[left+160,y0]).astype(np.int32)
                    cv2.rectangle(im,(left+9,y0-94),(left+310,y0+94),(49,58,66),1)
                    label(im,labeltext,left+14,y0-72,.42)
                    for idx,color in enumerate(colors):
                        path=project(xyz[j][:h+1,idx,:])
                        cv2.polylines(im,[path],False,color,1,cv2.LINE_AA)
                        cv2.circle(im,tuple(path[-1]),5,color,-1,cv2.LINE_AA)
                    if axis==1:
                        pos=tuple(project(np.array([*target,0.])))
                        cv2.drawMarker(im,pos,(202,219,180),cv2.MARKER_CROSS,12,1)
                status=trace["phase"] if h<len(tracks[j])-1 else ("Placed" if row[key] else "Task failed")
                label(im,status,left+12,531,.53)
            writer.append_data(im)
        for _ in range(12):
            writer.append_data(im)
    with imageio.get_reader(file) as reader:
        assert reader.count_frames()==len(steps)+12
        assert reader.get_data(0).shape==(560,960,3)
        reader.get_data(len(steps)+11)
    return dict(case=case,arm=row["arm"],file=file.name,description=tag,choice=row["choice"],
                success=row["chosen_success"],frames=len(steps)+12,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                prefix_verified=[source["k3"],source["k6"]],format="Recorded tool and cube trajectories, top and side projections")

