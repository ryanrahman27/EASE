"""Archive E230 inputs and draw the prespecified comparison."""
from pathlib import Path
import platform
import shutil

from PIL import Image, ImageDraw, ImageFont
import cv2

from . import known_arm_tracking as study

ROOT = study.ROOT


def figure(results):
    img = Image.new("RGB",(1240,640),"white")
    draw = ImageDraw.Draw(img)
    ink,teal,rust,grid = "#193447","#007E79","#A35025","#DBE4E8"
    def label(x,y,value,size=20,color=ink,bold=False,anchor="lm"):
        for font in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
            try:
                face = ImageFont.truetype(font,size)
                break
            except OSError:
                face = ImageFont.load_default()
        draw.text((x,y),value,font=face,fill=color,anchor=anchor)
    label(36,43,"Tracking after a +60° joint-axis change",34,bold=True)
    label(37,94,"Four simulated arm designs, 16 poses each. Each arm contributes equally to the mean.",22)
    label(208,157,"Absolute tracking RMSE (mm)",22,bold=True)
    label(742,157,"Error reduction with ridge (mm)",22,bold=True)
    def left(v):
        return 210+v*24
    def right(v):
        return 834+v*65
    for value in (0,4,8,12,16):
        x = left(value)
        draw.line((x,195,x,492),fill=grid)
        label(x,507,str(value),17,anchor="mt")
    for value in range(-1,6):
        x = right(value)
        draw.line((x,195,x,492),fill=ink if value==0 else grid)
        label(x,507,str(value),17,anchor="mt")
    for i,(name,r) in enumerate([("Mean",results["overall"]),*results["arms"].items()]):
        y = 221+61*i
        label(36,y,"Kinova Gen3" if name=="Kinova" else name,22,bold=i==0)
        for j,(v,color) in enumerate(zip(r["mean_mm"],(teal,rust))):
            yy = y-11+22*j
            draw.rectangle((left(0),yy-6,left(v),yy+6),fill=color)
            label(left(v)+8,yy,f"{v:.2f}",17,color,True)
        lo,hi = r["paired_mm"]["ci95"]
        a,b = right(-hi),right(-lo)
        draw.line((a,y,b,y),fill=ink,width=3)
        for x in (a,b):
            draw.line((x,y-6,x,y+6),fill=ink,width=2)
        x = right(-r["paired_mm"]["mean"])
        draw.ellipse((x-6,y-6,x+6,y+6),fill=rust)
    label(36,566,"E120",20,teal,True)
    label(123,566,"Tuned ridge",20,rust,True)
    label(310,566,"Lower error is better. Positive differences favor ridge.",20)
    label(36,605,"Paired 95% intervals resample poses within each arm. Each pose includes every joint change.",18)
    img.save(ROOT/"by_arm.png")


def main():
    result = study.read(ROOT/"results.json")
    figure(result)
    rows = study.read(ROOT/"per_episode.json")
    clips = study.read(ROOT/"videos/manifest.json")
    assert len(rows)==432
    for name in study.ARMS:
        observed = {tuple(r["conditions"][method]["passed"] for method in study.METHODS)
                    for r in rows if r["arm"]==name}
        saved = [tuple(v["passes"]) for v in clips if v["arm"]==name]
        assert set(saved)==observed and len(saved)==len(observed)
    for v in clips:
        assert study.digest(ROOT/"videos"/v["file"])==v["sha256"]
    checks = study.read(ROOT/"recompiled_checks.json")
    assert len(checks)==54 and max(v["matched_weight_difference_mm"] for v in checks)<1e-6
    source = ROOT/"source"
    source.mkdir(exist_ok=True)
    for module in Path(__file__).parent.glob("known_arm_tracking*.py"):
        shutil.copy2(module,source/module.name)
    study.save(ROOT/"runtime.json",dict(platform=platform.platform(),python=platform.python_version(),
        mujoco=study.mujoco.__version__,torch=study.torch.__version__,numpy=study.np.__version__,
        opencv=cv2.__version__,max_video_replay_error_m=max(v["max_replay_error_m"] for v in clips)))
    print(len(clips),"verified videos. Largest replay deviation in metres",max(v["max_replay_error_m"] for v in clips))


if __name__=="__main__":
    main()
