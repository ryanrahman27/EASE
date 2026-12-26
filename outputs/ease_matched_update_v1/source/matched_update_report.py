"""Write the E228 technical report from complete paired and audited results."""
import platform
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import matched_update as study

ROOT = study.ROOT


def interval(effect):
    lo,hi = effect["ci95"]
    return f"{effect['mean']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def figure(result):
    canvas = Image.new("RGB",(1000,580),"white")
    draw = ImageDraw.Draw(canvas)
    def font(n,bold=False):
        for f in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
            try: return ImageFont.truetype(f,n)
            except OSError: pass
        return ImageFont.load_default()
    ink, green = "#223A4B", "#087D78"
    draw.text((34,20),"How much more did updating help E120?",font=font(34,True),fill=ink)
    draw.text((34,82),"Change in pass rate from updating E120, minus the change from updating ridge",font=font(21),fill=ink)
    items=[("All six joints",result["primary"])]+[(f"Joint {j}",result["by_joint"][str(j)]) for j in study.SITES]
    effects=[s["contrasts_pp"]["interaction"] for _,s in items]
    bound=max(10,int(study.np.ceil(max(abs(x) for e in effects for x in e["ci95"])/10))*10)
    def x(value):
        return 520+value*310/bound
    for tick in (-bound,-bound/2,0,bound/2,bound):
        draw.line((x(tick),130,x(tick),464),fill=ink if tick==0 else "#DDE5E9")
        draw.text((x(tick),472),f"{tick:g}",fill=ink,font=font(17),anchor="mt")
    for i,((name,_),e) in enumerate(zip(items,effects)):
        y=148+47*i
        draw.text((34,y),name,font=font(22,i==0),fill=ink,anchor="lm")
        a,b=map(x,e["ci95"])
        draw.line((a,y,b,y),fill=ink,width=3)
        for v in (a,b): draw.line((v,y-5,v,y+5),fill=ink,width=2)
        v=x(e["mean"])
        draw.ellipse((v-6,y-6,v+6,y+6),fill=green)
        draw.text((890,y),f"{e['mean']:+.1f}",anchor="lm",fill=ink,font=font(20))
    draw.text((34,532),"Percentage points. Paired 95% intervals resample the 20 arm families.",font=font(20),fill=ink)
    canvas.save(ROOT/"update_effect.png")


def main():
    s=study.read(ROOT/"results.json")
    c=s["primary"]
    clips=study.read(ROOT/"videos/manifest.json")
    audits=study.read(ROOT/"handoff_audit.json")
    for clip in clips:
        assert study.digest(ROOT/"videos"/clip["file"])==clip["sha256"]
    a=c["contrasts_pp"]
    decision=("supported a larger average update benefit for E120" if a["interaction"]["ci95"][0]>0 else
              "favored ridge" if a["interaction"]["ci95"][1]<0 else "left the difference in update benefit unresolved")
    figure(s)
    labels=["E120, updates on","E120, map fixed","Ridge, updates on","Ridge, map fixed"]
    lines=["# E228 · Online adaptation from an identical handoff","",
        f"The prespecified comparison {decision}. E120's change in pass rate when enabling updates was {interval(a['E120_update'])} percentage points, versus {interval(a['ridge_update'])} for ridge. The difference between those two changes was **{interval(a['interaction'])} percentage points**. Brackets give paired 95% family-bootstrap intervals.","",
        "## Matched experiment","",
        "We sampled 20 previously unused joint-axis layouts beginning with Z and X from the E227 exclusion registry's remaining pool. Each contributed two new simulated six-joint bodies and two poses per body. Each of the 80 arm–pose cases experienced a separate +60° change at each joint, yielding 480 paired trials per condition. Each case also had four unchanged continuations. All families and all trials entered the analysis.","",
        f"Eight calibration commands produced a mean of {s['mean_calibration_travel_mm']:.2f} mm of tool travel (range {min(x['travel_mm'] for x in audits):.2f}–{max(x['travel_mm'] for x in audits):.2f} mm). The four conditions shared this exact path. An independent replay measured its 160 physics substeps. A reference servo with simulator access to the exact Jacobian drove the common 60-command prefix. Both estimators saw only joint positions and noisy measured tool positions for motion estimation. At handoff, all branches restored the same integration state and used the same preceding measurements. The hinge tilt preserved all link poses. First commands matched across live/fixed and changed/unchanged branches within each estimator.","",
        "All four conditions received current tool feedback, the same moving Cartesian target and identical sensor-noise draws. In the fixed condition only the map from joint motion to tool motion was held at its pre-change value. The live condition continued its usual online update. Model weights, ridge settings and the subsequent tracking servo came from E227. Arm contacts were disabled during this free-space simulation.","",
        "A pass required every five-command rolling tool-to-target RMS error for the next 2.4 s to stay within 3 mm above the same estimator and update mode’s unchanged trajectory. The first window includes four prefix samples. Each complete family, including its paired sites, bodies and poses, was the resampling unit in 20,000 bootstrap draws. The pooled difference of update benefits was the single primary endpoint.","",
        "## Tracking outcomes","","| Condition | In band | Pass rate | Changed mean RMSE | Unchanged mean RMSE |","|---|---:|---:|---:|---:|"]
    for i,label in enumerate(labels):
        lines.append(f"| {label} | {c['passes'][i]}/480 | {100*c['passes'][i]/480:.1f}% | {c['post_rmse_mm'][i]:.2f} mm | {c['unchanged_rmse_mm'][i]:.2f} mm |")
    lines.extend(["",f"The live versus live pass-rate difference was {interval(a['live_advantage'])} points. With both maps held fixed the difference was {interval(a['fixed_advantage'])} points.",""])
    for m,counts in c["changed_outcomes"].items():
        lines.extend([f"Updating {m} converted {counts['gained']} failures into passes and {counts['lost']} passes into failures relative to holding its pre-change map.",""])
    lines.extend(["## Results by changed joint","","| Joint | E120 live / fixed passes | Ridge live / fixed passes | E120 update gain (pp) | Ridge update gain (pp) | Difference of gains (pp), 95% interval |","|---|---:|---:|---:|---:|---:|"])
    for j,b in s["by_joint"].items():
        p=b["passes"]
        d=b["contrasts_pp"]
        lines.append(f"| {j} | {p[0]} / {p[1]} | {p[2]} / {p[3]} | {d['E120_update']['mean']:+.1f} | {d['ridge_update']['mean']:+.1f} | {interval(d['interaction'])} |")
    lines.extend(["","Each joint contributed 80 cases. Site intervals are descriptive and unadjusted.","",
        "![Paired difference in the benefit of updating by joint](update_effect.png)","",
        "## Sensitivity and scope","",
        f"With one shared reference curve per case (mean unchanged rolling error over all four conditions), the respective pass counts were {', '.join(map(str,c['shared_reference_counts']))} in table order. The difference of gains was {interval(c['shared_reference_pp']['interaction'])} points. For absolute post-change tracking RMSE, the live-minus-fixed difference for E120 minus the same difference for ridge was {interval(c['absolute_rmse_contrasts_mm']['interaction'])} mm. Lower RMSE favors the method.","",
        "Using the same reference curve for all four conditions reduced the estimated interaction, and its interval included zero. Fixed ridge had higher unchanged error, which makes its own unchanged band more forgiving. Updating ridge also reduced absolute RMSE more in this cohort, starting from a larger fixed-map error. Live E120 still had the lowest average absolute error. The differential update benefit is specific to the prespecified relative disruption endpoint.","",
        "This experiment identifies the effect of refreshing each implemented estimator after a common handoff in simulated free-space tracking. The two methods follow their own trajectories after handoff. The common prefix uses privileged control. Generalization to autonomous approach trajectories, contact tasks and physical arms requires separate evidence.","",
        f"All {len(clips)} four-way videos replay executed joint positions. Tool positions were checked against the stored trajectories at every frame and all encoded frames were decoded. [Video gallery](videos/index.html) · [Per-case outcomes and traces](per_episode.json) · [Aggregate and family results](results.json) · [Handoff audit](handoff_audit.json) · [Locked protocol](protocol.json) · [Reproduction](reproduction.md)"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    source=ROOT/"source"
    source.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob("matched_update*.py"):
        shutil.copy2(p,source/p.name)
    study.save(ROOT/"runtime.json",dict(platform=platform.platform(),python=platform.python_version(),
        numpy=study.np.__version__,torch=study.torch.__version__,mujoco=study.mujoco.__version__))


if __name__=="__main__":
    main()
