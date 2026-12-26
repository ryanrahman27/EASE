"""Generate the E229 report tables and figure from complete trajectory archives."""
from pathlib import Path
import platform
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import absolute_tracking as study
from . import absolute_tracking_factors as factors
from . import absolute_tracking_audit as audit

ROOT = study.ROOT
LABELS = ["Learned reference ensemble", "Selected incremental ridge", "Original position ridge", "Same-statistics ridge"]


def interval(x):
    lo,hi = x["ci95"]
    return f"{x['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def plot(summary, ablation):
    canvas = Image.new("RGB",(1240,690),"white")
    draw = ImageDraw.Draw(canvas)
    def font(size,bold=False):
        for name in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
            try:
                return ImageFont.truetype(name,size)
            except OSError:
                continue
        return ImageFont.load_default()
    ink,teal,amber,grid = "#172E41","#007B77","#A95323","#D9E2E7"
    def label(pos,s,size=19,color=ink,bold=False,anchor="lm"):
        draw.text(pos,s,font=font(size,bold),fill=color,anchor=anchor)
    label((40,52),"Tracking after a joint-axis change",36,bold=True)
    label((40,107),"Absolute 3D tracking RMSE over 2.4 seconds, averaged across 20 held-out arm families. Lower is better.",22)
    label((40,176),"Estimator comparison",24,bold=True)
    label((694,176),"Incremental ridge settings",24,bold=True)
    values = summary["pooled"]["means_mm"]
    right = ablation["means_mm"]
    limit = max(2,2*int(np.ceil(max(values+right)/2)))
    for x,w in [(310,272),(897,245)]:
        for k in range(5):
            pos = x+k*w/4
            draw.line((pos,213,pos,499),fill=grid)
            label((pos,518),f"{k*limit/4:g}",17,anchor="mt")
        label((x+w/2,566),"Mean error (mm)",17,anchor="mm")
    left_names = ["Learned ensemble","Selected ridge","Original ridge","Same-statistics ridge"]
    right_names = ["32 steps, 1e−6","12 steps, 1e−6","32 steps, 1e−4","12 steps, 1e−4"]
    for i in range(4):
        y = 246+71*i
        label((40,y),left_names[i],20,bold=i<2)
        label((694,y),right_names[i],20,bold=i==3)
        for x,w,v,color in [(310,272,values[i],[teal,amber,ink,ink][i]),(897,245,right[i],amber if i==3 else ink)]:
            end = x+v*w/limit
            draw.rectangle((x,y-12,end,y+12),fill=color)
            label((end+9,y),f"{v:.2f}",18,color,True)
    label((40,635),"The analytical baseline was selected on a separate development cohort. Each estimator drove its own approach.",20)
    canvas.save(ROOT/"absolute_tracking.png")


def main():
    audit.audit()
    audit.previous_results()
    factors.analyze()
    s = study.read(ROOT/"results.json")
    c = s["pooled"]
    methods = s["methods"]
    assert methods == ["E120","increment_12_0.0001",study.ORIGINAL,study.MATCHED]
    dev = study.read(ROOT/"selection.json")["scores"]
    supplement = study.read(ROOT/"factor_results.json")
    np.testing.assert_allclose(np.array(supplement["means_mm"])[[0,3]],np.array(c["means_mm"])[[3,1]])
    plot(s,supplement)
    primary = c["comparisons"][s["winner"]]
    ci = primary["absolute_mm"]["ci95"]
    decision = ("The learned ensemble had lower error." if ci[0]>0 else
                "The selected analytical fit had lower error." if ci[1]<0 else
                "The paired interval included zero, leaving the ordering unresolved.")
    lines = ["# E229 · Does the learned estimator improve absolute tracking accuracy?","",
        f"{decision} The E120 reference ensemble averaged **{c['means_mm'][0]:.2f} mm** and the selected analytical estimator **{c['means_mm'][1]:.2f} mm**. Analytical minus learned error was **{interval(primary['absolute_mm'])} mm**. The learned estimator had lower mean error in {primary['E120_family_wins']}/20 families. Its relative reduction was {primary['relative_reduction_percent']:+.1f}% against the selected comparator. The prespecified 10% point-estimate benchmark was {'met' if primary['relative_reduction_percent']>=10 else 'missed'}.","",
        "![Absolute error and analytical settings](absolute_tracking.png)","",
        "## Design","",
        f"The primary outcome was mean per-trajectory Euclidean position RMSE over the 60 commands after a disturbance. It uses actual tool and target positions, with no subtraction or pass threshold. We sampled 20 unused ZX-prefix six-axis layouts from the registry remaining after E228. Each contributed two fresh bodies and two starting poses. Each of those 80 cases experienced a separate +60° local-axis change at each of six joints. We retained all 480 paired trials. Each 95% interval resamples 20 entire families with replacement in 20,000 draws. Repeated poses and disturbances stay together.","",
        f"All methods received eight matching calibration commands averaging {s['travel_mm']:.2f} mm of travel integrated at 2 ms. Each estimator then drove its own 60-command approach. At the change, the simulator preserved all link poses. An unchanged continuation and six separate interventions shared each estimator’s saved state. The common target followed a repeated loop generated using the original arm. Methods received the current target and noisy tool measurements with 0.5 mm per-coordinate standard deviation. No change cue was given. Gravity compensation was enabled and arm contacts were disabled.","",
        "E120 here denotes the three frozen reference networks used in E224–E228. They predict the translation map from discounted joint and tool displacement statistics. The separate manipulation correction and grasp controller are outside this test. All conditions used the same damped least-squares servo. The simulator Jacobian was recorded only for diagnostics during tracking.","",
        "## Baseline selection","",
        f"Before confirmation we compared 16 analytical settings on the first body and first pose of each of E228’s 20 families, across all six sites. We crossed centered positions versus discounted increments, 12 versus 32 transitions and penalties from 10⁻⁶ through 10⁻³. The lowest development RMSE was {dev[s['winner']]:.2f} mm for the 12-transition incremental fit with penalty 10⁻⁴. Original position ridge scored {dev[study.ORIGINAL]:.2f} mm. Selection used no confirmation outcomes. The original fit shrinks toward its eight-command map. The incremental fits shrink toward zero, discount by 0.98 and retain calibration transitions until displaced. Same-statistics ridge solves the normal equations with E120’s 32-transition history and 10⁻⁶ regularization.","",
        "## Confirmation","","| Method | Changed RMSE (mm) | Unchanged RMSE (mm) | Relative band passes | Error minus E120 (mm), 95% interval |","|---|---:|---:|---:|---:|"]
    for i,m in enumerate(methods):
        contrast = interval(c["comparisons"][m]["absolute_mm"]) if i else "—"
        lines.append(f"| {LABELS[i]} | {c['means_mm'][i]:.2f} | {c['unchanged_mm'][i]:.2f} | {c['pass_counts'][i]}/480 | {contrast} |")
    lines.extend(["",f"Only the selected fit versus learned ensemble comparison was primary. After subtracting each controller’s unchanged RMSE, the selected fit’s increase minus E120’s increase was {interval(primary['penalty_difference_mm'])} mm. For the secondary band metric, a pass required every five-command rolling RMS error to remain within 3 mm above that controller's unchanged curve.","",
        "| Changed joint | Learned RMSE (mm) | Selected fit RMSE (mm) | Fit minus learned (mm), descriptive 95% interval |","|---|---:|---:|---:|"])
    for j,data in s["by_joint"].items():
        lines.append(f"| {j} | {data['means_mm'][0]:.2f} | {data['means_mm'][1]:.2f} | {interval(data['comparisons'][s['winner']]['absolute_mm'])} |")
    lines.extend(["","## Secondary analysis of the analytical estimator","",
        "Two additional settings crossed the window length and regularization in the two incremental controls. Their protocol was recorded after the development sweep, while the confirmation rollouts were underway. All target, calibration and noise arrays matched the primary archives.","",
        "| Change | RMSE reduction (mm), descriptive 95% interval |","|---|---:|"])
    for key,name in zip(("shorten_weak","shorten_strong","regularize_long","regularize_short"),
                        ("32 to 12 transitions at 10⁻⁶","32 to 12 transitions at 10⁻⁴","10⁻⁶ to 10⁻⁴ at 32 transitions","10⁻⁶ to 10⁻⁴ at 12 transitions")):
        lines.append(f"| {name} | {interval(supplement['reduction_mm'][key])} |")
    cells = np.array([r["rmse_mm"] for r in supplement["rows"]]).reshape(20,24,4)
    interaction = cells.mean(axis=1)@np.array([-1,1,1,-1])
    draws = np.random.default_rng(229).integers(20,size=(20000,20))
    extra = dict(mean=interaction.mean(),ci95=np.percentile(interaction[draws].mean(axis=1),[2.5,97.5]))
    prefixes = []
    for path in sorted((ROOT/"trials").glob("*.npz")):
        with np.load(path) as p:
            prefixes.append([1000*np.sqrt(np.mean(np.sum((p[m+"_pre_xyz"]-p["target"])**2,axis=1))) for m in methods])
    pre = np.mean(prefixes,axis=0)
    lines.extend(["",f"The estimated benefit of shortening history increased by {interval(extra)} mm when regularization increased. The shorter window hurt at the weaker penalty and helped at the stronger penalty. This interaction was exploratory.","",
        f"Before the intervention, mean approach RMSE was {pre[0]:.2f} mm for E120 and {pre[1]:.2f} mm for the selected fit. The selected fit also tracked better on unchanged continuations. The relative increase attributable to the intervention remains uncertain.","",
        "## Historical comparison","",
        "These retrospective absolute-error comparisons used the original position ridge. E226 used joint 3, E227 used its five new locations and E228 used all six locations with a privileged common approach. Each interval resamples whole families within one experiment. E228 subsequently supplied development arms for E229.","",
        "| Study | Learned RMSE (mm) | Original ridge RMSE (mm) | Original minus learned (mm), 95% interval |","|---|---:|---:|---:|"])
    for h in study.read(ROOT/"historical_rmse.json"):
        lines.append(f"| {h['experiment']} | {h['means_mm'][0]:.2f} | {h['means_mm'][1]:.2f} | {interval(dict(mean=h['difference_mm'],ci95=h['ci95']))} |")
    lines.extend(["","[Paper scope and draft abstract](paper_scope.md) · [Protocol](protocol.json) · [Development sweep](selection.json) · [Paired results](results.json) · [Trajectories and errors](per_episode.json) · [Factor analysis](factor_results.json) · [Replays](videos/index.html) · [Reproduction](reproduction.md)"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    source = ROOT/"source"
    source.mkdir(exist_ok=True)
    for module in Path(__file__).parent.glob("absolute_tracking*.py"):
        shutil.copy2(module,source/module.name)
    study.save(ROOT/"runtime.json",dict(python=platform.python_version(),numpy=np.__version__,
        torch=study.torch.__version__,mujoco=study.mujoco.__version__,platform=platform.platform()))


if __name__=="__main__":
    main()
