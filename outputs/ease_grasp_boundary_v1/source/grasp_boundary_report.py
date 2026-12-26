"""Summarize and render E204 fixed-seed neighboring grasps and failures."""
import csv
from collections import Counter
from pathlib import Path
import shutil
import numpy as np
from .grasp_boundary_replay import ROOT,MATCH,PANELS,read,save,digest
from .grasp_divergence_analysis import from_trace,first_event
from .grasp_comparison_videos import render,gallery


def endpoint_trace(cell,task0,task1):
    w=cell["weight"]; folder=Path(cell["folder"])
    xy=np.array(task0["xy"])*(1-w)+np.array(task1["xy"])*w
    t=read(folder/"trials"/(cell["stem"]+".json"))
    rec=from_trace(t,dict(xy=xy))
    close=int(np.where(rec["phase"]=="close")[0][0])
    probe=int(np.where(rec["phase"]=="probe")[0][0])
    def measures(k):
        return dict(xy_mm=float(rec["xy"][k]),cube_gap_mm=float(rec["cube_gap"][k]),
                    height_mm=abs(float(rec["xyz"][k,2])-.24)*1000,axis=float(rec["axis"][k]),cube_motion_mm=float(rec["push"][k]))
    return rec,dict(xy_m=xy.tolist(),preclose=measures(close-1),end_descent=measures(probe-1),grasped=t["grasped"],placed=t["success"])


def main():
    lookup={(r["panel"],r["failure"]):r for r in read(MATCH/"paired_results.json")}
    rows=[];clips=[];folder=ROOT/"videos";folder.mkdir(exist_ok=True)
    for (panel,i),base in lookup.items():
        r=read(ROOT/panel/f"pair_{i}/result.json")
        if not r["bracket"]:rows.append(r);continue
        tasks=read(PANELS[panel]/"cases.json")
        l=r["failed_endpoint"];h=r["grasp_endpoint"]
        left,le=endpoint_trace(l,tasks[i],tasks[r["control"]])
        right,he=endpoint_trace(h,tasks[i],tasks[r["control"]])
        assert not le["grasped"] and he["grasped"] and np.isclose(np.linalg.norm(np.subtract(le["xy_m"],he["xy_m"]))*1000,r["final_mm"])
        assert left["trial"]["calibration"]==right["trial"]["calibration"] and left["trial"]["initial_estimator"]==right["trial"]["initial_estimator"]
        first=first_event(left,right)
        exact_phase=(first or {}).get("phase","none")
        r.update(first=first,near_first_phase=exact_phase,original_first_phase=base["first_phase"],
                 near_failure=le,near_grasp=he)
        rows.append(r)
        marks=[]
        if first:
            cp=first["phase_command"]-1
            if first["alignment"]=="phase endpoints":
                cp=max(sum(rec["phase"]==exact_phase) for rec in (left,right))-1
            marks=[(exact_phase,cp,"first detected geometry difference")]
        name=f"{panel}_pair_{i}.mp4"
        title=f"{panel} / arm {r['arm']} / pair {i} / {r['final_mm']:.1f} mm apart"
        clip=render(folder/name,title,[("No grasp / fixed calibration",Path(l["folder"]),l["stem"]),
                    ("Grasp / same calibration",Path(h["folder"]),h["stem"])],marks)
        clips.append(dict(clip,caption=title,panel=panel,pair=i,full_task=[le["placed"],he["placed"]]))
        print("Boundary",panel,i,round(r["final_mm"],2),flush=True)
    gallery(folder,"Nearby placements with opposite grasp outcomes","Each pair has identical arm, home, calibration history, estimator and controller. XY endpoints were chosen by bisection. Phases align at their starts; the shorter side holds its endpoint. The marker indicates the first sustained diagnostic difference or phase-end separation. A successful grasp can still fail later in the pick-and-place task.",clips)
    save(ROOT/"paired_results.json",rows)
    valid=[r for r in rows if r["bracket"]]
    def summarize(group):
        br=[r for r in group if r["bracket"]]
        return dict(pairs=len(group),bracketed=len(br),midpoints=sum(len(r["midpoints"]) for r in br),
            same_cal=sum(r["same_measured_calibration"] for r in br),
            median_final_mm=float(np.median([r["final_mm"] for r in br])) if br else None,
            phases=dict(Counter(r["near_first_phase"] for r in br)),
            close_gap_failure_mm=float(np.median([r["near_failure"]["preclose"]["cube_gap_mm"] for r in br])) if br else None,
            close_gap_grasp_mm=float(np.median([r["near_grasp"]["preclose"]["cube_gap_mm"] for r in br])) if br else None)
    s=summarize(rows)
    byarm={a:summarize([r for r in rows if r["arm"]==a]) for a in sorted({r["arm"] for r in rows})}
    save(ROOT/"summary.json",dict(overall=s,by_arm=byarm,by_panel={p:summarize([r for r in rows if r["panel"]==p]) for p in PANELS}))
    with (ROOT/"per_arm.csv").open("w",newline="",encoding="utf8") as f:
        fields="arm pairs bracketed midpoints same_cal median_final_mm close_gap_failure_mm close_gap_grasp_mm".split()
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for a,v in byarm.items():w.writerow(dict(arm=a,**v))
    with (ROOT/"per_pair.csv").open("w",newline="",encoding="utf8") as f:
        fields="panel arm failure control bracket seed original_mm final_mm near_first_phase original_first_phase same_measured_calibration".split()
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    brief=f"{s['bracketed']}/29 original pairs yielded opposite grasps at fixed calibration within 10 mm. Median final separation was {s['median_final_mm']:.1f} mm across {s['midpoints']} new midpoint rollouts."
    phases=", ".join(f"{k} {v}" for k,v in s["phases"].items())
    orig=Counter(r["original_first_phase"] for r in valid)
    doc=["# E204 · Fixed-seed placement boundaries for grasp acquisition","",brief,"",
         "The original same-arm matches could be far apart. For each eligible pair this experiment held the arm, home, estimator and calibration seed fixed and repeatedly tested the midpoint between a failed and a successful grasp. The controller, budgets and recovery stayed frozen. Transport goals were interpolated along with cube positions. Each refinement retains an observed failure and grasp; the pair need not delimit the only boundary on that line.",
         "",f"All {len(valid)} final pairs had identical measured calibration histories and initial estimators. The largest separation was {max(r['final_mm'] for r in valid):.1f} mm. Pairs without opposite outcomes at either fixed seed are recorded as unbracketed. The successful side is defined by a simultaneous two-pad grasp and may subsequently lose the object.",
         "",f"The original matches corresponding to these brackets first separated in {dict(orig)}. With the same seed and nearby placements, first geometry differences under the E202 detector were: {phases}. A label of none means no threshold crossing in the four audited phases. It does not imply identical trajectories. Median horizontal gripper-to-cube gaps immediately before closing were {s['close_gap_failure_mm']:.1f} mm on the failed side and {s['close_gap_grasp_mm']:.1f} mm on the grasped side. These gaps are measured to the actual cube, distinct from the controller's active grasp waypoint.",
         "","These are outcome-guided local sensitivity tests. They show where small placement changes suffice to flip the grasp under identical calibration; they cannot estimate success rates or establish a single geometric cause.","",
         "[Per-pair measurements](per_pair.csv) · [All midpoint paths and first events](paired_results.json) · [Per-arm results](per_arm.csv) · [Paired videos](videos/index.html)"]
    (ROOT/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    # E203 may still be rendering. Registration is sequenced by the driver.
    from .grasp_comparison_report import register
    register(ROOT,"E204","Fixed-seed local grasp boundaries",brief,["grasp_boundary_replay.py","grasp_boundary_report.py","grasp_comparison_videos.py","grasp_divergence_analysis.py","grasp_divergence_replay.py"])


if __name__=="__main__":main()

