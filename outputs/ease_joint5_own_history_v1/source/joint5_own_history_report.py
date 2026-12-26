"""E211 outcome, temporal-integrity checks and matched baseline/candidate videos."""
from collections import Counter
import shutil
import sys
from pathlib import Path
import numpy as np

from .grasp_comparison_videos import gallery,render
from .joint5_own_history import FIRST,MODES,ROOT,prev,select
from .joint5_x_swap_report import baseline,write_rows


def verify(mode,side):
    folder=ROOT/mode/side
    ref=baseline(side)
    name=prev.stem(prev.PAIR[side]["case"])
    def file(p,sub):
        return prev.read(p/sub/(name+".json"))
    t,rt=file(folder,"trials"),file(ref,"trials")
    a,ra=file(folder,"actions"),file(ref,"actions")
    tr=t["trace"]
    onset=[i for i,v in enumerate(tr) if v["phase"]=="descend"][FIRST-1]
    assert tr[:onset]==rt["trace"][:onset] and a[:onset]==ra[:onset]
    assert a[onset]["nominal_action"]==ra[onset]["nominal_action"]
    assert t["calibration"]==rt["calibration"] and t["initial_estimator"]==rt["initial_estimator"]
    assert t["initial_estimator"]["bias"]==t["final_estimator"]["bias"]
    history=prev.read(folder/"history_decisions.json")
    assert [r["global_command"]-1 for r in history]==[i for i,v in enumerate(tr) if v["phase"] in ("approach","descend")]
    motions,errors,steps=[],[],[]
    with np.load(folder/"states"/(name+".npz")) as buf,np.load(ref/"states"/(name+".npz")) as orig:
        states=buf["states"]
        np.testing.assert_array_equal(states[:onset],orig["states"][:onset])
        for r in history:
            i=r["global_command"]-1
            assert len(motions)==r["prior_samples"]
            dq=states[i,:6]-a[i]["q_before"]
            dx=1000*(tr[i]["position"][0]-a[i]["position_before"][0])
            np.testing.assert_allclose(dq,r["measured_dq"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(dx,r["measured_x_mm"],rtol=0,atol=1e-10)
            value,label,ratio,loss=select(mode,r["native"],r["analytical"],motions,errors)
            assert label==r["chosen"]
            np.testing.assert_allclose([value,ratio],[r["proposed"],r["independent_fraction"]],atol=1e-12)
            np.testing.assert_allclose(loss,r["past_mse"],atol=1e-10)
            expected=value if r["command"]>=FIRST and r["eligible"] else r["native"]
            np.testing.assert_allclose(expected,r["used"],atol=1e-12)
            assert r["changed_estimate"]==(r["eligible"] and r["command"]>=FIRST and value!=r["native"])
            e=np.asarray(r["errors_mm"])
            np.testing.assert_allclose(e-e[0],1000*dq[4]*np.array([0,r["analytical"]-r["native"],-.5*r["native"]]),atol=1e-10)
            motions.append(dq)
            errors.append(e)
            if r["phase"]=="descend":
                steps.append(dict(mode=mode,side=side,command=r["command"],samples_before=i,native=r["native"],
                                  used=r["used"],choice=label,independent_fraction=ratio,applied=r["changed_estimate"],
                                  max_action_shift_mrad=r["max_delta_mrad"],issued_j4_mrad=1000*a[i]["executed_command"][3],
                                  route=r["route"],fallback=r["fallback"],height_mm=1000*tr[i]["position"][2],
                                  xy_cube_mm=1000*np.linalg.norm(np.subtract(tr[i]["position"][:2],tr[i]["object"][:2]))))
    close=next(i for i,v in enumerate(tr) if v["phase"]=="close")
    end=tr[close-1]
    summary=dict(mode=mode,side=side,**{k:t[k] for k in ("success","lifted","grasped","collision")},
                 preclose_z_mm=1000*end["position"][2],
                 preclose_xy_mm=1000*np.linalg.norm(np.subtract(end["position"][:2],end["object"][:2])),
                 command9=steps[8],descent_commands=len(steps),
                 choices=dict(Counter(r["choice"] for r in steps if r["command"]>=FIRST)),
                 changed_estimates=sum(r["applied"] for r in steps),
                 changed_actions=sum(r["max_action_shift_mrad"]>1e-5 for r in steps),
                 first_route=next((r["command"] for r in steps if r["route"]),None),
                 fallbacks=sum(r["fallback"] for r in steps))
    return summary,steps


def main(modes):
    out,steps,clips=[],[],[]
    videos=ROOT/"videos"
    videos.mkdir(exist_ok=True)
    for mode in modes:
        for side in prev.SIDES:
            row,data=verify(mode,side)
            out.append(row)
            steps.extend(data)
            name=prev.stem(prev.PAIR[side]["case"])
            label="Originally missed" if side==prev.SIDES[0] else "Originally placed"
            title=f"E211  /  {label}  /  {mode}"
            path=videos/(side+"_"+mode+".mp4")
            specs=[("Native E120",baseline(side),name),("E120 / "+mode,ROOT/mode/side,name)]
            clip=render(path,title,specs,[("descend",8,"history rule starts")],True)
            clips.append(dict(clip,caption=title))
    prev.save(ROOT/"outcomes.json",out)
    write_rows(ROOT/"descent_steps.csv",steps)
    gallery(videos,"E211 · Can the arm select its own joint-5 estimate?",
            "Each clip compares two complete episodes on the same placement and calibration. Native E120 is on the left. The right panel applies the named rule from descent command 9. The two panels are aligned by task phase.",clips)
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for name in ("joint5_own_history","joint5_own_history_report"):
        shutil.copyfile(Path(__file__).with_name(name+".py"),src/(name+".py"))
    inputs=[prev.PAIR_FILE,prev.frozen.ROOT/"lock.json",Path(prev.__file__),Path(prev.controller.__file__)]
    for side in prev.SIDES:
        inputs.extend(p for p in baseline(side).rglob("*") if p.is_file())
    prev.save(ROOT/"inputs.json",{str(p):prev.frozen.digest(p) for p in inputs})


def finalize():
    outcomes=prev.read(ROOT/"outcomes.json")
    assert len(outcomes)==len(MODES)*len(prev.SIDES)
    manifest=prev.read(ROOT/"videos/manifest.json")
    assert len(manifest)==len(outcomes)
    for v in manifest:
        assert prev.frozen.digest(ROOT/"videos"/v["file"])==v["sha256"] and v["frames"]>0
    known=prev.read(baseline(prev.SIDES[0]).parents[1]/"hashes.json")
    pairs=[]
    for side in prev.SIDES:
        folder=baseline(side)
        for path in folder.rglob("*"):
            if path.is_file():
                assert prev.frozen.digest(path)==known[path.relative_to(folder.parents[1]).as_posix()]
        native=prev.read(folder/"outcome.json")
        for row in outcomes:
            if row["side"]==side:
                pairs.append(dict(rule=row["mode"],placement=side,native_placed=native["success"],
                                  rule_placed=row["success"],rule_grasped=row["grasped"],rule_lifted=row["lifted"],
                                  native_collision=native["collision"],rule_collision=row["collision"],
                                  command9_native=row["command9"]["native"],command9_used=row["command9"]["used"],
                                  preclose_z_mm=row["preclose_z_mm"],preclose_xy_mm=row["preclose_xy_mm"]))
    write_rows(ROOT/"paired_outcomes.csv",pairs)
    shutil.copyfile(__file__,ROOT/"source"/Path(__file__).name)
    prev.save(ROOT/"hashes.json",{p.relative_to(ROOT).as_posix():prev.frozen.digest(p) for p in sorted(ROOT.rglob("*"))
                                 if p.is_file() and p.name!="hashes.json"})


if __name__=="__main__":
    if sys.argv[1:]==["finalize"]:
        finalize()
    else:
        main(sys.argv[1:] or MODES)
        finalize()
