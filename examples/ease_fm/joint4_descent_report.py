"""Aggregate E208 controller stages, validate executed motions, and render the saved episodes."""
from collections import Counter
import csv
from math import comb
import shutil
from pathlib import Path

import mujoco
import numpy as np

from .grasp_comparison_videos import gallery,render
from .joint4_descent import ROOT, PAIR, PAIR_FILE, SIDES, BASE, read, save, stem, frozen,controller

MODES = (BASE,"joint4","balanced","constrained","dual_progress","pulse17")
GEOMS = ["link"+str(i) for i in range(6)]+["palm","left_pad","right_pad"]


def table(path,rows):
    with path.open("w",newline="",encoding="utf8") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure(mode,side):
    folder = ROOT/mode/side
    name = stem(PAIR[side]["case"])
    t = read(folder/"trials"/(name+".json"))
    tr = t["trace"]
    actions = read(folder/"actions"/(name+".json"))
    with np.load(folder/"states"/(name+".npz")) as buf:
        states = buf["states"]
    m = mujoco.MjModel.from_xml_path(str(folder/"states"/(name+".xml")))
    site = m.site("grasp_center").id
    rows = []
    inds = [i for i,v in enumerate(tr) if v["phase"]=="descend"]
    decisions = Counter()
    for u,i in zip(read(folder/"clearance_trace.json"),inds):
        k = u["command"]
        l,a = u["clearance"],actions[i]
        assert i==inds[k-1] and not l["route_active"] and not l["handoff_control"]
        pre = np.asarray(a["position_before"])
        pos = np.asarray(tr[i]["position"])
        goal = np.asarray(l["goal"])
        orig = np.array(u["original_projected"])
        cmd = np.asarray(a["executed_command"])
        np.testing.assert_allclose(cmd-orig,np.array(u["correction_mrad"])/1000,atol=1e-10)
        d = mujoco.MjData(m)
        def predict(v):
            mujoco.mj_resetData(m,d)
            d.qpos[:],d.qvel[:] = states[i-1,:m.nq],states[i-1,m.nq:]
            mujoco.mj_forward(m,d)
            d.ctrl[:6],d.ctrl[6:] = d.qpos[:6]+v,0.
            mujoco.mj_step(m,d,nstep=20)
            mujoco.mj_forward(m,d)
            return d.site_xpos[site].copy()
        np.testing.assert_allclose(predict(cmd),pos,atol=1e-10,rtol=0)
        native = predict(orig)
        xy = np.linalg.norm(pos[:2]-goal[:2])
        gain = (native[2]-pos[2])*1000
        extra = (xy-np.linalg.norm(native[:2]-goal[:2]))*1000
        applied = bool(np.max(np.abs(cmd-orig))>1e-8)
        if applied:
            assert gain>=.05-1e-7 and extra<=1e-7
        assert np.max(abs(cmd-orig)[[0,1,2,4,5]])<=.003000001 and abs(cmd[3]-orig[3])<=.006000001
        g,rhs = np.array(l["gradient"]),np.array(l["rhs"])
        assert min(g@cmd-rhs)>=-1e-7
        decisions.update(v["decision"] for v in u["candidates"])
        rows.append(dict(mode=mode,side=side,command=k,reference_j4_mrad=1000*a["base_action"][3],
            proposal_j4_mrad=1000*a["correction_action"][3],e120_j4_mrad=1000*a["nominal_action"][3],
            target_j4_mrad=1000*l["optimization_target"][3],bounds_only_j4_mrad=1000*u["bounds_only"][3],
            native_projected_j4_mrad=1000*orig[3],issued_j4_mrad=1000*cmd[3],
            measured_j4_mrad=1000*(states[i,3]-a["q_before"][3]),applied=applied,
            x_mm=1000*pos[0],y_mm=1000*pos[1],z_mm=1000*pos[2],xy_error_mm=1000*xy,
            step_down_mm=1000*(pre[2]-pos[2]),local_extra_descent_mm=gain,local_extra_xy_error_mm=extra,
            active_clearance=",".join(n for n,v in zip(GEOMS,g@orig-rhs) if abs(v)<1e-7),
            native_fallback=l["solve"]["fallback"],min_actual_clearance_mm=1000*min(l["substep_min"])))
    assert len(rows)==17
    if mode=="pulse17":
        with np.load(ROOT/BASE/side/"states"/(name+".npz")) as ref:
            np.testing.assert_array_equal(states[:inds[16]],ref["states"][:inds[16]])
    first_close = next(i for i,v in enumerate(tr) if v["phase"]=="close")
    preclose = tr[first_close-1]
    summary = dict(mode=mode,side=side,**read(folder/"outcome.json"),applied=sum(r["applied"] for r in rows),
                   z17_mm=rows[-1]["z_mm"],xy17_mm=rows[-1]["xy_error_mm"],decisions=dict(decisions),
                   preclose_cube_gap_mm=1000*np.linalg.norm(np.subtract(preclose["position"][:2],preclose["object"][:2])))
    return rows,summary


def main():
    all_rows,results,baseline = [],[],{}
    for mode in MODES:
        for side in SIDES:
            rows,s = measure(mode,side)
            if mode==BASE:
                baseline[side]=rows
            diffs = [r["xy_error_mm"]-b["xy_error_mm"] for r,b in zip(rows,baseline[side])]
            s.update(extra_depth17_mm=baseline[side][-1]["z_mm"]-s["z17_mm"],extra_xy17_mm=diffs[-1],
                     worst_extra_xy_mm=max(diffs))
            all_rows.extend(rows)
            results.append(s)
    table(ROOT/"joint4_commands_1_17.csv",all_rows)
    save(ROOT/"summary.json",results)
    project_attribution()
    figure(all_rows)
    inputs=[PAIR_FILE, frozen.ROOT/"lock.json", frozen.ROOT/"cases.json",
            Path(controller.__file__),Path(controller.prior.__file__)]
    for side in SIDES:
        ep=PAIR[side]
        inputs.extend(Path(ep["folder"])/sub/(ep["stem"]+ext) for sub,ext in
                      [("trials",".json"),("actions",".json"),("states",".npz"),("states",".xml")])
    save(ROOT/"inputs.json",{str(p):frozen.digest(p) for p in inputs})
    vids=ROOT/"videos"
    vids.mkdir(exist_ok=True)
    clips=[]
    for mode in MODES:
        specs=[(label,ROOT/mode/side,stem(PAIR[side]["case"])) for side,label in zip(SIDES,("Originally missed","Originally placed"))]
        title=f"Case 100  /  {mode}  /  two fixed placements"
        clips.append(dict(render(vids/(mode+".mp4"),title,specs,[("descend",16,"end of correction window")],True),caption=title))
    for mode in ("constrained","dual_progress","pulse17"):
        for side,label in zip(SIDES,("Originally missed","Originally placed")):
            title=f"Case 100  /  {label}  /  {mode}"
            specs=[(m,ROOT/m/side,stem(PAIR[side]["case"])) for m in (BASE,mode)]
            clips.append(dict(render(vids/(mode+"_"+side+".mp4"),title,specs,[("descend",16,"end of correction window")],True),caption=title))
    gallery(vids,"E208 · Joint 4 during descent",
        "The first six clips compare the neighboring placements under one controller. The last six compare frozen E120 and a correction on identical tasks. Each panel shows the issued joint increments, measured joint travel and gripper displacement. Phases are aligned and shorter phases hold their final state.",clips)
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for name in ("joint4_descent","joint4_descent_report"):
        shutil.copyfile(Path(__file__).with_name(name+".py"),src/(name+".py"))
    save(ROOT/"hashes.json",{p.relative_to(ROOT).as_posix():frozen.digest(p) for p in ROOT.rglob("*")
                            if p.is_file() and p.name!="hashes.json"})


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True)
    for ax,side,title in zip(axes.T,SIDES,("Original miss","Original placement success")):
        base=[r for r in rows if r["mode"]==BASE and r["side"]==side]
        k=[r["command"] for r in base]
        for key,label in (("e120_j4_mrad","E120 request"),("issued_j4_mrad","Issued after clearance"),
                          ("measured_j4_mrad","Measured joint travel")):
            ax[0].plot(k,[r[key] for r in base],label=label)
        ax[0].set_title(title)
        ax[0].set_ylabel("Joint 4 (mrad)")
        for mode,label in (("constrained","Coordinated"),("dual_progress","Stricter XY"),("pulse17","Single command")):
            group=[r for r in rows if r["mode"]==mode and r["side"]==side]
            ax[1].plot(k,[r["xy_error_mm"]-b["xy_error_mm"] for r,b in zip(group,base)],label=label)
        ax[1].axhline(0,linewidth=.6,color="black")
        ax[1].set(xlabel="Descent command",ylabel="Extra horizontal error vs E120 (mm)",xticks=[1,5,9,13,17])
        for a in ax:
            a.spines[["top","right"]].set_visible(False)
    for a in axes[:,0]:
        a.legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/"joint4_trace.png",dpi=160)
    plt.close(fig)


def project_attribution():
    """Cross target, feasible set, and task-space metric offline on the two baseline command logs."""
    records=[read(ROOT/BASE/s/"clearance_trace.json") for s in SIDES]
    rows=[]
    for pair in zip(*records):
        values=[]
        for mask in range(8):
            target,feasible,metric=[pair[0 if mask&(1<<j) else 1]["clearance"] for j in range(3)]
            args=[target["optimization_target"],feasible["bias"],feasible["q_before"],
                  feasible["effective_distance"],feasible["gradient"],metric["metric"]]
            cmd,solve,_=controller.prior.project(*map(np.array,args))
            assert solve["solver_success"]
            values.append(1000*cmd[3])
        np.testing.assert_allclose([values[7],values[0]],[v["original_projected"][3]*1000 for v in pair],atol=1e-8)
        parts=[sum((values[s|(1<<j)]-v)/(3*comb(2,s.bit_count())) for s,v in enumerate(values)
                   if not s&(1<<j)) for j in range(3)]
        np.testing.assert_allclose(sum(parts),values[-1]-values[0],atol=1e-8)
        rows.append(dict(command=pair[0]["command"],delta_projected_j4_mrad=values[-1]-values[0],
                         target_mrad=parts[0],feasible_set_mrad=parts[1],metric_mrad=parts[2],
                         **{f"mask_{m}_j4_mrad":v for m,v in enumerate(values)}))
    table(ROOT/"projection_swaps.csv",rows)


if __name__=="__main__":
    main()
