"""Trace E120's six motion channels and six joint sensitivities through the unchanged projection."""
import csv
from math import comb
from pathlib import Path

import mujoco
import numpy as np

from .arm_pick_place import ROT_SCALE, direction_jacobian
from .joint4_motion_estimates import ROOT, prev

CHANNELS=("x","y","z","tool_axis_x","tool_axis_y","tool_axis_z")
JOINTS=tuple(f"j{i}" for i in range(1,7))
ANCHORS=(9,17,18)


def table(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def geom_jac(m,d,site):
    linear,angular=(np.zeros((3,m.nv)) for _ in range(2))
    mujoco.mj_jacSite(m,d,linear,angular,site)
    rot=d.site_xmat[site].reshape(3,3)
    return np.vstack([linear[:,:6],ROT_SCALE*direction_jacobian(rot,angular[:,:6])])


def track(side):
    folder=ROOT/prev.BASE/side
    name=prev.stem(prev.PAIR[side]["case"])
    logs=prev.read(folder/"descent.json")
    trial=prev.read(folder/"trials"/(name+".json"))
    with np.load(folder/"states"/(name+".npz")) as f:
        states=f["states"]
    m=mujoco.MjModel.from_xml_path(str(folder/"states"/(name+".xml")))
    d=mujoco.MjData(m)
    site=m.site("grasp_center").id
    estimates=[]
    cells=[]
    for k,l in enumerate(logs,1):
        i=l["global_command"]-1
        def load(s):
            d.qpos[:],d.qvel[:]=s[:m.nq],s[m.nq:]
            mujoco.mj_forward(m,d)
            return np.r_[d.site_xpos[site],ROT_SCALE*d.site_xmat[site].reshape(3,3)[:,2]]
        before=load(states[i-1])
        np.testing.assert_array_equal(d.qpos,l["full_qpos_before"])
        truth=geom_jac(m,d,site)
        j=np.array(l["estimator_jacobian"])
        if l["eligible"]:
            np.testing.assert_array_equal(j,l["estimated_jacobian"])
            np.testing.assert_allclose(j.T@j+.015**2*np.eye(6),l["metric"],atol=1e-13)
        dq=states[i,:6]-states[i-1,:6]
        dx=load(states[i])-before
        np.testing.assert_allclose(d.site_xpos[site],trial["trace"][i]["position"],atol=1e-12)
        predicted=j@dq
        for axis,label in enumerate(CHANNELS):
            for col,joint in enumerate(JOINTS):
                cells.append(dict(side=side,command=k,global_command=i+1,channel=label,joint=joint,
                    e120_m_per_rad=j[axis,col],geometric_m_per_rad=truth[axis,col],
                    prediction_error_mm=1000*(predicted[axis]-dx[axis]),actual_step_mm=1000*dx[axis],
                    predicted_step_mm=1000*predicted[axis],measured_dq_rad=dq[col],route=l["route_active"],
                    clearance=l["eligible"]))
        estimates.append(j)
    return logs,estimates,cells


def credit(values):
    n=6
    return np.array([sum((values[s|1<<i]-v)/(n*comb(n-1,s.bit_count()))
                         for s,v in enumerate(values) if not s&(1<<i)) for i in range(n)])


def compare(k,ls,js):
    # Two independent outer factors (target and feasible set). These weights reproduce
    # the E208 three-factor Shapley allocation to the metric, with interactions included.
    contexts=((1,1,1/3),(0,1,1/6),(1,0,1/6),(0,0,1/3))
    base=dict(command=k,miss_route=ls[0]["route_active"],success_route=ls[1]["route_active"],
              miss_eligible=ls[0]["eligible"],success_eligible=ls[1]["eligible"])
    result=dict(base,miss_issued_mrad=1000*ls[0]["executed_command"][3],
                success_issued_mrad=1000*ls[1]["executed_command"][3])
    masks=np.array([[bool(s&(1<<i)) for i in range(6)] for s in range(64)])
    entries=[]
    status=[0,0]
    def solve(metric,target,feasible):
        rec=ls[feasible]
        if not rec["eligible"]:
            # An inactive clearance check passes its incoming command straight to the actuators.
            assert not rec["route_active"] and not rec["handoff_control"]
            cmd=np.clip(np.clip(ls[target]["nominal_action"],-.04,.04)+np.array(rec["q_before"]),-2.5,2.5)-rec["q_before"]
            return 1000*cmd[3]
        args=[ls[target]["optimization_target"],rec["bias"],rec["q_before"],rec["effective_distance"],rec["gradient"]]
        cmd,info,_=prev.controller.prior.project(*map(np.asarray,args),metric)
        status[0]+=1
        status[1]+=int(info["fallback"])
        return 1000*cmd[3]

    def metric(j):
        return j.T@j+.015**2*np.eye(6)
    for side in (0,1):
        np.testing.assert_allclose(solve(metric(js[side]),side,side),1000*ls[side]["executed_command"][3],atol=1e-7)
    for dim,keys in (("row",CHANNELS),("column",JOINTS)):
        total=np.zeros(64)
        for s,mask in enumerate(masks):
            mat=np.where(mask[:,None] if dim=="row" else mask[None,:],js[0],js[1])
            h=metric(mat)
            total[s]=sum(w*solve(h,t,f) for t,f,w in contexts)
        parts=credit(total)
        effect=total[-1]-total[0]
        np.testing.assert_allclose(parts.sum(),effect,atol=1e-8)
        if dim=="row":
            result["metric_effect_mrad"]=effect
        else:
            np.testing.assert_allclose(result["metric_effect_mrad"],effect,atol=1e-8)
        result.update({key+"_mrad":v for key,v in zip(keys,parts)})
    if k in ANCHORS:
        for axis,label in enumerate(CHANNELS):
            for col,joint in enumerate(JOINTS):
                row=dict(command=k,channel=label,joint=joint)
                for side,key in ((0,"miss"),(1,"success")):
                    mat=js[side].copy()
                    mat[axis,col]=js[1-side][axis,col]
                    row[key+"_donor_minus_native_mrad"]=solve(metric(mat),side,side)-1000*ls[side]["executed_command"][3]
                    row[key+"_estimate"]=js[side][axis,col]
                entries.append(row)
    result["solver_calls"]=status[0]
    result["fallbacks"]=status[1]
    return result,entries


def main():
    tracks=[track(side) for side in prev.SIDES]
    cells=tracks[0][2]+tracks[1][2]
    table("estimates_and_motion.csv",cells)
    rows,singles=[],[]
    for k in range(9,min(len(tr[0]) for tr in tracks)+1):
        row,entries=compare(k,[tr[0][k-1] for tr in tracks],[tr[1][k-1] for tr in tracks])
        rows.append(row)
        singles.extend(entries)
    table("metric_contributions.csv",rows)
    table("single_entry_swaps.csv",singles)
    with (prev.ROOT/"projection_swaps.csv").open(encoding="utf8") as f:
        old={int(r["command"]):float(r["metric_mrad"]) for r in csv.DictReader(f)}
    for row in rows:
        if row["command"] in old:
            np.testing.assert_allclose(row["metric_effect_mrad"],old[row["command"]],atol=1e-7)
    prev.save(ROOT/"checks.json",dict(lengths=[len(tr[0]) for tr in tracks],paired=len(rows),
        solver_evaluations=sum(r["solver_calls"] for r in rows),
        fallback_evaluations=sum(r["fallbacks"] for r in rows),matched_prior_commands=9))


if __name__=="__main__":
    main()
