"""E230: recompile the changed hinge and replay commands on one pose per design."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import known_arm_tracking as study


def replay_error(model,state,n,commands,actual):
    data = mujoco.MjData(model)
    mujoco.mj_setState(model,data,state,study.base.exp.STATE)
    mujoco.mj_forward(model,data)
    positions = []
    for command in commands:
        data.ctrl[:n] = command
        mujoco.mj_step(model,data,nstep=round(.04/model.opt.timestep))
        mujoco.mj_forward(model,data)
        positions.append(data.site_xpos[model.site("tracking_tool").id].copy())
    return float(1000*np.linalg.norm(np.asarray(positions)-actual,axis=1).max())


def main():
    checks = []
    for case in study.read(study.ROOT/"cases.json"):
        if case["pose"]!=0:
            continue
        name = case["arm"]
        n = study.ARMS[name][0]
        xml,_ = study.model_xml(name,False)
        with np.load(study.ROOT/"trials"/f"{case['seed']}.npz") as p:
            for j in range(1,n+1):
                for method in study.METHODS:
                    m = mujoco.MjModel.from_xml_string(xml)
                    d = mujoco.MjData(m)
                    state = p[method+"_switch"]
                    mujoco.mj_setState(m,d,state,study.base.exp.STATE)
                    mujoco.mj_forward(m,d)
                    study.tilt(m,d,j)
                    tree = ET.fromstring(xml)
                    link = tree.find(f".//body[@name='{m.body(m.jnt_bodyid[j-1]).name}']")
                    link.set("quat"," ".join(map(str,m.body_quat[m.jnt_bodyid[j-1]])))
                    link.find("joint").set("axis"," ".join(map(str,m.jnt_axis[j-1])))
                    rebuilt = mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
                    twin = mujoco.MjData(rebuilt)
                    mujoco.mj_setState(rebuilt,twin,state,study.base.exp.STATE)
                    mujoco.mj_forward(rebuilt,twin)
                    np.testing.assert_allclose(twin.xmat,d.xmat,rtol=0,atol=1e-10)
                    commands,actual = p[f"{method}_{j}_command"],p[f"{method}_{j}_xyz"]
                    raw = replay_error(rebuilt,state,n,commands,actual)
                    # A fresh compiler computes the constraint weights at the new
                    # reference pose. The in-place intervention retains the old weights.
                    rebuilt.dof_invweight0[:] = m.dof_invweight0
                    rebuilt.body_invweight0[:] = m.body_invweight0
                    matched = replay_error(rebuilt,state,n,commands,actual)
                    checks.append(dict(arm=name,joint=j,method=method,max_difference_mm=raw,
                                       matched_weight_difference_mm=matched))
    study.save(study.ROOT/"recompiled_checks.json",checks)
    print("Recompiled branches",len(checks),"largest tip difference (mm)",max(c["max_difference_mm"] for c in checks))
    print("Matched solver weights (mm)",max(c["matched_weight_difference_mm"] for c in checks))


if __name__=="__main__":
    main()
