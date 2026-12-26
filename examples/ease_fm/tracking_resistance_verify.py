"""Measure substep calibration travel and audit signed hinge rotations in E226."""
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import tracking_resistance as study


def capture(env,case,pose,seed):
    """Read the true gripper pose at each integration endpoint from a separate MjData."""
    step=mujoco.mj_step
    scratch=mujoco.MjData(env.model)
    path=[]
    def measure(model,data):
        step(model,data)
        scratch.qpos[:]=data.qpos
        mujoco.mj_kinematics(model,scratch)
        path.append(scratch.site_xpos[env.site].copy())
    with patch.object(mujoco,"mj_step",measure):
        _,xyz,_,_,stamp=study.old.track.calibrate(env,case,pose,seed)
    positions=np.vstack((xyz[0],path))
    assert positions.shape==(161,3)
    np.testing.assert_allclose(positions[::20],xyz,rtol=0,atol=1e-12)
    return positions,stamp


def verify_travel():
    study.verify()
    cases=study.read(study.ROOT/"cases.json")
    output=[]
    for case in cases:
        for pose in range(2):
            seed=case["seed"]*10+pose
            paths=[]
            stamps=[]
            for _ in study.METHODS:
                env=study.old.track.environment(case)
                points,stamp=capture(env,case,pose,seed)
                paths.append(points)
                stamps.append(stamp)
            np.testing.assert_array_equal(paths[0],paths[1])
            assert stamps[0]==stamps[1]
            output.append(dict(seed=seed,stamp=stamps[0],substep_hash=study.old.track.checksum(paths[0]),
                               travel_mm=1000*np.linalg.norm(np.diff(paths[0],axis=0),axis=1).sum()))
    study.save(study.ROOT/"calibration_substeps.json",output)


def verify_angles():
    results=[]
    for case in study.read(study.ROOT/"cases.json")[::4]:
        env=study.old.track.environment(case)
        for angle in study.ANGLES[1:]:
            # Independent model for each signed change. Use a locked pose from each family.
            env=study.old.track.environment(case)
            joint=env.model.joint("j2").id
            body=env.model.jnt_bodyid[joint]
            old_axis=env.model.jnt_axis[joint].copy()
            study.old.change_axis(env,angle)
            sine=env.model.jnt_axis[joint]@np.roll(old_axis,1)
            np.testing.assert_allclose(sine,np.sin(np.deg2rad(angle)),atol=1e-12,rtol=0)
            tree=ET.fromstring(env.xml)
            link=tree.find(".//body[@name='link2']")
            link.set("quat"," ".join(map(str,env.model.body_quat[body])))
            link.find("joint").set("axis"," ".join(map(str,env.model.jnt_axis[joint])))
            rebuilt=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
            twin=mujoco.MjData(rebuilt)
            mujoco.mj_setState(rebuilt,twin,study.old.snapshot(env),study.old.STATE)
            mujoco.mj_forward(rebuilt,twin)
            np.testing.assert_allclose(twin.xmat,env.data.xmat,rtol=0,atol=1e-10)
            twin.ctrl[2]+=.02
            env.data.ctrl[:]=twin.ctrl
            mujoco.mj_step(rebuilt,twin,nstep=20)
            mujoco.mj_step(env.model,env.data,nstep=20)
            mujoco.mj_forward(rebuilt,twin)
            mujoco.mj_forward(env.model,env.data)
            tip_error=float(np.linalg.norm(env.data.site_xpos[env.site]-twin.site_xpos[env.site]))
            assert tip_error<1e-6
            results.append(dict(family=case["family"],angle=angle,compiled_tip_error_m=tip_error))
    study.save(study.ROOT/"axis_checks.json",results)


if __name__=="__main__":
    verify_travel()
    verify_angles()
