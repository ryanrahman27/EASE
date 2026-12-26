"""Audits for substep travel, hinge changes and E226 reference parity."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from . import joint_location_transfer as study


def audit_calibration():
    rows=[]
    for case in study.read(study.ROOT/"cases.json"):
        for pose in range(2):
            seed=case["seed"]*10+pose
            paths=[]
            stamps=[]
            for _ in study.previous.METHODS:
                env=study.old.track.environment(case)
                path,stamp=study.audit.capture(env,case,pose,seed)
                paths.append(path)
                stamps.append(stamp)
            np.testing.assert_array_equal(*paths)
            assert stamps[0]==stamps[1]
            rows.append(dict(seed=seed,stamp=stamps[0],substep_hash=study.old.track.checksum(paths[0]),
                travel_mm=float(1000*np.linalg.norm(np.diff(paths[0],axis=0),axis=1).sum())))
    study.save(study.ROOT/"calibration_substeps.json",rows)


def audit_joints():
    rows=[]
    for c in study.read(study.ROOT/"cases.json")[::3]:
        for site in study.JOINTS:
            env=study.old.track.environment(c)
            joint=env.model.joint(f"j{site-1}").id
            body=env.model.jnt_bodyid[joint]
            orig=env.model.jnt_axis[joint].copy()
            study.tilt(env,site)
            np.testing.assert_allclose(env.model.jnt_axis[joint]@np.roll(orig,1),np.sin(np.pi/3),atol=1e-12)
            tree=ET.fromstring(env.xml)
            link=tree.find(f".//body[@name='link{site-1}']")
            link.set("quat"," ".join(map(str,env.model.body_quat[body])))
            link.find(f"joint[@name='j{site-1}']").set("axis"," ".join(map(str,env.model.jnt_axis[joint])))
            rebuilt=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
            twin=mujoco.MjData(rebuilt)
            mujoco.mj_setState(rebuilt,twin,study.old.snapshot(env),study.old.STATE)
            mujoco.mj_forward(rebuilt,twin)
            np.testing.assert_allclose(twin.xmat,env.data.xmat,rtol=0,atol=1e-10)
            twin.ctrl[site-1]+=.02
            env.data.ctrl[:]=twin.ctrl
            mujoco.mj_step(rebuilt,twin,nstep=20)
            mujoco.mj_step(env.model,env.data,nstep=20)
            mujoco.mj_forward(rebuilt,twin)
            mujoco.mj_forward(env.model,env.data)
            error=float(np.linalg.norm(env.data.site_xpos[env.site]-twin.site_xpos[env.site]))
            assert error<1e-6,(c["family"],site,error)
            rows.append(dict(family=c["family"],site=site,tip_difference_m=error))
    study.save(study.ROOT/"hinge_checks.json",rows)


def audit_reference():
    torch.set_num_threads(1)
    _,loaded,_=study.old.track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    c=study.read(study.ROOT/"cases.json")[0]
    first=c["seed"]*10
    rule=study.read(study.old.track.noise.ROOT/"lock.json")["rules"]["position/zero"]
    replays=study.previous.evaluate(c,0,models,rule,study.old.track.noise.library())
    errors={}
    with np.load(study.ROOT/"trials"/f"{first}.npz") as archive:
        assert str(archive["cal_stamp"])==str(replays["cal_stamp"])
        for m in study.previous.METHODS:
            for site,angle in (("pre","pre"),("0","0"),("3","60")):
                delta=archive[f"{m}_{site}_xyz"]-replays[f"{m}_{angle}_xyz"]
                errors[f"{m}_{site}"]=float(np.abs(delta).max())
                np.testing.assert_allclose(delta,0,rtol=0,atol=1e-8)
    study.save(study.ROOT/"reference_check.json",dict(seed=first,max_xyz_difference_m=errors))


if __name__=="__main__":
    study.verify()
    audit_calibration()
    audit_joints()
    audit_reference()
