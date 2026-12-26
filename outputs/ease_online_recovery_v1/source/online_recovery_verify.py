"""Independent numerical cross-checks of the hinge intervention and estimators."""
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import torch

from . import online_recovery as exp


def verify():
    torch.set_num_threads(1)
    _,loaded,_=exp.track.front.frozen.old.broad.setup()
    models=[loaded[f"reference_{i}"] for i in range(3)]
    bank=exp.track.noise.library()
    rules=exp.read(exp.track.noise.ROOT/"lock.json")["rules"]
    cases=exp.read(exp.ROOT/"cases.json")
    checks=[]
    for case in cases[::3]:
        env=exp.track.environment(case)
        seed=case["seed"]*10
        cq,p,obs,_,_=exp.track.calibrate(env,case,0,seed)
        with np.load(exp.ROOT/"trials"/f"{seed}.npz") as v:
            res=dict(seed=seed,family=case["family"])
            if case is cases[0]:
                maps=exp.track.noise.methods(cq,obs,bank,models)
                for m in ("E120","ridge"):
                    exp.track.calibrate(env,case,0,seed)
                    if m=="E120":
                        _,xyz,states=exp.track.track(env,maps[m],v["target"],v["sensor"][:exp.PHASE],cq,obs,models)
                        xyz,states=xyz[1:],states[1:]
                    else:
                        xyz,states=exp.continuation.update_rollout(env,maps[rules["position/zero"]],v["target"],
                                                                  v["sensor"][:exp.PHASE],obs[-1])
                    np.testing.assert_allclose(states,v[m+"_pre_state"],rtol=0,atol=1e-10)
                    res[m+"_E224_prefix_max_m"]=float(np.max(np.abs(xyz-v[m+"_pre_xyz"])))
            env.data.qpos[:]=v["ridge_pre_state"][-1]
            env.data.qvel[:]=0.
            mujoco.mj_forward(env.model,env.data)
            j0=env.jacobian()[:3,2].copy()
            exp.change_axis(env,60)
            jid=env.model.joint("j2").id
            bid=env.model.jnt_bodyid[jid]
            tree=ET.fromstring(env.xml)
            body=tree.find(".//body[@name='link2']")
            encode=lambda a:" ".join(str(x) for x in a)
            body.set("quat",encode(env.model.body_quat[bid]))
            body.find("joint").set("axis",encode(env.model.jnt_axis[jid]))
            compiled=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding="unicode"))
            twin=mujoco.MjData(compiled)
            mujoco.mj_setState(compiled,twin,exp.snapshot(env),exp.STATE)
            mujoco.mj_forward(compiled,twin)
            np.testing.assert_allclose(twin.xmat,env.data.xmat,atol=1e-10,rtol=0)
            res["change_in_joint3_column_m_per_rad"]=float(np.linalg.norm(j0-env.jacobian()[:3,2]))
            # Issue a nonzero third-joint command in both versions of the changed plant.
            twin.ctrl[:6]=env.data.qpos[:6]
            twin.ctrl[2]+=.02
            env.data.ctrl[:]=twin.ctrl
            mujoco.mj_step(compiled,twin,nstep=20)
            mujoco.mj_step(env.model,env.data,nstep=20)
            res["compiled_vs_runtime_max_joint_rad"]=float(np.max(np.abs(env.data.qpos[:6]-twin.qpos[:6])))
            mujoco.mj_forward(compiled,twin)
            mujoco.mj_forward(env.model,env.data)
            tip_error=float(np.linalg.norm(env.data.site_xpos[env.site]-twin.site_xpos[env.site]))
            res["compiled_vs_runtime_tip_m"]=tip_error
            # Compare the physically scored quantity to one micron (500x below sensor SD).
            assert tip_error<1e-6,(case["family"],tip_error)
            checks.append(res)
    exp.save(exp.ROOT/"implementation_checks.json",checks)
    print("Verified changed-model compilation on",len(checks),"families",flush=True)


if __name__=="__main__":
    verify()
