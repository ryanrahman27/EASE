"""E207. Reproduce the E204 events and cross the two issued commands for one step."""
import csv
import hashlib
import json
from math import comb
from pathlib import Path

import mujoco
import numpy as np

from .descent_motion_videos import PAIRS, ROOT, cohort
from .grasp_divergence_analysis import first_event, from_trace


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Track:
    def __init__(self, endpoint, xy, hashes):
        folder, stem = Path(endpoint["folder"]), endpoint["stem"]
        def file(subdir, ext):
            path = folder / subdir / (stem + ext)
            hashes[path.as_posix()] = sha(path)
            return path
        self.t = read(file("trials", ".json"))
        self.a = read(file("actions", ".json"))
        with np.load(file("states", ".npz")) as f:
            self.states = f["states"]
        self.model = mujoco.MjModel.from_xml_path(str(file("states", ".xml")))
        self.site = self.model.site("grasp_center").id
        self.xy = np.array(xy)
        self.desc = [i for i, v in enumerate(self.t["trace"]) if v["phase"] == "descend"]
        assert self.t["method"] == "e120_ensemble" and self.t["mode"] == "frozen_bias"
        assert self.t["dof"] == 6 and self.model.opt.timestep == .002
        assert self.t["grasped"] == endpoint["grasped"] and self.t["success"] == endpoint["success"]
        assert len(self.states) == len(self.a) == len(self.t["trace"])
        assert all(self.a[i]["phase"] == "descend" for i in self.desc)
        np.testing.assert_allclose(self.states[np.array(self.desc)-1, :6],
                                   [self.a[i]["q_before"] for i in self.desc], atol=1e-10, rtol=0)
        np.testing.assert_allclose([self.t["trace"][i-1]["position"] for i in self.desc],
                                   [self.a[i]["position_before"] for i in self.desc], atol=1e-10, rtol=0)

    def signals(self, position, axis):
        return np.array([1000*np.linalg.norm(position[:2]-self.xy),
                         1000*abs(position[2]-.24), axis])

    def measure(self, i):
        a = self.a[i]
        entry, prev = self.t["trace"][i], self.t["trace"][i-1]
        pos, pre = np.array(entry["position"]), np.array(a["position_before"])
        return dict(cmd=np.array(a["executed_command"]), nominal=np.array(a["nominal_action"]),
                    dq=self.states[i,:6]-a["q_before"], dp=1000*(pos-pre),
                    pos=1000*pos, pre=1000*pre, pads=entry["pads"],
                    pre_error=self.signals(pre, prev["rotation_error"]),
                    post_error=self.signals(pos, entry["rotation_error"]))

    def simulate(self, i, command):
        m = self.model
        d = mujoco.MjData(m)
        state = self.states[i-1]
        d.qpos[:], d.qvel[:] = state[:m.nq], state[m.nq:]
        mujoco.mj_forward(m, d)
        pre = d.site_xpos[self.site].copy()
        def error():
            axis = np.linalg.norm(np.array([0,0,1])-d.site_xmat[self.site].reshape(3,3)[:,2])
            return self.signals(d.site_xpos[self.site], axis)
        before = error()
        target = np.clip(d.qpos[:6]+np.clip(command,-.04,.04),-2.5,2.5)
        applied = target-d.qpos[:6]
        d.ctrl[:6], d.ctrl[6:] = target, 0.
        mujoco.mj_step(m, d, nstep=20)
        mujoco.mj_forward(m, d)
        return dict(dp=1000*(d.site_xpos[self.site]-pre), dq=d.qpos[:6]-state[:6],
                    change=error()-before, clip=np.linalg.norm(applied-command)*1000)


def fields(row, prefix, values, axes):
    row.update({prefix+"_"+str(k): float(v) for k,v in zip(axes, values)})


def compare(tracks, indices, meta):
    actual = [t.measure(i) for t,i in zip(tracks, indices)]
    runs = [[t.simulate(i, a["cmd"]) for a in actual] for t,i in zip(tracks, indices)]
    native = [runs[0][0],runs[1][1]]
    row = dict(meta)
    for side,t,i,a,n in zip(("f","g"),tracks,indices,actual,native):
        row[side+"_descent_command"] = t.desc.index(i)+1
        row[side+"_global_command"] = i+1
        row[side+"_pad_count"] = a["pads"]
        for key in ("cmd","dq","nominal"):
            fields(row,side+"_"+key+"_mrad",1000*a[key],range(1,7))
        for key in ("dp","pos","pre"):
            fields(row,side+"_"+key+"_mm",a[key],"xyz")
        for key in ("pre_error","post_error"):
            fields(row,side+"_"+key,a[key],("xy_mm","height_mm","axis"))
        row[side+"_native_error_mm"] = float(np.linalg.norm(n["dp"]-a["dp"]))
        row[side+"_native_error_mrad"] = float(1000*np.linalg.norm(n["dq"]-a["dq"]))
        row[side+"_native_axis_error"] = float(abs((a["post_error"]-a["pre_error"]-n["change"])[2]))
        row[side+"_command_error_mrad"] = float(1000*np.linalg.norm(a["cmd"]-a["dq"]))
    for key,axes in (("dp","xyz"),("change",("xy_mm","height_mm","axis"))):
        ff,fg = (r[key] for r in runs[0])
        gf,gg = (r[key] for r in runs[1])
        cmd, state = ((ff-fg)+(gf-gg))/2, ((ff-gf)+(fg-gg))/2
        np.testing.assert_allclose(cmd+state,ff-gg,atol=1e-10)
        for name,values in (("failed_state_grasp_cmd",fg),("grasp_state_failed_cmd",gf),
                            ("command_component",cmd),("state_component",state)):
            fields(row,name+"_"+key,values,axes)
        if key=="dp":
            row["command_component_norm_mm"] = float(np.linalg.norm(cmd))
            row["state_component_norm_mm"] = float(np.linalg.norm(state))
    row["cmd_difference_mrad"] = float(1000*np.linalg.norm(actual[0]["cmd"]-actual[1]["cmd"]))
    row["measured_joint_difference_mrad"] = float(1000*np.linalg.norm(actual[0]["dq"]-actual[1]["dq"]))
    row["crossed_target_clipping_mrad"] = float(max(runs[0][1]["clip"],runs[1][0]["clip"]))
    row["gripper_motion_difference_mm"] = float(np.linalg.norm(actual[0]["dp"]-actual[1]["dp"]))
    return row


def attribute_joints(tracks, indices, meta):
    """Average each joint's marginal effect over the six-joint replacement orders."""
    commands = [np.asarray(t.a[i]["executed_command"]) for t,i in zip(tracks,indices)]
    results = []
    for t,i,side in zip(tracks,indices,("failed","grasp")):
        values = []
        for subset in range(64):
            donor = [bool(subset & (1 << j)) for j in range(6)]
            sim = t.simulate(i,np.where(donor,commands[0],commands[1]))
            values.append(np.r_[sim["dp"],sim["change"]])
        parts = []
        for j in range(6):
            bit = 1 << j
            part = sum((values[s|bit]-v)/(6*comb(5,s.bit_count()))
                       for s,v in enumerate(values) if not s & bit)
            parts.append(part)
            row = dict(panel=meta["panel"],case=meta["case"],arm=meta["arm"],recipient=side,joint=j+1)
            fields(row,"joint_effect",part,("x_mm","y_mm","z_mm","xy_error_mm","height_error_mm","axis_error"))
            results.append(row)
        np.testing.assert_allclose(np.sum(parts,axis=0),values[-1]-values[0],atol=1e-10)
    return results


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    hashes = {PAIRS.as_posix(): sha(PAIRS)}
    assert sha(PAIRS) == read(PAIRS.parent/"result_hashes.json")[PAIRS.name]
    rows, events, joints = [], [], []
    for p in cohort():
        tracks = [Track(p[k],p[near]["xy_m"],hashes) for k,near in
                  (("failed_endpoint","near_failure"),("grasp_endpoint","near_grasp"))]
        f,g = tracks
        assert p["same_measured_calibration"]
        for key in ("body","calibration","initial_estimator"):
            assert f.t[key] == g.t[key]
        e = first_event(*(from_trace(t.t,dict(xy=t.xy)) for t in tracks))
        assert e == p["first"]
        end = (e["fail_command"]-1,e["control_command"]-1)
        commands = list(zip(f.desc,g.desc))
        if end in commands:
            commands = commands[:commands.index(end)+1]
        else:
            assert e["alignment"] == "phase endpoints"
            commands.append(end)
        for indices in commands:
            event = indices == end
            meta = dict(panel=p["panel"],case=p["failure"],arm=p["arm"],event=event,
                        alignment=e["alignment"],signals="+".join(e["signals"]),
                        placement_distance_mm=p["final_mm"],grasp_side_placed=g.t["success"])
            row = compare(tracks, indices, meta)
            rows.append(row)
            if event:
                events.append(row)
                joints.extend(attribute_joints(tracks,indices,meta))
                print(p["panel"],p["failure"],"event verified",flush=True)
    table(ROOT/"descent_steps.csv",rows)
    table(ROOT/"first_divergences.csv",events)
    table(ROOT/"joint_contributions.csv",joints)
    save(ROOT/"input_hashes.json",hashes)
    save(ROOT/"protocol.json",dict(source=PAIRS.as_posix(),source_sha256=sha(PAIRS),
         inclusion="All 23 E204 fixed-calibration brackets whose first event is in descent. Case 100 first.",
         outcome="No-grasp versus grasp endpoint. Full placement is recorded separately.",
         baseline="Archived E120 frozen-bias trajectories with original bounded recovery and protections.",
         step_ms=40,physics_substeps=20,aperture=0,mujoco=mujoco.__version__,
         native_tolerance_mm=.05,native_tolerance_mrad=.1,native_axis_tolerance=.0001,
         intervention="One 40 ms step from each recipient's saved qpos and qvel using each side's issued joint offset, with original actuator target limits. No policy retraining or multi-step switch.",
         coverage="All simultaneous phase-matched descent commands through first event, plus both final descent commands separately when E204 used unequal phase endpoints.",
         difference="No-grasp minus grasp. Components average the two orders of exchanging command and state (including scene)."))
    assert len(events)==23
    for side in ("f","g"):
        for error,tol in (("native_error_mm",.05),("native_error_mrad",.1),("native_axis_error",.0001)):
            assert max(r[side+"_"+error] for r in rows) <= tol, (side,error)


if __name__ == "__main__":
    main()
