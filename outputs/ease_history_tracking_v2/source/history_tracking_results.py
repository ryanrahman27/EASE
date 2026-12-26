"""Verify E224 trajectories, summarize paired effects and render measured replays."""
from pathlib import Path

import cv2
import mujoco
import numpy as np

from . import history_tracking as study

ROOT = study.ROOT
read,save = study.front.read,study.front.save
LABELS = dict(learned="Learned history",reuse="Eight-command rule",E120="E120, calibration only",
              online_E120="E120, online",ridge="Ridge from scratch",prototype="Retrieved prototype",
              constant="Fixed blend",exact="Exact Jacobian (privileged)")


def summarize():
    study.verify()
    cases=[c for c in read(ROOT/"cases.json") if c["split"]=="held"]
    rows=[]
    methods=list(LABELS)
    constant=read(ROOT/"transform.json")["constant"]
    for case in cases:
        for pose in range(3):
            seed=case["seed"]*10+pose
            with np.load(ROOT/"held"/f"{seed}.npz") as v:
                assert list(v["methods"])==methods and str(v["family"])==case["family"]
                target=v["target"]
                base=v["calibration_xyz"]
                np.testing.assert_allclose(float(v["travel_mm"]),1000*np.linalg.norm(np.diff(base,axis=0),axis=1).sum())
                stationary=float(1000*np.sqrt(np.mean(np.sum((target-base[-1])**2,axis=1))))
                metrics={}
                for j,m in enumerate(methods):
                    xyz=v["xyz_"+m]
                    np.testing.assert_array_equal(xyz[0],base[-1])
                    dist=1000*np.linalg.norm(xyz[1:]-target,axis=1)
                    np.testing.assert_allclose(np.sqrt(np.mean(dist**2)),v["costs"][j],atol=1e-10)
                    metrics[m]=dict(rmse=float(v["costs"][j]),peak=float(dist.max()),end=float(dist[-1]))
                verify_anchor="ridge" if v["mismatch"]>study.shift.CUTOFF else "prototype"
                np.testing.assert_array_equal(v["xyz_reuse"],v["xyz_"+verify_anchor])
                if int(v["choice"])==constant:
                    np.testing.assert_array_equal(v["xyz_learned"],v["xyz_constant"])
                rows.append(dict(seed=seed,body=case["seed"],family=case["family"],pose=pose,
                    travel_mm=float(v["travel_mm"]),hash=str(v["calibration_hash"]),choice=int(v["choice"]),
                    reuse_choice=verify_anchor,path_length_mm=float(1000*np.linalg.norm(np.diff(np.vstack((base[-1],target)),axis=0),axis=1).sum()),
                    stationary_mm=stationary,metrics=metrics))
    families=read(ROOT/"protocol.json")["groups"]["held"]
    assert len(rows)==144 and len({r["hash"] for r in rows})==144 and len(families)==12
    def means(group):
        return {m:float(np.mean([r["metrics"][m]["rmse"] for r in group])) for m in methods}
    by_family={f:means([r for r in rows if r["family"]==f]) for f in families}
    by_pose=[means([r for r in rows if r["pose"]==i]) for i in range(3)]
    by_body={str(c["seed"]):means([r for r in rows if r["body"]==c["seed"]]) for c in cases}
    draws=np.random.default_rng(224).integers(len(families),size=(20000,len(families)))
    agg=means(rows)
    effects={}
    for m in methods[1:]:
        diff=np.array([by_family[f][m]-by_family[f]["learned"] for f in families])
        lo,hi=np.percentile(diff[draws].mean(axis=1),[2.5,97.5])
        effects[m]=dict(gain_mm=diff.mean(),percent=100*diff.mean()/agg[m],ci=[lo,hi],
                        families_improved=int((diff>0).sum()),passed=bool(lo>0 and diff.mean()>=.1 and diff.mean()>=.1*agg[m]))
    travel=np.array([r["travel_mm"] for r in rows])
    passes={m:sum(r["metrics"][m]["rmse"]<=5 for r in rows) for m in methods}
    result=dict(mean_mm=agg,passes=passes,effects=effects,by_family=by_family,by_pose=by_pose,by_body=by_body,
                travel_mm=dict(mean=travel.mean(),min=travel.min(),max=travel.max()),constant=float(study.WEIGHTS[constant]),
                rule_rejections=sum(r["reuse_choice"]=="ridge" for r in rows),
                learned_weight_counts=np.bincount([r["choice"] for r in rows],minlength=5).tolist(),
                mean_path_length_mm=np.mean([r["path_length_mm"] for r in rows]),
                stationary_rmse_mm=np.mean([r["stationary_mm"] for r in rows]))
    save(ROOT/"per_episode.json",rows)
    save(ROOT/"results.json",result)
    primary=effects["reuse"]
    lines=["# E224 · Closed-loop tracking on held-out arm families","",
           f"Across 12 held-out joint-axis families, the history model averaged {agg['learned']:.2f} mm tracking RMSE and the fixed eight-command reuse rule averaged {agg['reuse']:.2f} mm. Comparator minus learned was {primary['gain_mm']:+.2f} mm (paired family-bootstrap 95% interval {primary['ci'][0]:+.2f} to {primary['ci'][1]:+.2f}). The prespecified engineering superiority criterion {'passed' if primary['passed'] else 'was not met'}.",
           "", "## What was tested","",
           "Each of 48 six-joint simulated arms tracked from three initial joint poses. Each episode followed a 2.4-second reachable moving Cartesian target at 25 Hz. The fixture uses gravity compensation and disables robot collisions for free-space tracking. All estimators shared the same damped inverse and live noisy XYZ feedback. The target generator used simulated forward kinematics offline. Only the current XYZ target was available to the servo. Noise SD was 0.5 mm per Cartesian coordinate. The exact-Jacobian comparator alone used privileged kinematics to choose actions.",
           "", f"Every branch replayed the same eight executed calibration commands from a reset and verified identical joint and XYZ histories, final simulator state, actuator settings and warm start. Mean cumulative gripper travel between command endpoints was {travel.mean():.2f} mm (range {travel.min():.2f}–{travel.max():.2f}); pairing was exact within every episode. The moving target traveled {result['mean_path_length_mm']:.1f} mm on average. Holding the gripper fixed at its initial position would yield {result['stationary_rmse_mm']:.2f} mm mean tracking error.",
           "", "The learner is a three-seed ensemble of two-hidden-layer MLPs. It reads the initial joint pose, eight measured joint and tool increments, and diagnostics computed from those measurements and the existing motion-map library. It scores five mixtures of the retrieved map and a fresh ridge fit. Supervision came from executing each candidate in closed loop on 240 calibration histories from 20 fitting families (1,200 fitting trajectories). All 12 test axis sequences were disjoint from the training sequences and the archived catalogs checked at protocol lock. Test arms were new draws around existing link-parameter templates, all with six joints and first two axes Z,Y.",
           "", "The primary comparison isolates the estimate chosen after calibration. Both the learned model and the reuse rule hold that map fixed during tracking. The calibration-only E120 condition uses the frozen reference ensemble. Online E120 refreshes it after measured tracking transitions using the latest 32 observations and the same command budget. Both E120 conditions use the shared tracking servo.",
           "", "| Estimator | Mean RMSE (mm) | Episodes at or below 5 mm, out of 144 |","|---|---:|---:|"]
    lines.extend(f"| {LABELS[m]} | {agg[m]:.3f} | {passes[m]} |" for m in methods)
    lines.extend(["", "## Where the difference came from","",
        f"The reuse rule chose the from-scratch estimate on {result['rule_rejections']}/144 histories. Numbers of learned choices at prototype weights 0, 0.25, 0.50, 0.75 and 1 were {result['learned_weight_counts']}. The best constant weight on fitting rollouts was {result['constant']:g}. The learned selector improved on that fixed blend by {effects['constant']['gain_mm']:+.2f} mm (paired interval {effects['constant']['ci'][0]:+.2f} to {effects['constant']['ci'][1]:+.2f}).",
        "", "| Family | Learned (mm) | Reuse rule (mm) | Online E120 (mm) |","|---|---:|---:|---:|"])
    lines.extend(f"| {f} | {v['learned']:.2f} | {v['reuse']:.2f} | {v['online_E120']:.2f} |" for f,v in by_family.items())
    lines.extend(["","| Starting pose | Learned (mm) | Reuse rule (mm) | Online E120 (mm) |","|---|---:|---:|---:|"])
    lines.extend(f"| {i} | {v['learned']:.2f} | {v['reuse']:.2f} | {v['online_E120']:.2f} |" for i,v in enumerate(by_pose))
    lines.extend(["","Inference resamples 12 entire test families with replacement, retaining four bodies and all three poses within each family. The threshold for a positive result required a lower 2.5th percentile above zero and mean improvement of both 0.10 mm and 10%. Each pose uses its own locked calibration and trajectory seed. Pose differences therefore describe operating conditions rather than an isolated causal effect of posture. The study measures simulated free-space tracking, without a grasp or contact phase.",
        "", "A preliminary training-only setup run exposed gravity compensation flags that MuJoCo had ignored. The corrected fixture compiles gravity compensation into the XML and checks gravity force balance at reset. The corrected run used native Windows Python and the unchanged family split. No preliminary held outcomes were generated.",
        "", "[Locked protocol](protocol.json) · [Cases and poses](cases.json) · [Per-episode metrics](per_episode.json) · [Results by family, body and pose](results.json) · [Replays](videos/index.html)"])
    if (ROOT/"ablation.json").exists() and (ROOT/"continuation.json").exists():
        checks=read(ROOT/"ablation.json")["metrics"]
        online=read(ROOT/"continuation.json")
        online_mm=online["mean_mm"]
        ordered={r["seed"]:r for r in online["per_episode"]}
        delta=np.array([np.mean([ordered[r["seed"]]["scores"]["ridge"]-r["metrics"]["online_E120"]["rmse"]
                                 for r in rows if r["family"]==f]) for f in families])
        ci=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
        save(ROOT/"online_comparison.json",dict(direction="online ridge minus online E120",mean_mm=delta.mean(),ci=ci.tolist(),
             relative_percent=100*delta.mean()/online_mm["ridge"]))
        lo,hi=online["interval_mm"]
        swap=checks["other_body"]
        lines.extend(["", "## Does conditioning on this arm's history help?", "",
            f"The learned selector reached {agg['learned']:.2f} mm. A constant 25% prototype blend selected entirely on training reached {agg['constant']:.2f} mm, and a single threshold fitted on training residuals reached {checks['mismatch_only']['mm']:.2f} mm. Replacing the learned weight with the weight selected for another body from the same family and pose index gave {swap['mm']:.2f} mm, averaging all three alternatives. The own-history gain of {swap['gain_of_learned_mm']:.2f} mm had a family-bootstrap interval of [{swap['interval_mm'][0]:.2f}, {swap['interval_mm'][1]:.2f}]. These comparisons leave a history-specific benefit unresolved. Even selecting each episode’s best fixed mixture using its complete outcomes yielded {checks['hindsight_min']['mm']:.2f} mm. [History ablations and all five branch outcomes](ablation.json)",
            "", "## What changes when the estimator keeps updating?", "",
            f"In a secondary matched replay both initializers received the same regularized local linear update from up to 32 recent tracking transitions. Their first actions reproduced the original calibration-only branches. The learned initializer reached {online_mm['learned']:.2f} mm and the reuse initializer reached {online_mm['reuse']:.2f} mm. The paired difference was {online['gain_mm']:+.2f} mm [{lo:+.2f}, {hi:+.2f}]. Online ridge initialized from scratch reached {online_mm['ridge']:.2f} mm. Online E120 reached {agg['online_E120']:.2f} mm, {delta.mean():.2f} mm lower than online ridge (paired family interval [{ci[0]:.2f}, {ci[1]:.2f}]). This secondary comparison uses different online estimators with the same interaction budget. The much larger effect is allowing new measurements to update the motion map. [Continuation trials](continuation.json) · [Online baseline comparison](online_comparison.json)",
            "", "The fixed-map errors were strongly skewed. Median episode RMSE was "
            f"{np.median([r['metrics']['learned']['rmse'] for r in rows]):.2f} mm for the learned selector and {np.median([r['metrics']['reuse']['rmse'] for r in rows]):.2f} mm for the reuse rule. Large tracking failures contributed to the higher arithmetic means. The frozen eight-command rule is a weak baseline for continued tracking in this regime."])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(result["mean_mm"],primary,result["passes"],flush=True)
    return rows


def render(row, case, label, path, continuation=False):
    with np.load(ROOT/"held"/f"{row['seed']}.npz") as v:
        data={key:v[key] for key in v.files}
    env=study.environment(case)
    renderer=mujoco.Renderer(env.model,height=234,width=320)
    camera=mujoco.MjvCamera()
    camera.lookat[:]=.52*data["calibration_xyz"][-1]+.48*env.model.body_pos[env.model.body("link0").id]
    camera.distance=1.47
    camera.azimuth,camera.elevation=130,-20
    methods=["learned","reuse","online_E120"]
    scores={m:row["metrics"][m]["rmse"] for m in methods}
    labels=LABELS.copy()
    if continuation:
        with np.load(ROOT/"continuation"/f"{row['seed']}.npz") as v:
            for m in ("learned","reuse"):
                for prefix in ("qpos_","xyz_"):
                    key=prefix+m
                    data[key]=np.concatenate((data[key][:1],v[key]))
                scores[m]=float(1000*np.sqrt(np.mean(np.sum((data["xyz_"+m][1:]-data["target"])**2,axis=1))))
        labels.update(learned="Learned + online fit",reuse="Reuse rule + online fit")
    target=data["target"]
    center=target.mean(axis=0)
    axes=np.linalg.svd(target-center,full_matrices=False)[2][:2].T
    curves={m:(data["xyz_"+m]-center)@axes for m in methods}
    path2=(target-center)@axes
    extent=np.max(np.abs(np.concatenate([path2,*curves.values()])),axis=0)
    scale=min(135/max(extent[0],.001),41/max(extent[1],.001))
    def plotpoints(a,left):
        return np.int32(np.round(a*np.array([scale,-scale])+[left+160,373]))
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"VP80"),15,(1008,448))
    assert writer.isOpened()
    count=0
    try:
        for step in range(-8,study.STEPS+1):
            frame=np.full((448,1008,3),(31,26,22),np.uint8)
            def text(s,x,y,size=.48,color=(230,236,239)):
                cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            text(f"{row['family']}   /   starting pose {row['pose']+1}   /   {label}",12,24,.65)
            if step<=0:
                text(f"Shared calibration  {8+step} / 8",12,48)
            else:
                text(f"Tracking   {step*.04:.2f} s    |    amber: target    cyan: measured tool",12,48)
            for j,m in enumerate(methods):
                left=8+332*j
                cal=step<=0
                state=data["calibration_qpos"][8+step] if cal else data["qpos_"+m][step]
                expected=data["calibration_xyz"][8+step] if cal else data["xyz_"+m][step]
                env.data.qpos[:]=state
                mujoco.mj_forward(env.model,env.data)
                np.testing.assert_allclose(env.data.site_xpos[env.site],expected,atol=1e-10)
                renderer.update_scene(env.data,camera)
                scene=renderer.scene
                for pos,color,radius in [(expected,[.11,.90,.99,1],.009)]+([] if cal else [(target[step-1],[1,.55,.1,.65],.013)]):
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius]*3),np.ascontiguousarray(pos),np.eye(3).ravel(),np.array(color,np.float32))
                    scene.ngeom+=1
                frame[81:315,left:left+320]=renderer.render()[:,:,::-1]
                text(labels[m],left,72,.57)
                cv2.polylines(frame,[plotpoints(path2,left)],False,(53,151,233),1,cv2.LINE_AA)
                if step>0:
                    trail=plotpoints(curves[m][:step+1],left)
                    cv2.polylines(frame,[trail],False,(225,213,75),2,cv2.LINE_AA)
                    cv2.circle(frame,tuple(trail[-1]),3,(225,213,75),-1)
                text(f"Episode RMSE  {scores[m]:.2f} mm",left,438)
            repeats=15 if step==study.STEPS else (3 if step<=0 else 1)
            for _ in range(repeats):
                writer.write(frame)
                count+=1
    finally:
        writer.release()
        renderer.close()
    decoder=cv2.VideoCapture(str(path))
    n=0
    while True:
        ok,img=decoder.read()
        if not ok:break
        assert img.shape==(448,1008,3)
        n+=1
    decoder.release()
    assert n==count
    return dict(file=path.name,label=label,episode=row["seed"],frames=n,sha256=study.front.digest(path))


def videos(rows):
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    cases={c["seed"]:c for c in read(ROOT/"cases.json")}
    ordered=sorted(rows,key=lambda r:r["metrics"]["reuse"]["rmse"]-r["metrics"]["learned"]["rmse"])
    selected=[("least favorable",ordered[0]),("median difference",ordered[(len(rows)-1)//2]),("most favorable",ordered[-1])]
    for passed,label in ((True,"learned within 5 mm"),(False,"learned above 5 mm")):
        if not any((r["metrics"]["learned"]["rmse"]<=5)==passed for _,r in selected):
            matches=[r for r in rows if (r["metrics"]["learned"]["rmse"]<=5)==passed]
            if matches:selected.append((label,matches[0]))
    clips=[render(r,cases[r["body"]],label,folder/f"tracking_{i}.webm") for i,(label,r) in enumerate(selected)]
    if (ROOT/"continuation.json").exists():
        results=sorted(read(ROOT/"continuation.json")["per_episode"],key=lambda x:x["scores"]["reuse"]-x["scores"]["learned"])
        seed=results[(len(results)-1)//2]["seed"]
        row=next(r for r in rows if r["seed"]==seed)
        clips.append(render(row,cases[row["body"]],"matched online updates",folder/"online.webm",continuation=True))
    save(folder/"manifest.json",dict(videos=clips))
    cards="".join(f'<section><h2>{c["label"].capitalize()}</h2><video controls preload="metadata" style="width:100%" src="{c["file"]}"></video></section>' for c in clips)
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>E224 closed-loop tracking</title><main style="font:17px system-ui;max-width:1040px;margin:40px auto"><h1>Tracking on unfamiliar six-joint arms</h1><p>Each column replays executed simulator states. The lower plot projects the target and measured tool path onto the same two axes for all three estimators. Examples are selected by the paired learned-versus-rule tracking difference.</p>'+cards+'</main>',encoding="utf8")


if __name__=="__main__":
    videos(summarize())
