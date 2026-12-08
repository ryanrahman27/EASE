"""E186. Compare the two available commands at the E185 three-step switch."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

BASE = Path("outputs/ease_push_cohort_v1")
OUT = Path("outputs/ease_candidate_action_v1")
HISTORY = ["online_rmse_mm", "analytical_rmse_mm", "model_disagreement_mm",
           "lateral_travel_mm", "downward_travel_mm", "rms_joint_travel_rad"]
STATE = ["lateral_goal_error_mm", "vertical_goal_error_mm"]
COMMAND = ["joint_gap_rad", "cosine_distance", "norm_difference_rad",
           "projection_difference_rad", "xy_advantage_online_mm", "xy_advantage_analytical_mm",
           "z_advantage_online_mm", "z_advantage_analytical_mm"]
MODELS = {"history": HISTORY, "history_state": HISTORY + STATE,
          "history_actions": HISTORY + STATE + COMMAND}


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True)
    for sub in ("rows", "source", "videos"):
        (OUT/sub).mkdir(exist_ok=True)
    source = OUT/"source"/Path(__file__).name
    protocol = {
        "experiment": "E186", "source": str(BASE), "checkpoint": 3, "models": MODELS,
        "design": "Retrospective on 384 E185 fitting placements. Same full-episode paired labels and protected commands. No retraining of E120 or recovery. Compare all six clean missed rescues with all 18 lost E120 successes.",
        "features": "Use pre-command goal and measured tool position, final proposed joint deltas and nominal deltas. Both estimated Jacobians independently predict each command on the common bias-corrected input. No future transition, true Jacobian or cube pose as a predictor. The frozen command projection itself uses privileged geometry.",
        "fit": "Same standardized ridge (penalty 10) on success(switch)-success(E120), all training-arm placements including ties. Switch if score > 0.10. Exclude every placement of the test arm. Supplementary temporal replay trains on rounds 1 and 2, tests round 3, also excluding the test arm. All outcomes already existed before this retrospective analysis.",
        "readout": "Discrimination of six clean rescues vs 18 harms (AUROC, AP); task wins/losses, collisions, new pushes and protected completions on all placements; same-arm concordance and paired arm-bootstrap ranking/success differences.",
        "frozen": {p: h for p,h in {**read(BASE/"locked.json"), **read(BASE/"protocol.json")["weights"]}.items()},
        "inputs": {str(p): digest(p) for p in [BASE/"paired.json", BASE/"cases.json", BASE/"held_body_predictions.json"]},
    }
    for path,h in protocol["frozen"].items():
        assert digest(Path(path))==h
    if (OUT/"protocol.json").exists():
        assert protocol==read(OUT/"protocol.json") and digest(source)==digest(Path(__file__))
    else:
        shutil.copy2(__file__,source)
        save(OUT/"protocol.json",protocol)


def paths(i):
    return ((BASE/"online", f"{i}_e120_ensemble_frozen_bias"),
            (BASE/f"case_{i}"/"after_3", f"{i}_after_3_frozen_bias"))


def extract(i):
    (b,bs),(a,ss)=paths(i)
    pair=read(a/"result.json")
    k=pair["switch"]
    l=read(b/"clearance"/(bs+".json"))[k]
    r=read(a/"controller.json")[k]
    for key in ("phase","goal","full_qpos_before","full_qvel_before","bias","estimator_gram","estimator_cross"):
        assert l[key]==r[key], (i,key)
    assert l["phase"]=="descend" and pair["eligible"]
    trace=read(b/"trials"/(bs+".json"))["trace"]
    gap=np.array(l["goal"])-trace[k-1]["position"]
    js=np.array([l["estimator_jacobian"], r["estimator_jacobian"]])[:,:3]
    np.testing.assert_allclose(js[1], np.linalg.solve(l["estimator_gram"],l["estimator_cross"]).T[:3],atol=1e-9)
    u,v=(np.array(z["final_action"]) for z in (l,r))
    nu,nv=(np.array(z["nominal_action"]) for z in (l,r))
    # Each estimator scores both commands; positive advantage means switching
    # is predicted to leave less endpoint error on the specified axes.
    pred=js @ (np.stack((u,v))-np.array(l["bias"])).T
    rem=gap[None,:,None]-pred
    lateral=np.linalg.norm(rem[:,:2,:],axis=1)*1000
    vertical=np.abs(rem[:,2,:])*1000
    dot=np.dot(u,v)
    norms=np.linalg.norm(u)*np.linalg.norm(v)
    cosine=1-np.clip(dot/norms,-1,1) if norms>1e-12 else float(np.linalg.norm(u-v)>1e-12)
    command=[np.linalg.norm(v-u), cosine,np.linalg.norm(v)-np.linalg.norm(u),
             np.linalg.norm(v-nv)-np.linalg.norm(u-nu), *(lateral[:,0]-lateral[:,1]), *(vertical[:,0]-vertical[:,1])]
    features=dict(zip(HISTORY+STATE+COMMAND,[*pair["x"],1000*np.linalg.norm(gap[:2]),1000*gap[2],*command]))
    row=dict(case=i,body=pair["body"],step=k,history_pre_peak_mm=pair["pre_peak_mm"],features=features,
             online_command=u.tolist(),switch_command=v.tolist(),online_nominal=nu.tolist(),switch_nominal=nv.tolist(),
             baseline=pair["baseline"],switched=pair["switched"])
    row["rescue"]=bool(not row["baseline"]["success"] and row["switched"]["success"] and not row["switched"]["collision"] and
                       pair["pre_peak_mm"]<=1e-6 and row["baseline"]["peak_mm"]>1>=row["switched"]["peak_mm"])
    row["gain"]=int(row["switched"]["success"])-int(row["baseline"]["success"])
    save(OUT/"rows"/f"{i}.json",row)
    return row


def extract_shard(shard,count):
    assert digest(OUT/"source"/Path(__file__).name)==digest(Path(__file__))
    paired=read(BASE/"paired.json")
    for c in paired[shard::count]:
        i=c["case"]
        if not (OUT/"rows"/f"{i}.json").exists():
            extract(i)


def fit(rows,scheme):
    out=[]
    models=[]
    for body in sorted({r["body"] for r in rows}):
        train=[r for r in rows if r["body"]!=body and (scheme=="arm" or r["round"]<2)]
        test=[r for r in rows if r["body"]==body and (scheme=="arm" or r["round"]==2)]
        test_scores={r["case"]:{} for r in test}
        for name,cols in MODELS.items():
            def matrix(rs):
                return np.array([[r["features"][c] for c in cols] for r in rs])
            x=matrix(train); y=np.array([r["gain"] for r in train])
            center=x.mean(0); scale=x.std(0); scale[scale<1e-10]=1
            z=(x-center)/scale
            beta=np.linalg.solve(z.T@z+10*np.eye(len(cols)),z.T@(y-y.mean()))
            score=(matrix(test)-center)/scale@beta+y.mean()
            models.append(dict(scheme=scheme,body=body,model=name,center=center.tolist(),scale=scale.tolist(),
                               beta=beta.tolist(),intercept=y.mean(),n_train=len(train)))
            for r,s in zip(test,score):
                test_scores[r["case"]][name]=float(s)
        out.extend(dict(case=r["case"],body=body,scores=test_scores[r["case"]]) for r in test)
    return sorted(out,key=lambda r:r["case"]),models


def rank(pos,neg):
    d=np.subtract.outer(pos,neg)
    return float(np.mean((d>0)+.5*(d==0))) if d.size else None


def report_scores(rows,pred):
    subset=[rows[r["case"]] for r in pred]
    out={}
    for name in ["online","always",*MODELS]:
        s=np.array([r["scores"].get(name, float(name=="always")) for r in pred])
        choose=s>.10
        finals=[r["switched"] if m else r["baseline"] for r,m in zip(subset,choose)]
        pos=np.array([r["rescue"] for r in subset])
        neg=np.array([r["gain"]<0 for r in subset])
        body=np.array([r["body"] for r in subset])
        same=[rank(s[pos&(body==b)],s[neg&(body==b)]) for b in np.unique(body[pos]) if np.any(neg&(body==b))]
        ap=0.
        for val in np.unique(s[pos]):
            ap+=np.sum(pos&(s==val))*np.sum(pos&(s>=val))/np.sum((pos|neg)&(s>=val))
        out[name]=dict(n=len(subset),switches=int(choose.sum()),success=sum(q["success"] for q in finals),
                       collisions=sum(q["collision"] for q in finals),preserved=sum(q["success"] and q["peak_mm"]<=1 for q in finals),
                       new_push=sum(r["baseline"]["peak_mm"]<=1<q["peak_mm"] for r,q in zip(subset,finals)),
                       wins=int(sum(c and r["gain"]==1 for r,c in zip(subset,choose))),
                       losses=int(np.sum(choose&neg)),rescues=int(np.sum(choose&pos)),positives=int(pos.sum()),harms=int(neg.sum()),
                       auc=rank(s[pos],s[neg]),average_precision=float(ap/pos.sum()),within_shared_arm_auc=float(np.mean(same)) if same else None,
                       shared_arms=len(same))
    return out


def evaluate():
    cases=read(BASE/"paired.json")
    rows=[read(OUT/"rows"/f"{c['case']}.json") | {"round":c["round"],"family":c["family"],"anchor":c["anchor"]} for c in cases]
    assert len(rows)==384 and sum(r["rescue"] for r in rows)==6 and sum(r["gain"]<0 for r in rows)==18
    for r,c in zip(rows,cases):
        assert r["baseline"]==c["baseline"] and r["switched"]==c["policies"]["after_3"]["outcome"]
    summary={}; models=[]
    for scheme in ("arm","later"):
        pred,folds=fit(rows,scheme)
        models.extend(folds)
        save(OUT/f"{scheme}_predictions.json",pred)
        summary[scheme]=report_scores(rows,pred)
    selected=[r for r in rows if r["rescue"] or r["gain"]<0]
    save(OUT/"contrast_cases.json",selected)
    save(OUT/"fold_models.json",models)
    save(OUT/"summary.json",summary)
    print(json.dumps(summary["arm"]))


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="prepare": prepare(); extract(144)
    elif cmd=="extract": extract_shard(int(sys.argv[2]),int(sys.argv[3]))
    elif cmd=="evaluate": evaluate()
