"""Supplementary forward check with E185 round-three outcomes withheld."""
import hashlib
import json
import sys
import numpy as np
from .push_cohort import ROOT,read,save,prevention
from .descent_history_report import utility


def lock():
    out=ROOT/"forward_models.json"
    assert not out.exists()
    cutoff=read(ROOT/"round_2.json")["first"]
    train=[read(ROOT/f"case_{i}"/f"after_{k}"/"result.json") for i in range(cutoff) for k in (3,6)]
    models=[]
    for body in sorted({r["body"] for r in train}):
        for k in (3,6):
            subset=[r for r in train if r["body"]!=body and r["eligible"] and r["checkpoint"]==k]
            x=np.array([r["x"] for r in subset]);mean=x.mean(0);scale=x.std(0);scale[scale<1e-10]=1
            z=(x-mean)/scale
            y=np.array([[utility(r["switched"])-utility(r["baseline"]),int(prevention(r))] for r in subset])
            intercept=y.mean(0);coef=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-intercept))
            threshold=max(0.,float(np.quantile((z@coef+intercept)[:,1],.9)))
            models.append(dict(held_body=body,k=k,n=len(subset),positives=int(y[:,1].sum()),mean=mean.tolist(),scale=scale.tolist(),
                intercept=intercept.tolist(),coef=coef.tolist(),threshold=threshold))
    save(out,dict(cutoff=cutoff,training_hash=hashlib.sha256(json.dumps(train,sort_keys=True).encode()).hexdigest(),
                  test_round=2,models=models))


def evaluate():
    locked=read(ROOT/"forward_models.json")
    predictions=[]
    for i in range(locked["cutoff"],read(ROOT/"round_2.json")["end"]):
        case=[]
        for k in (3,6):
            r=read(ROOT/f"case_{i}"/f"after_{k}"/"result.json")
            if r["eligible"]:
                model=next(m for m in locked["models"] if (m["held_body"],m["k"])==(r["body"],k))
                pred=(np.array(r["x"])-model["mean"])/model["scale"]@np.array(model["coef"])+model["intercept"]
                r.update(gain=float(pred[0]),prevent=float(pred[1]),threshold=model["threshold"])
            case.append(r)
        predictions.append(case)
    save(ROOT/"forward_predictions.json",predictions)
    summary={"n":len(predictions),"opportunities":sum(any(prevention(r) for r in pair) for pair in predictions)}
    for gate in ("online","utility","prevention"):
        chosen=[];outcomes=[]
        for pair in predictions:
            r=next((r for r in pair if r["eligible"] and ((gate=="utility" and r["gain"]>.1) or (gate=="prevention" and r["prevent"]>r["threshold"]))),None)
            if r:chosen.append(r)
            outcomes.append(r["switched"] if r else pair[0]["baseline"])
        summary[gate]=dict(selected=len(chosen),caught=sum(map(prevention,chosen)),success=sum(o["success"] for o in outcomes),
            collision=sum(o["collision"] for o in outcomes),preserved=sum(o["success"] and o["peak_mm"]<=1 for o in outcomes))
    save(ROOT/"forward_summary.json",summary)
    print(summary)


if __name__=="__main__":lock() if sys.argv[1]=="lock" else evaluate()
