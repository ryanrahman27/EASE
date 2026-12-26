"""Verify history increments and compare the influential world-X estimate to local geometry."""
import csv
import shutil
from pathlib import Path

import numpy as np

from .joint4_metric_attribution import ROOT, prev, table


def main():
    with (ROOT/"estimates_and_motion.csv").open() as f:
        cells=list(csv.DictReader(f))
    results=[]
    errors=[]
    for side in prev.SIDES:
        logs=prev.read(ROOT/"baseline"/side/"descent.json")
        for k in range(1,19):
            records=[r for r in cells if r["side"]==side and int(r["command"])==k]
            r=logs[k-1]
            dq=np.array([float(e["measured_dq_rad"]) for e in records[:6]])
            dx=np.array([float(e["actual_step_mm"])/1000 for e in records[::6]])
            l=logs[k]
            assert l["global_command"]==r["global_command"]+1
            gram=.98*np.array(r["estimator_gram"])+np.outer(dq,dq)+2e-8*np.eye(6)
            cross=.98*np.array(r["estimator_cross"])+np.outer(dq,dx)
            for actual,pred in ((l["estimator_gram"],gram),(l["estimator_cross"],cross)):
                errors.append(float(np.max(abs(actual-pred))))
                np.testing.assert_allclose(actual,pred,atol=1e-12,rtol=0)
            if k not in (9,17,18):
                continue
            j=np.array(r["estimated_jacobian"])
            j[0]=[float(e["geometric_m_per_rad"]) for e in records[:6]]
            args=[r["optimization_target"],r["bias"],r["q_before"],r["effective_distance"],r["gradient"]]
            cmd,solve,_=prev.controller.prior.project(*map(np.array,args),j.T@j+.015**2*np.eye(6))
            assert solve["solver_success"]
            results.append(dict(side=side,command=k,native_j4_mrad=1000*r["executed_command"][3],
                                geometric_x_j4_mrad=1000*cmd[3],native_x_pred_mm=float(records[0]["predicted_step_mm"]),
                                geometric_x_pred_mm=1000*j[0]@dq,actual_x_mm=1000*dx[0]))
    table("geometric_x_reference.csv",results)
    prev.save(ROOT/"history_verification.json",dict(verified_increments=36,max_abs_error=max(errors)))
    inputs=[prev.PAIR_FILE,prev.ROOT/"projection_swaps.csv",prev.frozen.ROOT/"lock.json",
            prev.frozen.ROOT/"cases.json",Path(prev.controller.__file__),Path(prev.controller.prior.__file__)]
    for side in prev.SIDES:
        e=prev.PAIR[side]
        inputs.extend(Path(e["folder"])/sub/(e["stem"]+ext) for sub,ext in
                      (("trials",".json"),("states",".npz"),("states",".xml")))
    prev.save(ROOT/"inputs.json",{str(p):prev.frozen.digest(p) for p in inputs})
    src=ROOT/"source"
    src.mkdir(exist_ok=True)
    for name in ("joint4_motion_estimates","joint4_metric_attribution","joint4_metric_history","joint4_metric_checks","joint4_metric_media"):
        shutil.copyfile(Path(__file__).with_name(name+".py"),src/(name+".py"))
    prev.save(ROOT/"hashes.json",{p.relative_to(ROOT).as_posix():prev.frozen.digest(p) for p in ROOT.rglob("*")
                                 if p.is_file() and p.name!="hashes.json"})


if __name__=="__main__":
    main()
