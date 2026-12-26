"""E211. Select the clearance metric's J5-to-X coefficient from recipient-only motion history."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import joint4_descent as prev

ROOT=Path("outputs/ease_joint5_own_history_v1")
MODES=("prediction","excitation","half")
OPTIONS=("native","analytical","half")
FIRST=9


def select(mode,native,analytical,motions,errors):
    """All samples and prediction residuals here were finalized before the current action."""
    candidates=np.array([native,analytical,.5*native])
    loss=np.mean(np.square(errors[-8:]),axis=0) if errors else np.zeros(3)
    z=np.asarray(motions[-32:])
    independent=1.
    if len(z)>=8:
        other=z[:,[0,1,2,3,5]]
        q5=z[:,4]
        coef=np.linalg.solve(other.T@other+1e-6*np.eye(5),other.T@q5)
        independent=float(np.clip(np.sum((q5-other@coef)**2)/(q5@q5+1e-12),0.,1.))
    if mode=="prediction":
        index=int(np.argmin(loss))
        return candidates[index],OPTIONS[index],independent,loss
    if mode=="excitation":
        return (.5+.5*independent)*native,"excitation",independent,loss
    return .5*native,"half",independent,loss


def factory(original,mode):
    def make():
        build=original()
        def traced(folder,targets,logs):
            arm,go,roll=build(folder,targets,logs)
            motions,errors,audit=[],[],[]
            class HistoryArm(arm):
                def step(self,action,aperture):
                    c=getattr(self,"clearance_controller",None)
                    if c is None or self.phase not in ("approach","descend"):
                        return super().step(action,aperture)
                    before=self.observe()
                    j=np.asarray(c.predict()[0],dtype=float)
                    native=float(j[0,4])
                    analytical=float(np.linalg.solve(c.gram,c.cross)[4,0])
                    # A bounded candidate limits sensitivity to poorly conditioned histories.
                    analytical=float(np.clip(analytical,native-.05,native+.05))
                    used,label,independent,loss=select(mode,native,analytical,motions,errors)
                    k=len(audit)+1 if self.phase=="descend" else 0
                    applied=False
                    selected=native
                    delta=0.
                    native_j4=None
                    project=prev.controller.prior.project
                    def modify(target,bias,q,dist,g,h):
                        nonlocal applied,selected,delta,native_j4
                        ridge=.015**2*np.eye(6)
                        np.testing.assert_array_equal(h,j.T@j+ridge)
                        cmd,solve,rhs=project(target,bias,q,dist,g,h)
                        native_j4=float(cmd[3])
                        if k<FIRST or used==native:
                            return cmd,solve,rhs
                        m=j.copy()
                        m[0,4]=used
                        choice,info,other_rhs=project(target,bias,q,dist,g,m.T@m+ridge)
                        np.testing.assert_array_equal(rhs,other_rhs)
                        applied=True
                        selected=float(used)
                        delta=float(1000*max(abs(choice-cmd)))
                        return choice,info,rhs
                    with patch.object(prev.controller.prior,"project",modify):
                        result=super().step(action,aperture)
                    after=result[0]
                    dq=after["q"]-before["q"]
                    dx=after["position"][0]-before["position"][0]
                    residual=j[0]@dq-dx
                    err=1000*(residual+(np.array([native,analytical,.5*native])-native)*dq[4])
                    row=dict(global_command=len(logs),command=k,prior_samples=len(motions),phase=self.phase,
                             native=native,analytical=analytical,proposed=float(used),chosen=label,used=selected,
                             independent_fraction=independent,past_mse=loss.tolist(),errors_mm=err.tolist(),
                             measured_dq=dq.tolist(),measured_x_mm=float(dx*1000),native_j4=native_j4,
                             eligible=logs[-1]["eligible"],changed_estimate=applied,max_delta_mrad=delta,
                             route=logs[-1]["route_active"],fallback=logs[-1]["solve"]["fallback"])
                    if k:
                        audit.append(row)
                    history.append(row)
                    motions.append(dq.copy())
                    errors.append(err)
                    return result
            history=[]
            def observe(env,home,c,**kwargs):
                result=roll(env,home,c,**kwargs)
                prev.save(folder/"history_decisions.json",history)
                return result
            return HistoryArm,go,observe
        return traced
    return make


def main(mode):
    assert mode in MODES
    with patch.object(prev,"ROOT",ROOT),patch.object(prev,"build_factory",factory):
        prev.run(mode)


if __name__=="__main__":
    main(sys.argv[1])
