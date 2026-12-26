"""E210. Swap one world-X sensitivity inside the clearance objective on the E209 pair."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .joint4_motion_estimates import ROOT as SOURCE, prev

ROOT = Path("outputs/ease_joint5_x_swap_v1")
POLICIES = ("matched","hold_last")
FIRST = 9
ENDPOINTS = prev.SIDES


def protocol():
    return dict(experiment="E210",source=SOURCE.as_posix(),pair="E198 case 100, both E204 fixed-calibration placements",
                intervention="At clearance projections from descent command 9 inclusive, replace only J[0,4] in the recipient's reference Jacobian with the opposite archived native trajectory's value at the same descent command. Rebuild H=J.T@J+0.015^2 I. The raw E120 action, remaining entries, history, bias, constraints, projection solver, recovery, probe and scoring use the recipient's frozen baseline code.",
                timing="Descent only, including active route descent. Stop applying after descent; donor is an archived unmodified episode. Closed-loop history and recovery can diverge downstream of a changed action.",
                exhaustion="Primary: return to native estimates for unmatched descent commands. For endpoints that reach unmatched commands, independently rerun holding the last donor value as a sensitivity analysis.",
                outcomes="Full task placement, bilateral grasp, lift, forbidden collision, preclose cube alignment, early descent progress, route onset and actual changes in issued commands. Both native archives are the controls. Verify exact phase-aligned state and action prefixes and the independently predicted command-9 intervention.")


def build_factory(original,mode):
    def factory():
        build=original()
        def traced(folder,targets,logs):
            arm,go,roll=build(folder,targets,logs)
            side=folder.name
            donor_side=next(s for s in ENDPOINTS if s!=side)
            donor=prev.read(SOURCE/"baseline"/donor_side/"descent.json")
            audit=[]
            class Swapped(arm):
                def step(self,action,aperture):
                    c=getattr(self,"clearance_controller",None)
                    if c is None or self.phase!="descend":
                        return super().step(action,aperture)
                    k=len(audit)+1
                    apply=k>=FIRST and (k<=len(donor) or mode=="hold_last")
                    row=dict(command=k,donor_length=len(donor),donor_command=None,applied=False,
                             native_x_j5=None,used_x_j5=None,native_projected=None,used_projected=None,
                             delta_j4_mrad=0.,max_delta_mrad=0.)
                    project=prev.controller.prior.project
                    def swapped(target,bias,q,dist,g,h):
                        j=np.asarray(c.predict()[0],dtype=np.float64)
                        ridge=.015**2*np.eye(self.n)
                        np.testing.assert_array_equal(h,j.T@j+ridge)
                        native,info,rhs=project(target,bias,q,dist,g,h)
                        n=min(k,len(donor))
                        used=j.copy()
                        if apply:
                            used[0,4]=donor[n-1]["estimator_jacobian"][0][4]
                            chosen,solve,used_rhs=project(target,bias,q,dist,g,used.T@used+ridge)
                            np.testing.assert_array_equal(rhs,used_rhs)
                        else:
                            chosen,solve=native,info
                        row.update(donor_command=n if apply else None,applied=apply,native_x_j5=float(j[0,4]),
                                   used_x_j5=float(used[0,4]),native_projected=native.tolist(),
                                   used_projected=chosen.tolist(),native_fallback=info["fallback"],
                                   used_fallback=solve["fallback"],delta_j4_mrad=1000*(chosen[3]-native[3]),
                                   max_delta_mrad=1000*np.max(abs(chosen-native)))
                        return chosen,solve,rhs
                    with patch.object(prev.controller.prior,"project",swapped):
                        result=super().step(action,aperture)
                    log=logs[-1]
                    if log["eligible"]:
                        np.testing.assert_allclose(result[1],row["used_projected"],atol=1e-10)
                    row.update(global_command=len(logs),eligible=log["eligible"],route=log["route_active"],
                               min_clearance_mm=1000*min(log["substep_min"]))
                    audit.append(row)
                    return result
            def observe(env,home,c,**kwargs):
                result=roll(env,home,c,**kwargs)
                prev.save(folder/"swap_trace.json",audit)
                return result
            return Swapped,go,observe
        return traced
    return factory


def run(mode):
    assert mode in POLICIES
    spec=protocol()
    if (ROOT/"protocol.json").is_file():
        assert prev.read(ROOT/"protocol.json")==spec
    else:
        prev.save(ROOT/"protocol.json",spec)
    sides=prev.SIDES
    if mode=="hold_last":
        counts={s:len(prev.read(SOURCE/"baseline"/s/"descent.json")) for s in sides}
        sides=tuple(s for s in sides if len(prev.read(ROOT/"matched"/s/"swap_trace.json"))>counts[next(t for t in sides if t!=s)])
        if not sides:
            return
    # E208's shared episode driver reads SIDES. The factory always identifies the opposite E209 endpoint.
    with patch.object(prev,"ROOT",ROOT),patch.object(prev,"build_factory",build_factory),patch.object(prev,"SIDES",sides):
        prev.run(mode)


if __name__=="__main__":
    run(sys.argv[1])
