"""Replay the frozen reference ensemble with whole blocks of real motion history exchanged."""
import numpy as np
import torch

from .local_history import LocalPose
from .joint4_metric_attribution import ROOT, prev, table


def main():
    torch.set_num_threads(1)
    _,models,_=prev.study.control.old.broad.setup()
    networks=[models[f"reference_{i}"] for i in range(3)]
    logs=[prev.read(ROOT/prev.BASE/s/"descent.json") for s in prev.SIDES]
    rows=[]
    for k in (9,17,18):
        def stats(side,index):
            r=logs[side][index-1]
            assert not r["estimator_local"]
            return np.stack([r["estimator_gram"],r["estimator_cross"]])
        def block(side,start,end):
            return stats(side,end)-.98**(end-start)*stats(side,start)
        outputs=[]
        for mask in range(8):
            prefix,early,late=(0 if mask&(1<<i) else 1 for i in range(3))
            stats9=.98**8*stats(prefix,1)+block(early,1,9)
            gram,cross=.98**(k-9)*stats9+block(late,9,k)
            c=LocalPose(6,None)
            c.gram,c.cross=gram,cross
            predictions=[]
            for net in networks:
                c.model=net
                predictions.append(c.predict()[0])
            j=np.asarray(np.mean(predictions,axis=0),dtype=float)
            if mask in (0,7):
                np.testing.assert_allclose(j,logs[prefix][k-1]["estimated_jacobian"],atol=1e-7,rtol=0)
            weighted=0.
            for target,feasible,w in ((1,1,1/3),(0,1,1/6),(1,0,1/6),(0,0,1/3)):
                l=logs[feasible][k-1]
                args=[logs[target][k-1]["optimization_target"],l["bias"],l["q_before"],l["effective_distance"],l["gradient"]]
                cmd,solve,_=prev.controller.prior.project(*map(np.array,args),j.T@j+.015**2*np.eye(6))
                assert solve["solver_success"]
                weighted+=1000*w*cmd[3]
            outputs.append(weighted)
        from math import comb
        effects=[sum((outputs[s|1<<i]-v)/(3*comb(2,s.bit_count())) for s,v in enumerate(outputs)
                     if not s&(1<<i)) for i in range(3)]
        np.testing.assert_allclose(sum(effects),outputs[-1]-outputs[0],atol=1e-8)
        rows.append(dict(command=k,through_approach_mrad=effects[0],descent_1_to_8_mrad=effects[1],
                         descent_9_to_previous_mrad=effects[2],total_metric_mrad=outputs[-1]-outputs[0],
                         **{f"mask_{i}":v for i,v in enumerate(outputs)}))
    table("history_block_swaps.csv",rows)


if __name__=="__main__":
    main()
