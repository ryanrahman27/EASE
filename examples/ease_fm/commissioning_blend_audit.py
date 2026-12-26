"""Post hoc best constant mixture, including a family-held-out weight control."""
import copy
import numpy as np
from scipy.optimize import minimize_scalar

from . import commissioning_axis_shift as study
from . import commissioning_frontier as front
from . import commissioning_noise as noise


def run():
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    front.AXES.update(front.read(study.ROOT/"axes.json"))
    bank=noise.library()
    rules=front.read(noise.ROOT/"lock.json")["rules"]
    terms=[]
    gated=[]
    for case in front.read(study.ROOT/"pairs.json"):
        rows=front.read(study.ROOT/"pairs"/f"body_{case['id']:02d}.json")
        body=[]
        gate=[]
        for layout in ("original","shift"):
            arm=copy.deepcopy(case["arm"])
            if layout=="shift":arm["family"]="shift_"+arm["family"]
            env=front.PickPlace(front.Arm(**arm),[.35,0.],[.35,.06])
            home=np.array(case["home"])
            x,y,_=noise.queries(env,home,case["seed"])
            for rep in range(2):
                q,p,z,_=noise.eight(env,home,case["seed"],rep)
                fits=noise.methods(q,p+.0005*z,bank,[])
                base=1000*(x@fits[rules["position/zero"]]-y)
                change=1000*(x@(fits[rules["position/prototype"]]-fits[rules["position/zero"]]))
                a,b,c=[np.sum(v,axis=1).mean() for v in (change**2,2*change*base,base**2)]
                armrow=rows[layout][rep]["mm"]
                np.testing.assert_allclose([np.sqrt(c),np.sqrt(a+b+c)], [armrow["ridge"],armrow["prototype"]],atol=1e-9)
                body.append([a,b,c])
                gate.append(armrow["ridge_fallback"])
        terms.append(body)
        gated.append(np.mean(gate))
    terms=np.array(terms)
    def score(weight):
        return np.sqrt(np.maximum(0,terms[:,:,0]*weight**2+terms[:,:,1]*weight+terms[:,:,2])).mean(axis=1)
    def fit(ids):
        return float(minimize_scalar(lambda w:score(w)[ids].mean(),bounds=(0,1),method="bounded").x)
    all_ids=np.arange(len(terms))
    best=fit(all_ids)
    out=np.empty(len(terms))
    weights=[]
    for family in range(4):
        mask=all_ids%4==family
        w=fit(all_ids[~mask])
        out[mask]=score(w)[mask]
        weights.append(w)
    rng=np.random.default_rng(223)
    draws=np.column_stack([rng.choice(all_ids[i::4],(20000,12)) for i in range(4)])
    delta=out-gated
    result=dict(protocol="Post hoc constant convex mixture of prototype and ridge predictions. Weight shared across arms, repeats and both layouts. Hindsight comparator minimizes mean per-body RMSE on all archived E223 outcomes. Cross-fit weights omit both layouts of every design in the held original family. Interval conditions on fitted fold weights.",hindsight_prototype_weight=best,
        hindsight_mm=score(best).mean(),held_family_weights=weights,held_family_mm=out.mean(),
        gate_mm=np.mean(gated),gain_vs_held_family_mm=delta.mean(),
        conditional_interval_mm=np.percentile(delta[draws].mean(axis=1),[2.5,97.5]).tolist(),
        per_pair=dict(held_family=out.tolist(),hindsight=score(best).tolist(),gate=gated))
    front.save(study.ROOT/"constant_blend_audit.json",result)
    print(result["hindsight_mm"], result["held_family_mm"],result["gate_mm"],result["conditional_interval_mm"])


if __name__=="__main__":
    run()
