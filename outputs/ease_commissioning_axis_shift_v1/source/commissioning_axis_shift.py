"""E223: matched arm pairs with one altered joint axis under noisy calibration."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

from . import commissioning_frontier as front
from . import commissioning_noise as noise

ROOT = Path("outputs/ease_commissioning_axis_shift_v1")
CUTOFF = 42.98


def lock():
    if (ROOT/"lock.json").exists():
        return
    source = front.read(front.frozen.ROOT/"bodies.json")
    axes = front.read(front.frozen.ROOT/"axis_catalog.json")
    pairs = []
    new_axes = {}
    for i in range(48):
        seed = 2230000+i
        rng = np.random.default_rng(seed)
        template = source[3*(i%4)+int(rng.integers(3))]
        arm = template["arm"].copy()
        for key in ("masses","lengths"):
            arm[key]=(np.array(arm[key])*rng.uniform(.9,1.1,6)).tolist()
        for key in ("strength","damping"):
            arm[key]*=float(rng.uniform(.9,1.1))
        arm.update(seed=seed, split="confirmation")
        layout = axes[arm["family"]].copy()
        layout[2] = "0 0 1"
        assert layout not in axes.values()
        new_axes["shift_"+arm["family"]]=layout
        home = np.clip(np.array(template["ik_start"])+rng.uniform(-.08,.08,6),-2.45,2.45)
        pairs.append(dict(id=i,seed=seed,arm=arm,home=home.tolist(),family=arm["family"]))
    assert len({tuple(v) for v in new_axes.values()}) == 4
    front.save(ROOT/"pairs.json",pairs)
    front.save(ROOT/"axes.json",new_axes)
    front.save(ROOT/"lock.json",dict(source=front.digest(__file__), pairs=front.digest(ROOT/"pairs.json"),
        axes=front.digest(ROOT/"axes.json"), base=front.digest(noise.ROOT/"lock.json"),
        protocol="48 new paired designs from four familiar families. Each is evaluated with original axes and again with joint 3 changed to local Z. All other body parameters, home, sensor noise, directions and target inputs paired across layouts. Four altered layouts absent from E181 axis catalog and E220 library. Eight standard commands, 0.5 mm noise, same E222 parameters, no tuning. Compare E120 to native, absolute-position ridge and absolute-position prototype. Also test a fixed fallback if the best library prototype leaves more than 42.98 normalized squared residual on nine absolute XYZ observations centered by their mean (nominal chi-square 99th percentile, 24 df, heuristic). Fallback to E120 or absolute-position ridge. For the ridge fallback to advance require >=0.10 mm and >=10% gain over both fixed parents and positive lower 2.5th percentile on equally weighted twin pairs. Report original and shifted layouts separately, adverse contacts retained, conditional single-posture simulation inference."))


def evaluate(c, bank, models):
    home = np.array(c["home"])
    env = front.PickPlace(front.Arm(**c["arm"]),[.35,0.],[.35,.06])
    x,y,_ = noise.queries(env,home,c["seed"])
    selected = front.read(noise.ROOT/"lock.json")["rules"]
    rows = []
    for rep in range(2):
        q,p,z,_ = noise.eight(env,home,c["seed"],rep)
        obs=p+.0005*z
        methods=noise.methods(q,obs,bank,models)
        fitted = np.einsum("ti,pij->ptj", q-q.mean(axis=0), bank)
        mismatch = np.min(np.sum((fitted-(obs-obs.mean(axis=0)))**2,axis=(1,2)))/.0005**2
        abstain = bool(mismatch>CUTOFF)
        choices = dict(E120=methods["E120"],native=methods["native"],
                       ridge=methods[selected["position/zero"]],prototype=methods[selected["position/prototype"]])
        choices["ridge_fallback"] = choices["ridge" if abstain else "prototype"]
        choices["E120_fallback"] = choices["E120" if abstain else "prototype"]
        rows.append(dict(mm={name:float(1000*np.sqrt(np.mean(np.sum((x@j-y)**2,axis=1))))
                             for name,j in choices.items()},
                         abstained=abstain,calibration_contact=bool(env.bad),mismatch=mismatch))
    return rows


def run():
    front.verify()
    spec=front.read(ROOT/"lock.json")
    for key,path in (("source",__file__),("pairs",ROOT/"pairs.json"),("axes",ROOT/"axes.json"),
                     ("base",noise.ROOT/"lock.json")):
        assert front.digest(path)==spec[key]
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    front.AXES.update(front.read(ROOT/"axes.json"))
    torch.set_num_threads(1)
    _,models,_=front.frozen.old.broad.setup()
    bank=noise.library()
    pairs=front.read(ROOT/"pairs.json")
    for case in pairs:
        path=ROOT/"pairs"/f"body_{case['id']:02d}.json"
        if path.exists():
            continue
        result={}
        for key in ("original","shift"):
            c=copy.deepcopy(case)
            if key=="shift":
                c["arm"]["family"]="shift_"+c["family"]
            result[key]=evaluate(c,bank,[models[f"reference_{i}"] for i in range(3)])
        front.save(path,result)
    rows=[front.read(ROOT/"pairs"/f"body_{c['id']:02d}.json") for c in pairs]
    rng=np.random.default_rng(223)
    draws=np.column_stack([rng.choice(np.arange(i,48,4),(20000,12)) for i in range(4)])
    results={}
    for label, keys in (("original",["original"]),("shift",["shift"]),("both",["original","shift"])):
        by_arm=[sum((r[key] for key in keys),[]) for r in rows]
        mm={k:np.array([np.mean([s["mm"][k] for s in arm]) for arm in by_arm]) for k in by_arm[0][0]["mm"]}
        tests={}
        for cand,ref in (("ridge_fallback","prototype"),("ridge_fallback","ridge"),("E120","ridge"),("E120","native"),("E120","prototype"),("E120_fallback","ridge_fallback")):
            d=mm[ref]-mm[cand]
            lo,hi=np.percentile(d[draws].mean(axis=1),[2.5,97.5])
            tests[cand+" vs "+ref]=dict(gain_mm=d.mean(),percent=100*d.mean()/mm[ref].mean(),
                interval=[lo,hi],wins=int((d>0).sum()),passed=bool(lo>0 and d.mean()>=.1 and d.mean()>=.1*mm[ref].mean()))
        results[label]=dict(means_mm={k:v.mean() for k,v in mm.items()},comparisons=tests,
            abstentions=sum(s["abstained"] for a in by_arm for s in a),
            contact_reps=sum(s["calibration_contact"] for a in by_arm for s in a),repetitions=sum(map(len,by_arm)))
    front.save(ROOT/"results.json",results)
    print(results["shift"]["means_mm"],results["both"]["comparisons"]["ridge_fallback vs prototype"])


if __name__=="__main__":
    if sys.argv[1]=="lock": lock()
    elif sys.argv[1]=="run": run()
