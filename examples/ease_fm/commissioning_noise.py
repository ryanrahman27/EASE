"""E222: independent replication of the noisy eight-command E120 comparison."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import commissioning_frontier as front

ROOT = Path("outputs/ease_commissioning_noise_v1")
KEY = "held4_0.0005_8"


def library():
    return np.stack([np.load(p)["prototype"] for p in sorted((front.ROOT/"library").glob("*.npz"))])


def eight(env, home, seed, rep):
    rng = np.random.default_rng([seed, rep, 11])
    a = env.reset(home)
    qs, ps, states = [a["q"]], [a["position"]], [env.data.qpos.copy()]
    for offset in np.repeat(rng.uniform(-.012,.012,(2,6)),4,axis=0):
        a, _, _ = env.step(np.clip(home+offset-a["q"],-.04,.04), 0.)
        qs.append(a["q"])
        ps.append(a["position"])
        states.append(env.data.qpos.copy())
    noise = np.random.default_rng([seed,rep,30]).normal(size=(9,3))
    return np.array(qs), np.array(ps), noise, states


def methods(q, pos, bank, models):
    state = front.LocalPose(6,None)
    for x,y in zip(np.diff(q,axis=0), np.diff(pos,axis=0)):
        state.gram = .98*state.gram + np.outer(x,x) + 2e-8*np.eye(6)
        state.cross = .98*state.cross + np.outer(x,np.r_[y,0.,0.,0.])
    gram, cross = state.gram, state.cross[:,:3]
    out = {"native":np.linalg.solve(gram,cross)}
    if models:
        js = []
        for model in models:
            state.model = model
            js.append(state.predict()[0][:3].T)
        out["E120"] = np.mean(js,axis=0)
    # IID absolute position errors imply correlated adjacent differences.
    # Centering the original positions removes the unknown intercept.
    x, y = q-q.mean(axis=0), pos-pos.mean(axis=0)
    absolute_gram = x.T@x
    absolute_cross = x.T@y
    for kind, g, c in (("increment",gram,cross), ("position",absolute_gram,absolute_cross)):
        sse = np.einsum("pij,ik,pkj->p",bank,g,bank) - 2*np.einsum("pij,ij->p",bank,c)
        for prior, center in (("zero",np.zeros((6,3))), ("prototype",bank[np.argmin(sse)])):
            for lam in front.RIDGE[1:]:
                out[f"{kind}/{prior}/{lam:g}"] = np.linalg.solve(g+lam*np.eye(6),c+lam*center)
    return out


def queries(env, home, seed):
    rng = np.random.default_rng([seed,90])
    dirs = rng.normal(size=(12,6))
    dirs *= .035/np.linalg.norm(dirs,axis=1)[:,None]
    x, y, states = [], [], []
    for direction in dirs:
        for sign in (1,-1):
            a = env.reset(home)
            b, _, _ = env.step(sign*direction, 0.)
            x.append(b["q"]-a["q"])
            y.append(b["position"]-a["position"])
            states.append(env.data.qpos.copy())
    return np.array(x), np.array(y), np.array(states)


def evaluate(c, bank, models, save_replay=False):
    home = np.array(c["home"])
    env = front.PickPlace(front.Arm(**c["arm"]),[.35,0.],[.35,.06])
    x,y,states = queries(env, home, c["seed"])
    errs = defaultdict(list)
    for rep in range(2):
        q,p,noise,cal_states = eight(env,home,c["seed"],rep)
        candidates = methods(q,p+.0005*noise,bank,models)
        for name,j in candidates.items():
            residual = x@j-y
            errs[name].append(float(1000*np.sqrt(np.mean(np.sum(residual**2,axis=1)))))
        if save_replay and rep == 0:
            folder = ROOT/"replays"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f"arm_{c['id']:02d}.npz", calibration_qpos=cal_states,
                calibration_xyz=p, query_qpos=states, query_dq=x, query_dx=y,
                observed_xyz=p+.0005*noise, predicted_E120=x@candidates["E120"],
                predicted_native=x@candidates["native"])
    return {k:float(np.mean(v)) for k,v in errs.items()}


def lock():
    if (ROOT/"lock.json").exists():
        return
    front.verify()
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    dev_cases = [c for c in front.read(front.ROOT/"cases.json") if c["split"]=="development"]
    bank = library()
    scores = [evaluate(c,bank,[]) for c in dev_cases]
    old_scores = front.errors("development")[KEY]
    for name, old_name in (("native","native"),("increment/prototype/0.001","prototype/0.001")):
        np.testing.assert_allclose([row[name] for row in scores],old_scores[old_name],atol=1e-9)
    rules = {kind:min((k for k in scores[0] if k.startswith(kind)),
                      key=lambda k:np.mean([r[k] for r in scores]))
             for kind in ("increment/zero","position/zero","increment/prototype","position/prototype")}
    cases = []
    templates = front.read(front.frozen.ROOT/"bodies.json")
    for i in range(48):
        seed = 2220000+i
        rng = np.random.default_rng(seed)
        t = templates[3*(i%4)+int(rng.integers(3))]
        a=t["arm"].copy()
        for k in ("lengths","masses"):
            a[k]=(np.array(a[k])*rng.uniform(.9,1.1,6)).tolist()
        for k in ("strength","damping"):
            a[k]*=float(rng.uniform(.9,1.1))
        a.update(seed=seed,split="confirmation")
        home=np.clip(np.array(t["ik_start"])+rng.uniform(-.08,.08,6),-2.45,2.45)
        cases.append(dict(id=i,seed=seed,arm=a,home=home.tolist(),family=a["family"]))
    old_lengths = {tuple(c["arm"]["lengths"]) for c in front.read(front.ROOT/"cases.json")}
    assert len({tuple(c["arm"]["lengths"]) for c in cases}-old_lengths)==48
    front.save(ROOT/"cases.json",cases)
    front.save(ROOT/"lock.json",dict(source=front.digest(__file__),cases=front.digest(ROOT/"cases.json"),
        library_hashes={str(p):front.digest(p) for p in sorted((front.ROOT/"library").glob("*.npz"))},
        rules=rules,protocol="Fresh independent 48-arm replication of the noisy signal seen in E220. Same four axis families and 12 templates, no new axis-family claim. Exactly eight four-command-held calibration movements, two repetitions, 0.5 mm independent per-coordinate noise on absolute XYZ, 24 reset-home queries. Primary fixed E120 vs native analytical, require >=10% and >=0.10 mm reduction with lower 2.5th body-stratified bootstrap percentile >0. Specificity check against a development-tuned zero-centered absolute-position ridge without a library; require same criteria to attribute an advantage beyond analytical noise handling. Report conventional increment ridge and both prototype baselines. No held-arm parameter fitting. Illustrative replays selected by median and least favorable E120 vs native difference."))


def run():
    front.verify()
    spec=front.read(ROOT/"lock.json")
    assert front.digest(__file__)==spec["source"] and front.digest(ROOT/"cases.json")==spec["cases"]
    for p,h in spec["library_hashes"].items():
        assert front.digest(p)==h
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    torch.set_num_threads(1)
    _,models,_=front.frozen.old.broad.setup()
    bank=library()
    cases=front.read(ROOT/"cases.json")
    for c in cases:
        path=ROOT/"trials"/f"arm_{c['id']:02d}.json"
        if not path.exists():
            front.save(path,evaluate(c,bank,[models[f"reference_{i}"] for i in range(3)],True))
    rows=[front.read(ROOT/"trials"/f"arm_{c['id']:02d}.json") for c in cases]
    rng=np.random.default_rng(222)
    draws=np.column_stack([rng.choice([c["id"] for c in cases if c["family"]==family],(20000,12))
                           for family in sorted({c["family"] for c in cases})])
    e=np.array([r["E120"] for r in rows])
    results={}
    for label,name in {"native":"native",**spec["rules"]}.items():
        other=np.array([r[name] for r in rows])
        d=other-e
        lo,hi=np.percentile(d[draws].mean(axis=1),[2.5,97.5])
        results[label]=dict(method=name,mm=other.mean(),gain_mm=d.mean(),percent=100*d.mean()/other.mean(),
            interval=[lo,hi],wins=int((d>0).sum()),passed=bool(lo>0 and d.mean()>=.1 and d.mean()>=.1*other.mean()))
    front.save(ROOT/"results.json",dict(E120_mm=e.mean(),results=results))
    print(results,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock": lock()
    elif sys.argv[1]=="run": run()
