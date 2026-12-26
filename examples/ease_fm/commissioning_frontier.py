"""E220: paired low-budget commissioning on independently drawn six-joint arms."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import fresh_recovery as frozen
from .arm_pick_place import PickPlace
from .mixed_sim import Arm, AXES
from .local_history import LocalPose

ROOT=Path("outputs/ease_commissioning_frontier_v1")
BUDGETS=(4,8,16,32)
SCHEDULES=("held4","orthogonal")
NOISE=(0.,.0005)
RIDGE=(0.,1e-6,1e-5,1e-4,1e-3,.01)
SPLITS={"library":24,"development":24,"confirmation":48}
def read(p): return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    if (ROOT/"lock.json").exists(): return verify()
    templates=read(frozen.ROOT/"bodies.json")
    cases=[]
    for split,count in SPLITS.items():
        for i in range(count):
            seed=2200000+1000*list(SPLITS).index(split)+i
            rng=np.random.default_rng(seed)
            template=templates[3*(i%4)+int(rng.integers(3))]
            a=template["arm"].copy()
            for k in ("lengths","masses"): a[k]=(np.array(a[k])*rng.uniform(.90,1.10,len(a[k]))).tolist()
            for k in ("strength","damping"): a[k]*=float(rng.uniform(.90,1.10))
            a.update(seed=seed,split=split)
            home=np.clip(np.array(template["ik_start"])+rng.uniform(-.08,.08,6),-2.45,2.45)
            cases.append(dict(split=split,id=i,arm=a,home=home.tolist(),seed=seed,family=a["family"]))
    assert len({tuple(c["arm"]["lengths"]) for c in cases})==len(cases)
    save(ROOT/"cases.json",cases)
    save(ROOT/"protocol.json",dict(study="E220",design="24 prototype-library bodies, 24 development bodies, 48 sealed confirmation bodies. Equal allocation to four previously used axis families, new independent geometry and home perturbations around E181 templates. Single posture per body, all candidates retained including contact. Each body is the statistical unit.",
      observations="Measured joint motion and Cartesian tool translation only for scoring. No XML, exact Jacobian, family label, query labels or future history given to estimators on target bodies. Independent query bank of twelve random joint directions and their negatives, magnitude .035 rad, each executed for 40 ms from a reset common home pose. Predict translation conditional on measured joint displacement. Diagnostic, not closed-loop task success. Same query bank across all budgets. Two calibration streams per body and schedule. Standard random targets uniform +/- .012 rad held four commands; alternative randomized orthogonal unit directions of norm .017 rad refreshed every command. Independent calibration absolute position noise sigma 0 or 0.5 mm per coordinate, differenced across adjacent samples. Joint observations and evaluation labels noise-free.",
      comparisons="Frozen E120 reference ensemble as deployed for local prediction, native recursive ridge, tuned zero-centered ridge, population-mean-centered ridge, ridge centered at the library prototype with least calibration residual, and ridge centered at E120. Tune ridge on development only for each budget/schedule/noise stratum. Compare to best non-neural method chosen on development. Library prototypes fitted to query transitions on separate library bodies only. Record travel, peak excursion and contacts; no safety or hardware claims.",
      inference="Two prespecified tests: direct E120 vs strongest development-selected non-neural comparator at 8 held4/noiseless; one exploratory condition selected on development by largest mean absolute RMSE advantage over the strongest comparator among raw E120 or E120-centered ridge x 8/16/32 x both schedules x both noise levels. Lock configuration before confirmation. Body-paired mean per-body Cartesian translation RMSE, mm, two repeats averaged. Bootstrap within fixed families, 20000 draws. Require one-sided 97.5% lower bound >0 plus mean >=0.10 mm and >=10% reduction for engineering superiority. Secondary commissioning noninferiority: selected learned estimator with 8 vs strongest analytical at 32 on standard clean schedule, tolerance 0.1 mm; label descriptive. Report all conditions including losses."))
    _,_,hashes=frozen.old.broad.setup()
    files=[ROOT/"cases.json",ROOT/"protocol.json",Path(__file__),frozen.ROOT/"axis_catalog.json",*map(Path,hashes)]
    save(ROOT/"lock.json",{str(p):digest(p) for p in files})


def verify():
    for p,h in read(ROOT/"lock.json").items(): assert digest(p)==h,p


def simulation(case,models):
    home=np.array(case["home"]);seed=case["seed"]
    env=PickPlace(Arm(**case["arm"]),[.35,0.],[.35,.06])
    rng=np.random.default_rng([seed,90])
    dirs=rng.normal(size=(12,6));dirs*=.035/np.linalg.norm(dirs,axis=1)[:,None]
    qx=[];qy=[];qb=[]
    for v in dirs:
        for sign in (1,-1):
            a=env.reset(home); b,_,info=env.step(sign*v,0.)
            qx.append(b["q"]-a["q"]);qy.append(b["position"]-a["position"]);qb.append(bool(info["bad"]))
    qx=np.array(qx);qy=np.array(qy)
    if case["split"]=="library":
        return dict(prototype=np.linalg.lstsq(qx,qy,rcond=None)[0],qx=qx,qy=qy,query_bad=qb)
    grams=[];crosses=[];neural=[];travel=[];excursions=[];contact=[];joint_travel=[]
    for rep in range(2):
        for schedule in SCHEDULES:
            rng=np.random.default_rng([seed,rep,11])
            offsets=[]
            if schedule=="held4":
                offsets=np.repeat(rng.uniform(-.012,.012,(8,6)),4,axis=0)
            else:
                for _ in range(6):
                    raw=rng.normal(size=(6,6));q,r=np.linalg.qr(raw)
                    offsets.extend(.017*(q*np.sign(np.diag(r))).T)
            a=env.reset(home);qs=[a["q"]];ps=[a["position"]];bad=[]
            for offset in offsets[:32]:
                a,_,info=env.step(np.clip(home+offset-a["q"],-.04,.04),0.)
                qs.append(a["q"]);ps.append(a["position"]);bad.append(bool(info["bad"]))
            qs=np.array(qs);ps=np.array(ps);dq=np.diff(qs,axis=0)
            nz=np.random.default_rng([seed,rep,30]).normal(size=ps.shape)
            for sigma in NOISE:
                dx=np.diff(ps+sigma*nz,axis=0); c=LocalPose(6,None)
                for k,(x,y) in enumerate(zip(dq,dx),1):
                    c.gram=.98*c.gram+np.outer(x,x)+2e-8*np.eye(6)
                    c.cross=.98*c.cross+np.outer(x,np.r_[y,[0.,0.,0.]])
                    if k not in BUDGETS: continue
                    js=[]
                    for model in models:
                        c.model=model;js.append(c.predict()[0][:3].T)
                    neural.append(np.mean(js,axis=0));grams.append(c.gram.copy());crosses.append(c.cross[:,:3].copy())
                    travel.append(1000*np.linalg.norm(np.diff(ps[:k+1],axis=0),axis=1).sum())
                    excursions.append(1000*np.linalg.norm(ps[:k+1]-ps[0],axis=1).max())
                    joint_travel.append(np.linalg.norm(dq[:k],axis=1).sum());contact.append(any(bad[:k]))
    return dict(qx=qx,qy=qy,query_bad=qb,gram=grams,cross=crosses,neural=neural,
                travel=travel,excursion=excursions,joint_travel=joint_travel,contact=contact)


def condition_indices():
    for rep in range(2):
        for s in SCHEDULES:
            for noise in NOISE:
                for k in BUDGETS: yield rep,f"{s}_{noise:g}_{k}"


def simulate(split):
    verify()
    if split=="confirmation":
        assert digest(ROOT/"selection.json")==read(ROOT/"selection_lock.json")["selection"]
    AXES.update(read(frozen.ROOT/"axis_catalog.json"))
    torch.set_num_threads(1)
    _,models,_=frozen.old.broad.setup()
    for case in read(ROOT/"cases.json"):
        if case["split"]!=split:continue
        p=ROOT/split/f"body_{case['id']:02d}.npz";p.parent.mkdir(exist_ok=True)
        if not p.exists():
            data=simulation(case,[models[f"reference_{j}"] for j in range(3)])
            np.savez_compressed(p,**data)
    print(split,"completed",flush=True)


def errors(split):
    lib=np.stack([np.load(f)["prototype"] for f in sorted((ROOT/"library").glob("*.npz"))])
    assert len(lib)==SPLITS["library"]
    scores={}
    for i in range(SPLITS[split]):
        with np.load(ROOT/split/f"body_{i:02d}.npz") as v:
            x,y=v["qx"],v["qy"]
            for idx,(rep,key) in enumerate(condition_indices()):
                gram,cross,j=v["gram"][idx],v["cross"][idx],v["neural"][idx]
                # Constant term in weighted calibration SSE is common to all prototypes.
                fit=np.einsum("pij,ik,pkj->p",lib,gram,lib)-2*np.einsum("pij,ij->p",lib,cross)
                options={"native":np.linalg.solve(gram,cross),"E120":j}
                for method,prior in (("zero",np.zeros((6,3))),("mean",lib.mean(axis=0)),
                                     ("prototype",lib[np.argmin(fit)]),("E120-prior",j)):
                    for lam in RIDGE[1:]:
                        options[f"{method}/{lam:g}"]=np.linalg.solve(gram+lam*np.eye(6),cross+lam*prior)
                out=scores.setdefault(key,{})
                for name,m in options.items():
                    a=out.setdefault(name,np.zeros(SPLITS[split]))
                    a[i]+=.5*1000*np.sqrt(np.mean(np.sum((x@m-y)**2,axis=1)))
    return scores


def select():
    verify()
    dev=errors("development");rules={}
    for key,opts in dev.items():
        classical=min((k for k in opts if not k.startswith("E120")),key=lambda k:opts[k].mean())
        learned=min((k for k in opts if k.startswith("E120")),key=lambda k:opts[k].mean())
        rules[key]=dict(classical=classical,learned=learned,
                        dev_gain=float((opts[classical]-opts[learned]).mean()))
    choice=max((k for k in rules if not k.endswith("_4")),key=lambda k:rules[k]["dev_gain"])
    save(ROOT/"selection.json",dict(primary="held4_0_8",selected=choice,rules=rules))
    save(ROOT/"selection_lock.json",dict(selection=digest(ROOT/"selection.json"),
        development={str(f):digest(f) for sub in ("library","development") for f in (ROOT/sub).glob("*.npz")}))
    print(choice,rules[choice],flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="prepare": prepare()
    elif stage=="select": select()
    else: simulate(stage)
