"""E185: generate fitting arms, collect full paired switch continuations."""
from pathlib import Path
import copy
import inspect
import sys
import shutil
import numpy as np
from . import descent_history_switch as study
from . import descent_fitting_extension as extension
from .fresh_recovery import read,save,fingerprint
from .mixed_sim import Arm, AXES
from .arm_pick_place import PickPlace,ik

ROOT=Path("outputs/ease_push_cohort_v1")
BASE=ROOT/"online"
FAMILIES=("six_amb_train_0","six_amb_train_1","axis_dev87_6_ZYXYXY","axis_dev87_6_ZYXYZY")
PER_ROUND=8
SHARDS=4


def prepare():
    ROOT.mkdir(exist_ok=False)
    (ROOT/"source").mkdir()
    for sub in ("states","trials","planning","actions","clearance"):
        (BASE/sub).mkdir(parents=True)
    spec=read(study.ROOT/"protocol.json")
    spec.update(experiment="E185",seed=1850100,body_design="Four six-joint families; four new procedural variants per family per block. Perturb individual lengths/masses and scalar strength/damping +/-15%. Screen only the common collision-free initial tool posture. All online/switch outcomes retained.",sampling="Round 0/first round of each new 16-arm block: eight space-filling XY placements per arm. Follow-up rounds: six small XY perturbations about that arm's previously observed fitting pushes (prefer demonstrated successful preventions), plus two broad placements. If no push on that arm use all eight broad. Fixed RNG per arm/round. Four rounds per block, then new arms if coverage inadequate. This enriched distribution is a fitting diagnostic. Arm exclusion in prediction includes all neighborhoods.",coverage="Exploratory minimum 24 distinct baseline push placements across >=6 bodies, and >=8 pre-motion successful prevention placements across >=4 bodies. Count placements once across the two checkpoints. These are event-coverage targets, not a power calculation.",primary="Baseline pre-close peak XY drift >1 mm, switch taken before motion (<=1e-6 mm), switched full task success, no collision, peak <=1 mm. Evaluate locked E184 paired-utility ridge/threshold with each body excluded; directly rank/prevent these events using a separately labeled ridge fitted to binary prevention targets, recommending scores above the training 90th percentile and zero. Each policy selects earliest passing checkpoint. Compare unconditional switching, baseline, paired hindsight. Report clean-entry risk and prevention AUROC/AP, false switches and task/collision costs.",weights=read(study.FIT/"protocol.json")["checkpoints"])
    save(ROOT/"protocol.json",spec)
    for p in [Path(__file__),Path(study.__file__),Path(extension.__file__),Path(study.control.__file__)]:
        shutil.copy2(p,ROOT/"source"/p.name)
    save(ROOT/"cases.json",[]);save(BASE/"records.json",[]);save(ROOT/"bodies.json",[])
    save(ROOT/"locked.json",{str(p):fingerprint(p) for p in [ROOT/"protocol.json",*(ROOT/"source").glob("*.py")]})


def data():
    return [read(p) for p in ROOT.glob("case_*/after_*/result.json")]


def prevention(r):
    return (r["eligible"] and r["pre_peak_mm"]<=1e-6 and r["baseline"]["peak_mm"]>1 and
            r["switched"]["peak_mm"]<=1 and r["switched"]["success"] and not r["switched"]["collision"])


def coverage(rows):
    pushes={r["case"]:r["body"] for r in rows if r["baseline"]["peak_mm"]>1}
    wins={r["case"]:r["body"] for r in rows if prevention(r)}
    return [len(pushes),len(set(pushes.values())),len(wins),len(set(wins.values()))]


def add_round(n):
    tasks=read(ROOT/"cases.json"); bodies=read(ROOT/"bodies.json"); manifest=read(BASE/"records.json")
    assert not (ROOT/f"round_{n}.json").exists()
    rows=data()
    assert len(rows)==2*len(tasks)
    block=n//4
    parents=read(study.FIT/"cases.json")+read("outputs/ease_direction_novelaxis_v1/cases.json")
    AXES.update(read(study.control.ROOT/"axis_catalog.json"))
    screen=[]
    if n%4==0:
        for family_index,family in enumerate(FAMILIES):
            pool=[t for t in parents if t["arm"]["family"]==family and len(t["home"])==6]
            for j in range(4):
                index=16*block+family_index*4+j
                seed=1850100+index
                rng=np.random.default_rng(seed);t=pool[rng.integers(len(pool))]
                arm=copy.deepcopy(t["arm"]);arm.update(seed=seed,split="fit_e185")
                for k in ("lengths","masses"):arm[k]=(np.array(arm[k])*rng.uniform(.85,1.15,6)).tolist()
                for k in ("strength","damping"):arm[k]*=rng.uniform(.85,1.15)
                env=PickPlace(Arm(**arm),[.34,0],[.34,.06]);home=ik(env,np.array([.34,0,.33]),rng,start=t["home"],attempts=10)
                screen.append(dict(seed=seed,accepted=home is not None))
                if home is not None:bodies.append(dict(block=block,arm=arm,home=home.tolist(),parent=t["arm"]["seed"]))
    first=len(tasks)
    for b in bodies:
        if b["block"]!=block:continue
        seed=b["arm"]["seed"];rng=np.random.default_rng([185,n,seed])
        pushes=sorted({r["case"] for r in rows if r["body"]==seed and r["baseline"]["peak_mm"]>1})
        good=sorted({r["case"] for r in rows if r["body"]==seed and prevention(r)})
        broad=np.stack([.245+.21*(rng.permutation(8)+rng.random(8))/8,-.16+.32*(rng.permutation(8)+rng.random(8))/8],axis=1)
        for j,xy in enumerate(broad):
            anchor=None
            if j<6 and pushes:
                anchor=int(rng.choice(good if good and j%2==0 else pushes))
                xy=np.clip(np.array(tasks[anchor]["xy"])+rng.normal(0,.009 if j%2 else .004,2),[.235,-.17],[.465,.17])
            target=(xy+np.array([0,.06 if xy[1]<.08 else -.06])).tolist()
            env=PickPlace(Arm(**b["arm"]),xy,target);env.reset(b["home"])
            if env.contacts()[1]:
                screen.append(dict(seed=seed,xy=xy.tolist(),accepted=False,reason="initial contact"))
                continue
            case=len(tasks)
            tasks.append(dict(arm=b["arm"],xy=xy.tolist(),target=target,home=b["home"],validation=False,round=n,anchor=anchor))
            manifest.append(dict(case=case,body=seed))
    save(ROOT/"bodies.json",bodies);save(ROOT/"cases.json",tasks);save(BASE/"records.json",manifest)
    save(ROOT/f"round_{n}.json",dict(round=n,first=first,end=len(tasks),tasks=tasks[first:],screening=screen))
    print(n,len(bodies),len(tasks)-first,coverage(rows),flush=True)


def worker(shard,n):
    rnd=read(ROOT/f"round_{n}.json")
    assert read(ROOT/"cases.json")[rnd["first"]:rnd["end"]]==rnd["tasks"]
    for p,h in {**read(ROOT/"locked.json"),**read(ROOT/"protocol.json")["weights"]}.items():assert fingerprint(p)==h
    original_read=read
    def subset(path):
        values=original_read(path)
        if Path(path)==BASE/"records.json":return values[rnd["first"]:rnd["end"]]
        return values
    src=inspect.getsource(study.worker)
    setup=src[:src.index('        original=read(')]
    invoke=src[src.index('            logs=[]'):src.index('            states=np.load')]
    baseline=setup+'''        folder=BASE
        switch=10**9
        count=0
        if not (BASE/"clearance"/f"{stem}.json").exists():
'''+invoke.replace('method=f"after_{count}"','method="e120_ensemble"')+'''            save(BASE/"clearance"/f"{stem}.json",logs)
'''
    scope=dict(vars(study),ROOT=ROOT,FIT=ROOT,BASE=BASE,read=subset)
    for code in (baseline,src):
        exec(code,scope);scope["worker"](shard,SHARDS)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare();add_round(0)
    elif sys.argv[1]=="round":add_round(int(sys.argv[2]))
    elif sys.argv[1]=="coverage":print(coverage(data()))
    else:worker(int(sys.argv[1]),int(sys.argv[2]))
