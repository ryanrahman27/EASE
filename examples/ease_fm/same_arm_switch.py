"""E187 fitting placement collection with frozen, arm-excluded E186 scores."""
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import candidate_action_audit as audit
from . import push_cohort as cohort
from .candidate_action_audit import digest, read, save


ROOT=Path("outputs/ease_same_arm_switch_v1")
ONLINE=ROOT/"online"
BODIES=[1850102,1850103,1850110]
PER_ARM=32
MAX_ROUNDS=3


def prepare():
    ROOT.mkdir(exist_ok=False)
    for sub in ("source","rows","videos","online/states","online/trials","online/planning","online/actions","online/clearance"):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    prev=read(audit.OUT/"protocol.json")
    models=[m for m in read(audit.OUT/"fold_models.json") if m["scheme"]=="arm" and m["body"] in BODIES]
    assert len(models)==len(BODIES)*len(audit.MODELS)
    save(ROOT/"models.json",models)
    save(ROOT/"protocol.json",dict(experiment="E187",bodies=BODIES,placements_per_round_per_body=PER_ARM,max_rounds=MAX_ROUNDS,
         endpoint="Primary: equal-arm mean concordance between E186-defined clean rescues and all losses of an E120 success on the same arm. Secondary: any task gain vs task loss, individual bodies, same anchor, and full task costs. Half credit for ties.",
         collection="Three previous clean-rescue fitting arms. Each arm and round gets 12 placements toward clean rescues, 12 toward harms, 6 interpolations across success/failure neighborhoods and 2 broad placements. Prospectively sample all coordinates for a round before scoring it. When observed harms are absent, use analytical pushes or delays on previous online successes. Jitter at multiple radii. Reuse prior and newly observed fitting anchors, never repeat a placement on its arm. Exclude initial forbidden contact only.",
         stopping="After each full round stop if all three arms have at least three new clean rescues and three new harms each, otherwise continue up to three rounds. No score-dependent stopping or threshold selection.",
         decision="E120 throughout vs permanent analytical switch after three descent commands. Original E186 fold for each arm excludes that arm from all fitting. Compare the same history, history plus tool-to-goal error, and candidate-action models; threshold strictly above 0.10. New observations never enter fitting.",weights=read(cohort.ROOT/"protocol.json")["weights"]))
    for file in [Path(__file__),Path(cohort.__file__),Path(cohort.study.__file__),Path(cohort.study.control.__file__),Path(audit.__file__)]:
        shutil.copy2(file,ROOT/"source"/file.name)
    inherited={**prev["frozen"],**prev["inputs"],str(audit.OUT/"fold_models.json"):digest(audit.OUT/"fold_models.json")}
    for p,h in inherited.items():assert digest(Path(p))==h
    local={str(p):digest(p) for p in [ROOT/"models.json",ROOT/"protocol.json",*(ROOT/"source").glob("*.py")]}
    save(ROOT/"locked.json",inherited|local)
    save(ROOT/"cases.json",[]);save(ONLINE/"records.json",[])


def anchor_data():
    previous=read(cohort.ROOT/"cases.json")
    anchors=[]
    for c,t in zip(read(cohort.ROOT/"paired.json"),previous):
        if c["body"] not in BODIES:continue
        s=c["policies"]["after_3"]
        anchors.append(dict(key=f"E185-{c['case']}",body=c["body"],xy=t["xy"],base=c["baseline"],sw=s["outcome"],
                            rescue=s["prevention"] and not c["baseline"]["success"]))
    for i,t in enumerate(read(ROOT/"cases.json")):
        r=read(ROOT/"rows"/f"{i}.json")
        anchors.append(dict(key=f"E187-{i}",body=r["body"],xy=t["xy"],base=r["baseline"],sw=r["switched"],rescue=r["rescue"]))
    return anchors


def coverage():
    out={}
    for body in BODIES:
        rs=[read(p) for p in (ROOT/"rows").glob("*.json")]
        rs=[r for r in rs if r["body"]==body]
        out[body]=dict(n=len(rs),rescues=sum(r["rescue"] for r in rs),wins=sum(r["gain"]>0 for r in rs),losses=sum(r["gain"]<0 for r in rs))
    return out


def add_round(n):
    assert 0<=n<MAX_ROUNDS and not (ROOT/f"round_{n}.json").exists()
    old=read(ROOT/"cases.json"); first=len(old)
    anchors=anchor_data()
    records=read(ONLINE/"records.json")
    template={b["arm"]["seed"]:b for b in read(cohort.ROOT/"bodies.json")}
    occupied={(a["body"],*a["xy"]) for a in anchors}
    cohort.AXES.update(read(cohort.study.control.ROOT/"axis_catalog.json"))
    rejected=[]
    for body in BODIES:
        rng=np.random.default_rng([187,n,body])
        pool=[a for a in anchors if a["body"]==body]
        wins=[a for a in pool if a["rescue"]]
        harms=[a for a in pool if a["base"]["success"] and not a["sw"]["success"]]
        good=[a for a in pool if a["base"]["success"]]
        bad=[a for a in pool if not a["base"]["success"]]
        substitutes=sorted(good,key=lambda a:(a["sw"]["peak_mm"]-a["base"]["peak_mm"],a["sw"]["steps"]-a["base"]["steps"]),reverse=True)[:4]
        b=template[body]
        for j in range(PER_ARM):
            kind=("rescue","harm")[j%2] if j<24 else ("boundary" if j<30 else "broad")
            group=wins if kind=="rescue" else (harms or substitutes)
            if kind in ("rescue","harm"):
                anchor=group[(j//2+n)%len(group)]
                center=np.array(anchor["xy"]); keys=[anchor["key"]]
                spread=(.0015,.004,.009,.016)[(j//2+n)%4]
                if kind=="harm" and not harms:kind="harm_proxy"
            elif kind=="boundary":
                anchor=(wins if j%2==0 else bad)[rng.integers(len(wins if j%2==0 else bad))]
                neighbor=min(good,key=lambda a:np.linalg.norm(np.subtract(a["xy"],anchor["xy"])))
                center=np.array(anchor["xy"])+rng.uniform(.15,.85)*np.subtract(neighbor["xy"],anchor["xy"])
                keys=[anchor["key"],neighbor["key"]];spread=.005
            else:
                keys=[]
            while True:
                xy=(rng.uniform([.24,-.165],[.465,.165]) if not keys else center+rng.normal(0,spread,2))
                if np.any(xy<[.235,-.17]) or np.any(xy>[.465,.17]) or (body,*xy) in occupied:continue
                target=xy+[0,.06 if xy[1]<.08 else -.06]
                env=cohort.PickPlace(cohort.Arm(**b["arm"]),xy,target);env.reset(b["home"])
                if env.contacts()[1]:
                    rejected.append(dict(body=body,xy=xy.tolist()));continue
                break
            occupied.add((body,*xy));i=len(old)
            old.append(dict(arm=b["arm"],home=b["home"],xy=xy.tolist(),target=target.tolist(),validation=False,round=n,region=kind,anchors=keys))
            records.append(dict(case=i,body=body))
    save(ROOT/"cases.json",old);save(ONLINE/"records.json",records)
    save(ROOT/f"round_{n}.json",dict(first=first,end=len(old),tasks=old[first:],rejected=rejected))
    print(n,first,len(old),flush=True)


def worker(n,shard):
    with (patch.object(cohort,"ROOT",ROOT),patch.object(cohort,"BASE",ONLINE),patch.object(cohort.study,"CHECKS",(3,))):
        cohort.worker(shard,n)
    rnd=read(ROOT/f"round_{n}.json")
    with patch.object(audit,"BASE",ROOT),patch.object(audit,"OUT",ROOT):
        for i in range(rnd["first"]+shard,rnd["end"],cohort.SHARDS):
            pair=read(ROOT/f"case_{i}/after_3/result.json")
            if pair["eligible"]:
                audit.extract(i)
            else:
                save(ROOT/"rows"/f"{i}.json",dict(case=i,body=pair["body"],eligible=False,rescue=False,gain=0,baseline=pair["baseline"],switched=pair["baseline"]))


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="prepare":prepare();add_round(0)
    elif cmd=="round":add_round(int(sys.argv[2]))
    elif cmd=="coverage":print(coverage())
    else:worker(int(sys.argv[2]),int(sys.argv[3]))
