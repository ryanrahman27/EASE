"""Run with Python and NumPy after extracting supplement.zip."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]/"outputs"
old = root/"ease_efficient_ik_v1"
new = root/"ease_motion_factorial_v1"
arms = ("UR5e", "iiwa14")


def rows(path):
    with path.open(encoding="utf-8") as data:
        return list(csv.DictReader(data))


def matrix(data, arm, keys):
    selected = [r for r in data if r["arm"] == arm and r["method"] in keys]
    index = {(int(r["seed"]),r["method"]):r for r in selected}
    seeds = sorted({i for i,k in index})
    assert len(seeds)==64 and len(index)==len(selected)==64*len(keys)
    x = np.array([[[float(index[i,k][metric]) for metric in ("travel_rad","rmse_mm","passed")]
                  for k in keys] for i in seeds])
    np.testing.assert_array_equal(x[:,:,1]<=10,x[:,:,2])
    return x


def main():
    m = rows(old/"paths.csv")
    p = [r for r in rows(new/"paths.csv") if r["cohort"]=="trials"]
    rng = np.random.default_rng(234)
    grouped,draws = [],[]
    for arm in arms:
        y = matrix(m,arm,["short","memory","measured","exact"])
        print("E233",arm,"mean travel, mean error, passes")
        print(np.c_[y.mean(0)[:,:2], y.sum(0)[:,2]])
        z = y[:,0]-y[:,1]
        print("Less travel, both improved, passes gained, passes lost",
              (z[:,0]>0).sum(), (z[:,:2]>0).all(1).sum(), (z[:,2]<0).sum(), (z[:,2]>0).sum())
        x = matrix(p,arm,["L1S","L1L","L2S","L2L"])
        grouped.append(x)
        draws.append(x[rng.integers(64,size=(20000,64))].mean(axis=1))
        print("E234",arm,"mean travel, mean error, passes")
        print(np.c_[x.mean(0)[:,:2], x.sum(0)[:,2]])
    x = np.vstack(grouped)
    boot = np.mean(draws,axis=0)
    print("Combined condition used less travel", (x[:,3,0]<x[:,0,0]).sum(),"/128")
    for name,c in {"history":[.5,-.5,.5,-.5],"lag":[.5,.5,-.5,-.5],
                   "history minus lag":[0,-1,1,0],"lag saving lost with full history":[1,-1,-1,1]}.items():
        print(name,"travel saved in radians",c@x.mean(0)[:,0],np.percentile(boot[:,:,0]@c,[2.5,97.5]))
    diagnostics = rows(new/"servo_e233.csv")
    for k in ("memory","exact"):
        subset = [r for r in diagnostics if r["cohort"]=="primary" and r["arm"]=="UR5e" and r["method"]==k]
        print("UR5e",k,"fraction at cap",sum(int(r["hits"]) for r in subset)/sum(int(r["commands"]) for r in subset))


if __name__=="__main__":
    main()
