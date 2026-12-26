"""Cross-check the two incremental fits and the historical comparison."""
import numpy as np

from . import absolute_tracking as study

ROOT = study.ROOT


def audit():
    study.verify()
    settings = study.read(ROOT/"selection.json")
    winner = settings["winner"]
    assert winner == "increment_12_0.0001"
    checks = []
    for case in study.read(ROOT/"cases.json")[::2]:
        seed = case["seed"]*10
        with np.load(ROOT/"trials"/f"{seed}.npz") as pack:
            for method in (winner, study.MATCHED):
                _,window,lam = study.GRID[method]
                q = np.vstack([pack["cal_q"],pack[method+"_pre_state"][:,:6]])
                obs = np.vstack([pack["cal_obs"],pack[method+"_pre_xyz"]+pack["sensor"][:60]])
                command = pack[method+"_pre_command"]
                differences = []
                for k in range(60):
                    end = 9+k
                    start = max(0,end-1-window)
                    dq = np.diff(q[start:end],axis=0)
                    dx = np.diff(obs[start:end],axis=0)
                    g,c = lam*np.eye(6),np.zeros((6,3))
                    for x,y in zip(dq,dx):
                        g = .98*g+np.outer(x,x)+.02*lam*np.eye(6)
                        c = .98*c+np.outer(x,y)
                    motion = np.linalg.solve(g,c)
                    residual = pack["target"][k]-obs[end-1]
                    move = motion@np.linalg.solve(motion.T@motion+.045**2*np.eye(3),.85*residual)
                    expected = np.clip(q[end-1]+np.clip(move,-.04,.04),-2.5,2.5)
                    differences.append(float(np.max(np.abs(command[k]-expected))))
                assert max(differences)<1e-10
                checks.append(dict(seed=seed,method=method,max_command_difference_rad=max(differences)))
    study.save(ROOT/"increment_audit.json",checks)
    print("Largest reconstructed command difference",max(c["max_command_difference_rad"] for c in checks))


def previous_results():
    history = []
    for label,directory,sites in [("E226",study.previous.prior.previous.ROOT,[60]),
                                  ("E227",study.previous.prior.ROOT,[1,2,4,5,6]),
                                  ("E228",study.previous.ROOT,["live"])]:
        rows = study.read(directory/"per_episode.json")
        groups = sorted({r["family"] for r in rows})
        errors = np.array([[[r["conditions"][f"{m}_{s}"]["post_rmse_mm"] for m in ("E120","ridge")]
                           for r in rows if r["family"]==f for s in sites] for f in groups])
        delta = (errors[:,:,1]-errors[:,:,0]).mean(axis=1)
        boot = np.random.default_rng(229).choice(delta,(20000,len(delta))).mean(axis=1)
        history.append(dict(experiment=label,means_mm=errors.mean(axis=(0,1)).tolist(),
                            difference_mm=float(delta.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist()))
    study.save(ROOT/"historical_rmse.json",history)


if __name__=="__main__":
    audit()
    previous_results()
