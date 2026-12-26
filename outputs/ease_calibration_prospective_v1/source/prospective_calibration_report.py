"""Summarize the locked E198 panel and render verified state replays."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from prospective_calibration_panel import ROOT, digest, read, save, verify


def tally(rows):
    fixed={a:sum(r["success"][a] for r in rows) for a in ("baseline","a3","a6")}
    wins=sum(r["chosen_success"] and not r["success"]["baseline"] for r in rows)
    losses=sum(r["success"]["baseline"] and not r["chosen_success"] for r in rows)
    n=sum(r["chosen_success"] for r in rows)
    assert n==fixed["baseline"]+wins-losses
    return dict(n=len(rows),eligible=sum(r["eligible"] for r in rows),**fixed,policy=n,
                gains=wins,losses=losses,net=wins-losses,choices=dict(Counter(r["choice"] for r in rows)),
                available=sum(not r["success"]["baseline"] and (r["success"]["a3"] or r["success"]["a6"]) for r in rows),
                fallback=dict(Counter(r["fallback"] for r in rows if not r["eligible"])))


def main():
    verify()
    tasks=read(ROOT/"cases.json")
    rows=[read(ROOT/f'case_{t["case"]}/outcome.json') for t in tasks]
    assert len(rows)==len(tasks) and [(r["case"],r["body"],r["block"]) for r in rows]==[(t["case"],t["arm"]["seed"],t["block"]) for t in tasks]
    for r in rows:
        assert r["chosen_success"]==r["success"][r["choice"]]
    arms={a:tally([r for r in rows if r["body"]==a]) for a in sorted({r["body"] for r in rows})}
    blocks=[tally([r for r in rows if r["block"]==b]) for b in (0,1)]
    result=tally(rows)
    effects=np.array([r["net"]/r["n"] for r in arms.values()])
    ci=np.quantile(np.random.default_rng(198).choice(effects,(20000,len(effects))).mean(1),[.025,.975])
    summary=dict(overall=result,by_arm=arms,blocks=blocks,eligible_only=tally([r for r in rows if r["eligible"]]),
                 body_bootstrap_difference_pp=(ci*100).tolist(),positive_arms=int(sum(effects>0)),negative_arms=int(sum(effects<0)),
                 arm_sign_p_two_sided=binomtest(int(sum(effects>0)),int(sum(effects!=0))).pvalue if any(effects!=0) else None)
    save(ROOT/"summary.json",summary)
    save(ROOT/"paired.json",rows)
    fields="arm n eligible baseline a3 a6 policy gains losses net available".split()
    with (ROOT/"per_arm.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for arm,counts in arms.items():
            w.writerow(dict(arm=arm,**counts))
    # Representative selection is deterministic. Include first gains, regressions, missed
    # opportunities and unchanged successes/failures whenever those categories occur.
    tests=[("Rescue",lambda r:r["chosen_success"] and not r["success"]["baseline"]),
           ("Lost success",lambda r:r["success"]["baseline"] and not r["chosen_success"]),
           ("Missed rescue",lambda r:not r["chosen_success"] and not r["success"]["baseline"] and any(r["success"].values())),
           ("Kept success",lambda r:r["chosen_success"] and r["success"]["baseline"]),
           ("All continuations failed",lambda r:not any(r["success"].values()))]
    clips=[]
    for name,test in tests:
        match=[r for r in rows if test(r)]
        match.sort(key=lambda r:(not r["eligible"],r["case"]))
        for r in match[:(2 if name in ("Rescue","Lost success") else 1)]:
            clips.append(dict(category=name,**r))
    save(ROOT/"video_selection.json",clips)
    print(summary["overall"],"blocks",[(q["net"],q["n"]) for q in blocks],flush=True)


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        import prospective_calibration_panel as panel
        ROOT=panel.ROOT=Path(sys.argv[1])
    main()

