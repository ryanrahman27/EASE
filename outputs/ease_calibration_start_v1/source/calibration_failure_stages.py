"""Audit the grasp stage across all four simulated estimator schedules."""
from collections import Counter
from pathlib import Path
import shutil

from prospective_calibration_panel import digest,read,save

START=Path("outputs/ease_calibration_start_v1")
PANELS={"E198":Path("outputs/ease_calibration_prospective_v1"),"E199":Path("outputs/ease_calibration_variants_v1")}


def main():
    cases=[];by_panel={}
    for panel,root in PANELS.items():
        tally=Counter()
        for r in read(root/"paired.json"):
            i=r["case"];body=r["body"]
            if any(r["success"].values()):continue
            trial=read(START/panel/f"case_{i}/trials"/f"{i}_analytical_at_start_frozen_bias.json")
            if trial["success"]:continue
            paths={"start":trial,"baseline":read(root/"online/trials"/f"{i}_e120_ensemble_frozen_bias.json")}
            for k in (3,6):
                paths[f"a{k}"]=(read(root/f"case_{i}/after_{k}/trials"/f"{i}_after_{k}_frozen_bias.json")
                                if r["eligible"] else paths["baseline"])
            assert all(not t["success"] for t in paths.values())
            best=("lift without placement" if any(t["lifted"] for t in paths.values()) else
                  "grasp without lift" if any(t["grasped"] for t in paths.values()) else "no grasp")
            tally[best]+=1
            cases.append(dict(panel=panel,body=body,case=i,furthest_stage=best,
                    outcomes={k:{z:t[z] for z in ("grasped","lifted","success","collision")} for k,t in paths.items()}))
        by_panel[panel]=dict(tally)
    save(START/"failure_stages.json",dict(by_panel=by_panel,all_four_failed=cases))
    total=Counter()
    for c in by_panel.values():total.update(c)
    lines=["# Where the four estimator schedules all failed","",
      "For each placement that failed under E120, either eligible descent switch, and the immediate switch, the table records the furthest task stage reached by any branch. An ineligible descent switch follows E120. Counts are placements. Logged grasp and lift flags identify the furthest observed stage and do not establish a mechanical cause.","",
      "| Panel | Never grasped | Grasped without lift | Lifted without placement | All four failed |","|---|---:|---:|---:|---:|"]
    for tag,c in [*by_panel.items(),("Total",total)]:
        lines.append(f"| {tag} | {c.get('no grasp',0)} | {c.get('grasp without lift',0)} | {c.get('lift without placement',0)} | {sum(c.values())} |")
    lines+=["","[Case-level stage flags for every branch](failure_stages.json) · [Timing comparison](report.md) · [Videos](videos/index.html)"]
    (START/"failure_stages.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    shutil.copyfile(__file__,START/"source"/Path(__file__).name)
    hashes=read(START/"result_hashes.json")
    for name in ("failure_stages.md","failure_stages.json"):
        hashes[name]=digest(START/name)
    save(START/"result_hashes.json",hashes)
    print(by_panel,dict(total))


if __name__=="__main__":main()

