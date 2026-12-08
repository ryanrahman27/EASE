"""E194. Delayed analytical continuations under the frozen fitting controller."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

from . import descent_history_switch as runner, grasp_loss_prediction as prior
from .candidate_action_audit import read,save,digest

ROOT=Path("outputs/ease_delayed_grasp_switch_v1")
ARCHIVES=prior.previous.ARCHIVES
NEW=ROOT/"E187"


def prepare():
    for sub in ("E187","source","videos"):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    hashes=read(ARCHIVES["E187"]/"locked.json")|read(ARCHIVES["E187"]/"protocol.json")["weights"]
    for p,h in hashes.items():assert digest(Path(p))==h
    rows=read(prior.ROOT/"rows.json")
    source=prior.ROOT/"rows.json"
    assert digest(source)==read(prior.ROOT/"result_hashes.json")["rows.json"]
    save(ROOT/"protocol.json",dict(study="E194",source=str(source),source_hash=digest(source),frozen=hashes,
        cohorts="All 657 E193 contact-free-at-three fitting placements. E185 supplies both original continuations. Run the missing six-command continuations on E187 from the original starts.",
        checkpoints=[3,6],timing="Each decision follows the indicated completed 40 ms descent commands. Keep E120 if descent has already ended. A contact after command three neither gates nor filters the main six-command decision. Audit contact-free subsets separately.",
        primary="E120 finishes pick-and-place but switching never achieves a two-pad lift above 0.275 m. Rescue requires E120 full-task failure and switched full-task success.",
        features="Identical E193 gripper-only pose and velocity representation at each decision, using latest three commands (120 ms). No contact, object displacement, candidate actions, or arm identifier as a feature.",
        fits="Separate logistic fits per checkpoint on E185 with complete test arm excluded, training-only standardization and original penalty. Apply unchanged to E187. Reproduce E193 gripper rule at three. A stale-input control predicts six-command outcomes using observations at three.",
        operating_points="Primary E193 top-risk-quartile training cutoff. Also test a rescue-preserving cutoff, strictly above the maximum risk of a rescue for that model on its training arms, or the quartile cutoff if higher. Test scores never set cutoffs.",
        comparison="Track disappearance of early rescues before thresholding and additional rescues blocked by warnings. Compare held-arm ranking, completion and losses on full opportunities."))
    save(ROOT/"new_records.json",[dict(case=r["case"],body=r["body"]) for r in rows if r["cohort"]=="E187"])


def simulate(shard):
    base=ARCHIVES["E187"]
    def inputs(path):
        if path==base/"online/records.json":return read(ROOT/"new_records.json")
        return read(path)
    with (patch.object(runner,"ROOT",NEW),patch.object(runner,"FIT",base),
          patch.object(runner,"BASE",base/"online"),patch.object(runner,"CHECKS",(6,)),patch.object(runner,"read",inputs)):
        runner.worker(shard,6)


if __name__=="__main__":
    if sys.argv[1]=="run":
        prepare()
        with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(simulate,range(6)))
