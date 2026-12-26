"""E206. Move the identical E205 diagnostic check to descent entry."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import stall_pose_guidance as prior
from .grasp_divergence_replay import read,save,digest

ROOT=Path("outputs/ease_entry_pose_guidance_v1")


def prepare():
    if (ROOT/"lock.json").is_file():
        assert all(digest(p)==h for p,h in read(ROOT/"lock.json").items());return
    spec=read(prior.ROOT/"protocol.json")
    spec.update(study="E206",timing_amendment="Change only the one-time E205 check from the start of descent command 49 to command 1. All pose-search, scratch-state checks, command caps, collision and promotion criteria are unchanged. An early plan is computed from the exact end-of-approach baseline state, before any descent action. The original E120 runtime guard remains active. This is a privileged timing ablation, specified after reviewing E204/E205; all 168 matched placements retained.")
    spec["rule"]=spec["rule"].replace("command 49","command 1")
    spec["design"]="Exploratory fitting-panel comparison motivated by fixed-seed divergence in descent and 0/29 target activations in E205. No candidate for this timing had been run when locked."
    spec.pop("implementation_amendment",None)
    save(ROOT/"protocol.json",spec)
    files=[ROOT/"protocol.json",Path(os.path.relpath(__file__)),Path(os.path.relpath(prior.__file__)),
           prior.ROOT/"lock.json",Path("outputs/ease_grasp_boundary_v1/summary.json")]
    save(ROOT/"lock.json",{p.as_posix():digest(p) for p in files})


if __name__=="__main__":
    prepare()
    if sys.argv[1]=="run":
        with patch.object(prior,"ROOT",ROOT),patch.object(prior,"AT",0),patch.object(prior,"prepare",prepare):
            prior.run(int(sys.argv[2]),int(sys.argv[3]))

