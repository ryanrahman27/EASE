"""E190 supplementary test using original sole-winner fitting calibrations."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
from unittest.mock import patch
import numpy as np

from . import calibration_panel as panel
from .contact_reversal import archives, read, save, digest

ROOT=panel.ROOT/"historical_seeds"
CASES=panel.PLACEMENTS[1::2]
FRESH=1902


def folder(case,seed,swap):
    return ROOT/"runs"/f"p{case}_s{seed}_{swap}"


def prepare():
    ROOT.mkdir(exist_ok=False);(ROOT/"runs").mkdir()
    save(ROOT/"placements.json",read(panel.ROOT/"placements.json"))
    for i in CASES:
        hist=read(panel.BASE/f"case_{i}/after_3/result.json")
        assert hist["baseline"]["success"]!=hist["switched"]["success"]
    save(ROOT/"protocol.json",dict(cases=CASES,seed_pair="historical E185 placement ID and calibration ID 1902",swaps=panel.SWAPS,
         design="Supplement prompted by scarcity of sole native winners in the primary panel. Original seed selected for a known controller disagreement on each of four arms. Fresh seed selected as the common second member of the E190 fresh pair. New swaps locked before follow-up collection. Analyze separately; one direction per placement has a guaranteed native winner. Native 1902 replays duplicate the primary panel and are not new independent evidence."))
    save(ROOT/"lock.json",{str(p):digest(p) for p in (ROOT/"placements.json",ROOT/"protocol.json")})


def block(args):
    i,s=args
    with patch.object(panel,"ROOT",ROOT),patch.object(panel,"donor",lambda seed: FRESH if seed==i else i):
        for k in panel.SWAPS:panel.run_cell(i,s,k)
    # Both physical starting points have a saved, independently evaluated native pair.
    source=panel.BASE if s==i else panel.directory(i,FRESH,"native")
    for m in ("E120","switch"):
        f,st,l=archives(folder(i,s,"native"),i,m);g,st0,l0=archives(source,i,m)
        assert read(f/"trials"/f"{st}.json")==read(g/"trials"/f"{st0}.json") and read(l)==read(l0)
        np.testing.assert_array_equal(np.load(f/"states"/f"{st}.npz")["states"],np.load(g/"states"/f"{st0}.npz")["states"])
    save(ROOT/f"verified_p{i}_s{s}.json",dict(native_reference=str(source),both_trajectories_exact=True))
    print(f"Verified historical-panel placement {i}, physical {s}",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(block,[(i,s) for i in CASES for s in (i,FRESH)]))
