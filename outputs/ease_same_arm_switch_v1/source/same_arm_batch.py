"""Run an E187 collection round with disjoint, resumable worker shards."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys


def run_shard(args):
    from . import same_arm_switch as study
    from unittest.mock import patch
    n, shard, count=args
    with patch.object(study.cohort,"SHARDS",count):
        study.worker(n,shard)


if __name__=="__main__":
    n,count=map(int,sys.argv[1:])
    from .same_arm_switch import ROOT, read, save
    # Persist the partition so retries resume the same disjoint files.
    cfg=ROOT/f"batch_{n}.json"
    if cfg.exists():assert read(cfg)==dict(round=n,shards=count)
    else:save(cfg,dict(round=n,shards=count))
    with ProcessPoolExecutor(count,mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(run_shard,[(n,i,count) for i in range(count)]))
