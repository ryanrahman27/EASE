"""E209 passive replay of E120 metric inputs at both fixed-calibration case 100 endpoints."""
from pathlib import Path
from unittest.mock import patch

from . import joint4_descent as prev

ROOT = Path("outputs/ease_joint4_motion_estimates_v1")


def capture(original, mode):
    assert mode == prev.BASE
    def factory():
        build = original()
        def traced(folder,targets,logs):
            arm,go,roll = build(folder,targets,logs)
            def observe(env,home,c,**kwargs):
                result = roll(env,home,c,**kwargs)
                rows = [dict(global_command=i+1,**row) for i,row in enumerate(logs) if row["phase"]=="descend"]
                prev.save(folder/"descent.json",rows)
                return result
            return arm,go,observe
        return traced
    return factory


if __name__=="__main__":
    with patch.object(prev,"ROOT",ROOT),patch.object(prev,"build_factory",capture):
        prev.run(prev.BASE)
