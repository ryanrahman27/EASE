"""E201 timing diagnostic. Reuse the exact E198 simulation function on unchanged starts."""
import ast
import inspect
import os
from pathlib import Path
import sys
import time

from . import prospective_calibration_panel as original

ROOT=Path("outputs/ease_calibration_start_v1")
PANELS={"E198":original.ROOT,"E199":Path("outputs/ease_calibration_variants_v1")}


def prepare():
    if (ROOT/"lock.json").exists():
        for p,h in original.read(ROOT/"lock.json").items():assert original.digest(p)==h
        return
    spec=dict(study="E201",design="Timing diagnostic chosen after E198 showed no E120 failures rescued by descent switches. Locked before simulating the new treatment and before inspecting E199 totals.",
              intervention="From the first post-calibration task command use the analytical Jacobian with calibrated frozen bias, same E120 action pipeline, recovery and protections. No additional probe. Apply to all starts regardless of later descent/contact eligibility.",
              panels="All 104 E198 starts and all 64 E199 starts. Same robot, initial posture, calibration seed, object placement, goal, time budget and scene.",
              primary="Per panel and arm, count start-only rescues missed by both descent switches, and paired gains/losses and overall completion for unconditional immediate switching vs E120. Hindsight opportunities do not constitute an executable adaptive policy.")
    original.save(ROOT/"protocol.json",spec)
    files=[ROOT/"protocol.json",Path(os.path.relpath(__file__)),*[p/"lock.json" for p in PANELS.values()]]
    original.save(ROOT/"lock.json",{p.as_posix():original.digest(p) for p in files})


def run(offset,shards):
    prepare()
    # Use the locked E198 setup and nested simulate function verbatim. Only the
    # task loop changes: its switch clock is zero for every complete start.
    func=ast.parse(inspect.getsource(original.run)).body[0]
    stop=next(i for i,n in enumerate(func.body) if isinstance(n,ast.For))
    loop=ast.parse("""
for task in tasks[offset::shards]:
    case=task["case"]
    folder=output/f"case_{case}"
    target=folder/"result.json"
    if target.exists():
        continue
    native=ROOT/"online/trials"/f"{case}_e120_ensemble_frozen_bias.json"
    while not (ROOT/f"case_{case}/outcome.json").exists():
        time.sleep(8)
    baseline=read(native)
    t=simulate(task,"analytical_at_start",folder,0)
    assert t["calibration"]==baseline["calibration"] and t["initial_estimator"]==baseline["initial_estimator"]
    assert t["case"]==case and t["body"]==baseline["body"] and t["final_estimator"]["bias"]==baseline["final_estimator"]["bias"]
    assert (folder/"states"/f"{case}_analytical_at_start_frozen_bias.xml").read_bytes()==(ROOT/"online/states"/f"{case}_e120_ensemble_frozen_bias.xml").read_bytes()
    save(target,dict(case=case,body=t["body"],success=t["success"],lifted=t["lifted"],collision=t["collision"],steps=t["steps"]))
    print(tag,case,flush=True)
""").body
    func.body=func.body[:stop]+loop
    mod=ast.fix_missing_locations(ast.Module(body=[func],type_ignores=[]))
    for tag,panel in PANELS.items():
        scope=dict(vars(original),ROOT=panel,output=ROOT/tag,tag=tag,time=time)
        # verify() is defined in the imported module and reads its module root.
        original.ROOT=panel
        exec(compile(mod,"<E201 locked E198 simulation>","exec"),scope)
        scope["run"](offset,shards)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run(int(sys.argv[2]),int(sys.argv[3]))

