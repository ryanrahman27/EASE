"""E183 full-episode, persistent estimator switches on E181 case 25."""
import ast
import inspect
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import fresh_recovery as previous
from .fresh_recovery import read, save, fingerprint

ROOT = Path("outputs/ease_case25_switch_v1")
SOURCE = previous.ROOT
NAMES = {"online":"e120_ensemble", "frozen":"e120_frozen", "analytical":"analytical"}
CASE = 25


def controller_factory():
    # Reuse the nested E181 class and setup functions without the E181 cohort driver.
    text = inspect.getsource(previous.run)
    loop = next(node for node in ast.parse(text).body[0].body if isinstance(node,ast.For))
    pieces = [ast.get_source_segment(text,node) for node in loop.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))]
    from textwrap import dedent, indent
    pieces = [p.splitlines()[0]+"\n"+indent(dedent("\n".join(p.splitlines()[1:])), "    ") for p in pieces]
    source = "def build(root, original_targets, logs):\n    error_history=[]\n    case=25\n    condition='bounded_alignment'\n    analytical_metric=False\n    gripper=True\n"+indent("\n".join(pieces),"    ")+"\n    return ProtectedArm, targets, rollout\n"
    scope = dict(vars(previous))
    exec(source,scope)
    return scope["build"]


def prepare():
    ROOT.mkdir(exist_ok=False)
    (ROOT/"source").mkdir()
    for p,h in {**read(SOURCE/"frozen.json"),**read(SOURCE/"protocol.json")["checkpoints"]}.items():
        assert fingerprint(p)==h
    save(ROOT/"protocol.json",dict(case=25,methods=NAMES,online_departures=list(range(25)),
        other_departures=[8,16,19],clock="Zero-based post-calibration action index. First cube motion on original online path occurs during action 19. All ordered pairs, permanent switch with full remaining task budget.",
        history="Frozen always uses the initial calibration. Online and analytical use a shadow history of real transitions on the current trajectory.",
        metrics="Maximum XY displacement from original pick before close, close-entry XY displacement, sub-mm preservation (peak <=1 mm), 8 mm threshold crossing, complete task success and forbidden contact. 40 ms endpoint sampling.",
        verification="Three full no-switch controls reproduce E181 states and outcomes. Each switched run reproduces the saved source prefix and identical pre-switch state.",
        frozen_checkpoints=read(SOURCE/"protocol.json")["checkpoints"]))
    for p in (Path(__file__),Path(previous.__file__)):
        shutil.copy2(p,ROOT/"source"/p.name)


def run(start, dest):
    previous.AXES.update(read(SOURCE/"axis_catalog.json"))
    task=read(SOURCE/"cases.json")[CASE]
    _,models,_=previous.old.broad.setup()
    bounded=previous.old.broad.previous
    core=bounded.core
    build=controller_factory()
    times=[99999] if start==dest else range(25) if start=="online" else [8,16,19]
    base=NAMES[start]
    original=read(SOURCE/base/"trials"/f"25_{base}_frozen_bias.json")
    ref_states=np.load(SOURCE/base/"states"/f"25_{base}_{original['mode']}.npz")["states"]
    for switch in times:
        label=f"{start}_to_{dest}_{switch}" if start!=dest else f"{start}_control"
        folder=ROOT/label
        if (folder/"result.json").exists():continue
        for sub in ("planning","actions","states","trials"):
            (folder/sub).mkdir(parents=True,exist_ok=True)
        logs=[]
        arm,targets,rollout=build(folder,core.targets,logs)
        saved_predict=core.LocalPose.predict
        clock={}
        cache={}
        def initialize(env,home,c,**kwargs):
            clock.update(env=env,offset=env.steps,gram=c.gram.copy(),cross=c.cross.copy())
            return rollout(env,home,c,**kwargs)
        def predict(c):
            step=clock["env"].steps-clock["offset"]
            method=start if step<switch else dest
            if method=="analytical":
                return np.linalg.solve(c.gram,c.cross).T,c.bias
            role="correction" if c.model is models["correction_0"] else "reference"
            gram,cross=(clock["gram"],clock["cross"]) if method=="frozen" else (c.gram,c.cross)
            key=(gram.tobytes(),cross.tobytes())
            if role not in cache or cache[role][0]!=key:
                saved=c.gram,c.cross,c.model
                try:
                    c.gram,c.cross=gram,cross
                    values=[]
                    for seed in range(3):
                        c.model=models[f"{role}_{seed}"]
                        values.append(saved_predict(c)[0])
                    cache[role]=(key,np.mean(values,axis=0))
                finally:
                    c.gram,c.cross,c.model=saved
            return cache[role][1].copy(),c.bias
        with (patch.object(core,"ROOT",folder),patch.object(bounded,"ROOT",folder),
              patch.object(core,"PickPlace",arm),patch.object(core,"targets",targets),
              patch.object(core,"probe_rollout",initialize),patch.object(core.LocalPose,"predict",predict)):
            trial,_=bounded.evaluate(CASE,task,label,models["reference_0"],models["correction_0"],"bounded",save=True)
        states=np.load(folder/"states"/f"25_{label}_frozen_bias.npz")["states"]
        prefix=min(switch,len(original["trace"]))
        np.testing.assert_array_equal(states[:prefix],ref_states[:prefix])
        assert trial["calibration"]==original["calibration"] and trial["trace"][:prefix]==original["trace"][:prefix]
        if start==dest:
            assert trial["trace"]==original["trace"] and trial["success"]==original["success"]
        elif switch==0:
            variant=NAMES[dest]
            expected=read(SOURCE/variant/"trials"/f"25_{variant}_frozen_bias.json")
            assert trial["trace"]==expected["trace"]
        close=next(i for i,r in enumerate(logs) if r["phase"]=="close")
        drift=1000*np.linalg.norm(np.array([r["object"][:2] for r in trial["trace"][:close]])-task["xy"],axis=1)
        save(folder/"controller.json",logs)
        result=dict(label=label,start=start,dest=dest,switch=None if start==dest else switch,
            phase=logs[switch]["phase"] if switch<len(logs) else None,verified_prefix=prefix,
            peak_mm=float(drift.max()),close_entry_mm=float(drift[-1]),first_close_ready=logs[close]["close_ready"],
            success=trial["success"],collision=trial["collision"],steps=trial["steps"],aborted=logs[-1]["aborted"])
        save(folder/"result.json",result)
        print(label,round(result["peak_mm"],2),result["success"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:
        for start,dest in (s.split(":") for s in sys.argv[1:]):
            run(start,dest)
