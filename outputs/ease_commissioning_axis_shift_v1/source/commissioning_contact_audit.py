"""Post hoc E223 sensitivity to arm contact during commissioning and queries."""
import copy
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import arm_pick_place
from . import commissioning_axis_shift as study
from . import commissioning_frontier as front
from . import commissioning_noise as noise


def run():
    original_scene = arm_pick_place.scene
    def scene(*args):
        root=ET.fromstring(original_scene(*args))
        for geom in root.findall(".//body[@name='link0']//geom"):
            geom.set("contype","0")
            geom.set("conaffinity","0")
        return ET.tostring(root,encoding="unicode")
    front.AXES.update(front.read(front.frozen.ROOT/"axis_catalog.json"))
    front.AXES.update(front.read(study.ROOT/"axes.json"))
    torch.set_num_threads(1)
    _,models,_=front.frozen.old.broad.setup()
    bank=noise.library()
    folder=study.ROOT/"contact_sensitivity"
    with patch.object(arm_pick_place,"scene",scene):
        for c in front.read(study.ROOT/"pairs.json"):
            path=folder/f"pair_{c['id']:02d}.json"
            if path.exists():continue
            rows={}
            for layout in ("original","shift"):
                case=copy.deepcopy(c)
                if layout=="shift":
                    case["arm"]["family"]="shift_"+case["family"]
                rows[layout]=study.evaluate(case,bank,[models[f"reference_{i}"] for i in range(3)])
                assert all(not r["calibration_contact"] for r in rows[layout])
            front.save(path,rows)
    pairs=[front.read(folder/f"pair_{i:02d}.json") for i in range(48)]
    rng=np.random.default_rng(223)
    draws=np.column_stack([rng.choice(np.arange(i,48,4),(20000,12)) for i in range(4)])
    results={}
    for label,layouts in (("original",["original"]),("shift",["shift"]),("both",["original","shift"])):
        rows=[sum((pair[k] for k in layouts),[]) for pair in pairs]
        mm={k:np.array([np.mean([r["mm"][k] for r in body]) for body in rows]) for k in rows[0][0]["mm"]}
        delta={k:mm[k]-mm["ridge_fallback"] for k in ("ridge","prototype")}
        results[label]=dict(means_mm={k:v.mean() for k,v in mm.items()},
            gain_vs_parent={k:dict(mean=d.mean(),ci=np.percentile(d[draws].mean(axis=1),[2.5,97.5]).tolist()) for k,d in delta.items()},
            rejected=sum(r["abstained"] for b in rows for r in b),count=sum(map(len,rows)))
    front.save(folder/"results.json",results)
    print(results["both"],flush=True)


if __name__=="__main__":
    run()
