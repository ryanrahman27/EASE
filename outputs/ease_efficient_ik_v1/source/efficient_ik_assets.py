"""Get E233 external robot models from the same Menagerie revision used for Panda and Gen3."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from xml.etree import ElementTree as ET

ROOT = Path("outputs/ease_efficient_ik_v1/models")
REV = "cda5236f98383f6fbaa4820c6b18dba892cd087f"
FILES = {"UR5e":"universal_robots_ur5e/ur5e.xml","iiwa14":"kuka_iiwa_14/iiwa14.xml"}


def fetch(path):
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/{path.relative_to(ROOT).as_posix()}"
    with urlopen(url,timeout=40) as r:
        data = r.read()
    if path.suffix==".obj":
        assert b"\nv " in data and b"\nf " in data
    path.write_bytes(data)
    print(path.name,len(data),flush=True)


if __name__=="__main__":
    for p in FILES.values():
        xml = ROOT/p
        fetch(xml)
        fetch(xml.parent/"LICENSE")
        paths = [xml.parent/"assets"/m.get("file") for m in ET.parse(xml).findall("./asset/mesh")]
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(fetch,paths))
