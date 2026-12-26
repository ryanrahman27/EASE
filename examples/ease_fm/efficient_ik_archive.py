"""Check E233 video coverage and build portable paper assets and supplementary records."""
import csv
from pathlib import Path
import shutil
import zipfile

from . import efficient_ik_test as test
from . import efficient_ik_video as video

ROOT = test.ROOT
PAPER = Path("papers/ease-motion")


def archive(path,files):
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for file,name in files:
            z.write(file,name)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None


def verify(folder,expected):
    clips = test.read(folder/"manifest.json")
    index = (folder/"index.html").read_text(encoding="utf8")
    for c in clips:
        path = folder/c["file"]
        assert c["file"] in index and path.with_suffix(".jpg").is_file()
        assert test.digest(path)==c["sha256"] and c["frames"]==160
        assert tuple(c["passed"])==expected.pop((c["seed"],c["scenario"]))
    assert not expected
    return dict(count=len(clips),max_replay_error_m=max(c["max_replay_error_m"] for c in clips))


def export(records,filename):
    with filename.open("w",encoding="utf8",newline="") as f:
        fields = ["arm","seed","duration_s","method","rmse_mm","travel_rad","passed"]
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in records:
            for k,v in r["conditions"].items():
                writer.writerow(dict(arm=r["arm"],seed=r["seed"],duration_s=r.get("duration",4.8),
                    method=k,rmse_mm=v["rmse_mm"],travel_rad=v["travel_rad"],passed=int(v["passed"])))


def main():
    test.verify()
    records = test.read(ROOT/"per_episode.json")
    pace = test.read(ROOT/"pace/per_episode.json")
    clips,other = {},{}
    for arm in test.ARMS:
        for row in video.select([r for r in records if r["arm"]==arm]):
            clips[row["seed"],row["opponent"]] = tuple(row["conditions"][k]["passed"] for k in ("memory",row["opponent"]))
        seen = set()
        for seed in sorted({r["seed"] for r in pace if r["arm"]==arm}):
            pair = tuple(r["conditions"]["memory"]["passed"] for r in pace if r["seed"]==seed)
            if pair not in seen:
                other[seed,"pace"] = pair
                seen.add(pair)
    checks = dict(main=verify(ROOT/"videos",clips),pace=verify(ROOT/"pace/videos",other))
    print(checks)
    test.save(ROOT/"video_audit.json",checks)
    export(records,ROOT/"paths.csv")
    export(pace,ROOT/"pace/paths.csv")
    for file in Path(__file__).parent.glob("efficient_ik*.py"):
        shutil.copyfile(file,ROOT/"source"/file.name)
    archive(PAPER/"source.zip",[(PAPER/name,name) for name in ("main.tex","tradeoff.pdf","pace.pdf")])
    records = [ROOT/f for f in ["protocol.json","dev_lock.json","selection.json","cases.json","results.json",
        "paths.csv","per_episode.json","runtime.json","video_audit.json","command_audit.json",
        "pace/paths.csv","pace/protocol.json","pace/cases.json","pace/results.json","pace/per_episode.json"]]
    records += list((ROOT/"development").glob("*.json"))
    records += [f for d in [ROOT/"videos",ROOT/"pace/videos"] for f in d.iterdir() if f.is_file()]
    records += [PAPER/"figures.py",PAPER/"SUPPLEMENT.md"]
    archive(PAPER/"supplement.zip",[(p,p.as_posix()) for p in records])


if __name__=="__main__":
    main()
