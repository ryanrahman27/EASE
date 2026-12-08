"""Rebuild the manuscript's placement-208 figure from archived physics traces."""
import gzip
import json
from math import hypot
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "outputs" / "ease_placement208_divergence_v1"


def read(path):
    return json.loads(path.read_bytes())


def main():
    records = read(ARCHIVE / "results.json")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="215" viewBox="0 0 720 215">',
             '<rect width="720" height="215" fill="white"/>',
             '<g font-family="Arial, sans-serif" font-size="12" fill="#213044">']
    for panel, (start, swap) in enumerate(((208, "native"), (1902, "both"))):
        folder = ARCHIVE / "runs" / f"p208_s{start}_{swap}"
        xy = read(folder / "cases.json")[208]["xy"]
        left = 46 + 356 * panel
        x = lambda sec: left + sec * 125
        y = lambda mm: 155 - mm * 4
        parts.append(f'<text x="{left}" y="18" font-weight="bold">Calibration start {start}</text>')
        for tick in (0, 8, 16, 24):
            parts.append(f'<path d="M{left},{y(tick)}h287" stroke="#d5dbe3"/>')
            parts.append(f'<text x="{left-5}" y="{y(tick)+4}" text-anchor="end">{tick}</text>')
        for tick in (0, .5, 1, 1.5, 2):
            parts.append(f'<text x="{x(tick)}" y="173" text-anchor="middle">{tick:g}</text>')
        for method, color, dash in (("E120", "#235d91", ""), ("switch", "#b04928", ' stroke-dasharray="6 3"')):
            r = next(r for r in records if (r["start"], r["swap"], r["method"]) == (start, swap, method))
            with gzip.open(folder / f"{method}_substeps.json.gz", "rt") as file:
                steps = json.load(file)
            points = []
            peak = 0.
            for i in range(r["switch"], r["close"]):
                for j,t in enumerate(steps[i]["substeps"], 1):
                    mm = 1000*hypot(t["cube"][0]-xy[0], t["cube"][1]-xy[1])
                    peak = max(peak, mm)
                    points.append(f'{x((i-r["switch"])*.04+j*.002):.2f},{y(mm):.2f}')
            assert abs(peak-r["peak_preclose_mm"]) < 1e-8
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{" ".join(points)}"/>')
        parts.append(f'<text x="{left+140}" y="193" text-anchor="middle">Seconds from switch opportunity</text>')
    parts += ['<text transform="translate(12 111) rotate(-90)" text-anchor="middle">Cube drift (mm)</text>',
              '<path d="M184 210h24" stroke="#235d91" stroke-width="2.2"/><text x="215" y="214">Online learned</text>',
              '<path d="M365 210h24" stroke="#b04928" stroke-width="2.2" stroke-dasharray="6 3"/><text x="396" y="214">Switch to analytical</text></g></svg>']
    (HERE/"placement208.svg").write_text("\n".join(parts), encoding="utf8")


if __name__ == "__main__":
    main()
