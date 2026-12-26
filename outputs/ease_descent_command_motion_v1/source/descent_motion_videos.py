"""Render both archived E120 trajectories in every E207 pair, with measured motion."""
from pathlib import Path

from .grasp_comparison_videos import gallery, read, render

ROOT = Path("outputs/ease_descent_command_motion_v1")
PAIRS = Path("outputs/ease_grasp_boundary_v1/paired_results.json")


def cohort():
    pairs = [r for r in read(PAIRS) if r.get("near_first_phase") == "descend"]
    assert len(pairs) == 23
    return sorted(pairs, key=lambda r: (r["failure"] != 100, r["panel"], r["failure"]))


def main():
    folder = ROOT / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    clips = []
    for r in cohort():
        event = r["first"]
        matched = event["alignment"] != "phase endpoints"
        specs = []
        for kind, label in (("failed_endpoint", "No grasp"), ("grasp_endpoint", "Grasp")):
            e = r[kind]
            outcome = "placed" if e["success"] else "task failed"
            specs.append((f"{label}  /  {outcome}", Path(e["folder"]), e["stem"]))
        phase_step = event["phase_command"] - 1
        if not matched:
            phase_step = max(sum(x["phase"] == "descend" for x in read(p / "trials" / (s+".json"))["trace"]) for _, p, s in specs) - 1
        marker = " / ".join(event["signals"]) + (" separation" if matched else " at unequal phase endpoints")
        title = f"E207   |   {r['panel']}   /   case {r['failure']}   /   arm {r['arm']}"
        clip = render(folder / f"{r['panel']}_pair_{r['failure']}.mp4", title, specs,
                      [("descend", phase_step, marker)], show_motion=True)
        clips.append(dict(clip, caption=title, case=r["failure"], panel=r["panel"],
                          control_placed=r["grasp_endpoint"]["success"]))
        print(clip["file"], flush=True)
    gallery(folder, "E207 · First descent divergence",
            "Left and right show the same arm and calibration at neighboring cube placements. "
            "Each line describes one 40 ms command ending at the displayed pose. "
            "cmd is the issued joint target increment, dq is measured joint travel (both J1–J6 in mrad), "
            "and XYZ is measured gripper travel in world millimeters. Playback skips commands and pauses at the event. "
            "A shorter phase holds its last measurement. The final label records full-task completion.", clips)


if __name__ == "__main__":
    main()
