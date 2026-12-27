"""Judge the states saved by docker/closed_loop.py. Thresholds were fixed before the first run."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Rotation angle between two unit quaternions."""
    return 2.0 * float(np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))


def cartpole(d: dict) -> tuple[bool, str]:
    """Upright and centred during the whole last 2 s."""
    last = d["qpos"][d["time"] > d["time"][-1] - 2.0]
    tilt = np.abs((last[:, 1] + np.pi) % (2 * np.pi) - np.pi).max()
    offset = np.abs(last[:, 0]).max()
    return bool(tilt < 0.2 and offset < 0.2), f"tilt {tilt:.3f} rad, offset {offset:.3f} m"


def cylinder_push(d: dict) -> tuple[bool, str]:
    """Cylinder within 0.3 m of the goal (the origin) during the whole last second."""
    dist = np.linalg.norm(d["qpos"][d["time"] > d["time"][-1] - 1.0, 2:4], axis=1).max()
    return bool(dist < 0.3), f"distance {dist:.3f} m"


def leap(d: dict) -> tuple[bool, str]:
    """Count goals reached (0.4 rad) and drops from the saved goal changes."""
    goals = drops = 0
    for k in range(1, len(d["time"])):
        if np.array_equal(d["goal_quat"][k], d["goal_quat"][k - 1]):
            continue
        if np.linalg.norm(d["qpos"][k, :3] - d["qpos"][k - 1, :3]) > 0.1:
            drops += 1
        elif angle(d["qpos"][k, 3:7], d["goal_quat"][k - 1]) < 0.4 + 1e-6:
            goals += 1
    return goals > 0, f"goals {goals}, drops {drops}"


def fr3_pick(d: dict) -> tuple[bool, str]:
    """Cube lifted above 5 cm, and resting within 5 cm of the goal (0.6, 0.4) at the end."""
    cube = d["qpos"][:, :3]
    dist, top = np.linalg.norm(cube[-1, :2] - [0.6, 0.4]), cube[:, 2].max()
    return bool(top > 0.05 and dist <= 0.05 and cube[-1, 2] < 0.03), (
        f"distance {dist:.3f} m, final z {cube[-1, 2]:.3f}, highest z {top:.3f}"
    )


def spot(d: dict) -> tuple[bool, str]:
    """The authors' success() at any time, with Spot standing at the end."""
    hit = np.flatnonzero(d["success"])
    first = f"{d['time'][hit[0]]:.1f} s" if hit.size else "never"
    return bool(hit.size and d["qpos"][-1, 2] > 0.35), (
        f"first success {first}, at the end {bool(d['success'][-1])}, body height {d['qpos'][-1, 2]:.2f} m"
    )


JUDGES = {
    "cartpole": cartpole,
    "cylinder_push": cylinder_push,
    "fr3_pick": fr3_pick,
    "spot_tire_upright": spot,
    "leap_cube": leap,
    "leap_cube_down": leap,
    "caltech_leap_cube": leap,
}

CRITERIA = {
    "cartpole": "pole within 0.2 rad of upright and cart within 0.2 m of the centre during the last 2 s",
    "cylinder_push": "cylinder within 0.3 m of the goal during the last second",
    "fr3_pick": "cube lifted above 5 cm, and at the end on the table within 0.05 m of the goal",
    "spot_tire_upright": "the task's own success() at any time, and Spot standing at the end",
    "leap_cube": "at least one goal orientation reached (0.4 rad); goals and drops are counted",
}
CRITERIA["leap_cube_down"] = CRITERIA["caltech_leap_cube"] = CRITERIA["leap_cube"]


def main() -> None:
    """Print one line per episode and one per group; optionally demand success of all planned episodes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--demo", action="store_true", help="print a PASS/FAIL line")
    args = parser.parse_args()
    groups = defaultdict(list)
    paths = sorted(args.folder.glob("*.npz"))
    print("Criteria (ours; the paper gives no success rates). 'hold' is the same task without planning.")
    for task in sorted({path.stem.split("-")[0] for path in paths}):
        print(f"  {task}: {CRITERIA[task]}")
    print()
    for path in paths:
        task, optimizer, seed, seconds, every = path.stem.split("-")
        with np.load(path) as data:
            d = dict(data)
        ok, text = JUDGES[task](d)
        plan = 1e3 * float(np.mean(d["plan_time"])) if len(d["plan_time"]) else float("nan")
        groups[(task, optimizer, seconds, every)].append(ok)
        print(
            f"{task:18s} {optimizer:5s} seed {seed} {seconds} {every}: {'ok  ' if ok else 'FAIL'} {text}; plan {plan:.1f} ms"
        )
    print()
    for key, oks in groups.items():
        print(f"[summary] {' '.join(key)}: {sum(oks)}/{len(oks)}")
    if args.demo:
        planned = [ok for key, oks in groups.items() if key[1] != "hold" for ok in oks]
        passed = bool(planned) and all(planned)
        print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'} ({sum(planned)}/{len(planned)} planned episodes solved)")
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
