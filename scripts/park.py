"""Both arms down to a low, folded resting pose, or back home:  python scripts/park.py box | home

The elbow stays at 140 deg and the hand 14 cm off the arm's own body. Never use the old pose `folded` (elbow 162 deg): there the
tool presses on the arm; it knocked the right wrist camera on 2026-12-24."""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from urcell.arm import open_cell
from urcell.poses import REAL_FILE, PoseStore


def main(where: str) -> None:
    poses = PoseStore(REAL_FILE)
    with open_cell(["left", "right"], control=True, sim=False) as cell:
        if any(a.guard is None for a in cell):
            sys.exit("no collision guard; not moving")
        start = "home" if where == "box" else "box"
        for n in ("left", "right"):
            if np.abs(cell[n].joints() - poses.get(n, start)).max() > 0.03:
                sys.exit(f"{n} isn't in its {start} pose; not moving")
        for n in ("right", "left") if where == "box" else ("left", "right"):
            arm, home, box = cell[n], poses.get(n, "home"), poses.get(n, "box")
            upright = home.copy()
            upright[0] = box[0]
            for goal in (upright, box) if where == "box" else (upright, home):
                arm.move_joints(goal, 0.25, 0.4)
            print(time.strftime("%H:%M:%S "), f"{n}: {where}, off by {math.degrees(np.abs(arm.joints() - poses.get(n, where)).max()):.2f} deg", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["box"], ["home"]):
        sys.exit(__doc__)
    main(sys.argv[1])
