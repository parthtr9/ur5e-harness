"""Measure the fingertips by letting the arm touch the calibrated table with closed jaws.

At each spot the tool points straight down, comes down until the wrist feels light
contact, lifts 5 mm, and comes down again very slowly. The flange's height over the
table at that second contact is how far the fingertips stick out.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .arm import MotionError
from .autocal import AutoViews, Workspace, bench_frame, inverse_kinematics, way_back
from .calibration import Calibration, CalibrationError
from .geometry import from_pose, inverse, to_pose, transform
from .pick import down_orientation

SPOTS = ((0.38, -0.08), (0.38, -0.24), (0.20, -0.10))     # on the board, clear of its taped seams and the brick
RIGHT_SPOTS = ((0.08, -0.08), (0.08, -0.24), (0.20, -0.10))   # the same, at the right arm's end
LIMITS = np.radians([60, 50, 100, 100, 100, 150])        # as for views, with more elbow to reach down
HOVER = 0.37                 # m, flange above the table
LOWEST = 0.14                # m, flange above the table: no gripper is this short, so give up there
FAST, SLOW = 0.015, 0.004    # m/s
FAST_FORCE, SLOW_FORCE = 10.0, 6.0      # N of change that counts as contact
SPREAD = 0.002               # m, the touches must agree this well


def hover_joints(ws: Workspace, cal: Calibration, xy) -> np.ndarray | None:
    """Joints for the tool straight down over a bench point, turned whichever way moves the wrist least."""
    bench, best = bench_frame(cal.T_base_board), None
    for yaw in np.radians(np.arange(0, 360, 20)):
        R = down_orientation(cal.T_base_table, np.array([1.0, 0, 0]), yaw)
        q = inverse_kinematics(transform(R, (bench @ np.r_[xy, HOVER, 1])[:3]), ws.start)
        if q is None or ws.problem(q, q):
            continue
        size = float(np.abs(q - ws.start).max() + 0.2 * np.abs(q - ws.start).sum())
        if best is None or size < best[0]:
            best = (size, q)
    return None if best is None else best[1]


def plan(ws: Workspace, cal: Calibration) -> list[list[np.ndarray]]:
    route, q = [], ws.start
    for xy in RIGHT_SPOTS if ws.zones.from_right else SPOTS:
        target = hover_joints(ws, cal, xy)
        stops = None if target is None else ws.connect(q, target)
        if stops is None:
            raise MotionError(f"no checked path to touch spot {xy}")
        route.append(stops)
        q = target
    if way_back(ws, route, q) is None:
        raise MotionError("no checked path back from the last touch spot")
    return route


class Toucher:
    def __init__(self, arm, cal: Calibration, T_flange_tcp: np.ndarray, speed: float = 0.25,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep):
        self.arm, self.cal, self.T_ft, self.log, self.sleep = arm, cal, T_flange_tcp, log, sleep
        self.mover = AutoViews(arm, None, T_flange_tcp, None, speed, log, sleep)
        self.up, self.origin = cal.T_base_table[:3, 2], cal.T_base_table[:3, 3]

    def flange(self) -> np.ndarray:
        return from_pose(self.arm.tcp_pose()) @ inverse(self.T_ft)

    def height(self) -> float:
        return float((self.flange()[:3, 3] - self.origin) @ self.up)

    def _line(self, T: np.ndarray, speed: float, wait: bool = True) -> None:
        self.arm.move_linear(to_pose(T @ self.T_ft), speed, wait=wait)

    def lift(self, by: float) -> None:
        self._line(transform(np.eye(3), self.up * by) @ self.flange(), 0.03)

    def down(self, speed: float, force: float, most: float) -> float:
        """Straight down until contact; returns the flange height there. most: how far it may go."""
        self.sleep(0.4)
        read = lambda: np.asarray(self.arm.rx.getActualTCPForce()[:3], float)
        rest = []
        for _ in range(20):
            rest.append(read())
            self.sleep(0.01)
        f0, touched, count, stamp = np.mean(rest, axis=0), False, 0, None
        self._line(transform(np.eye(3), -self.up * most) @ self.flange(), speed, wait=False)
        try:
            while self.arm.poll():
                new = self.arm.rx.getTimestamp()
                if new == stamp:                     # the same reading again proves nothing
                    self.sleep(0.002)
                    continue
                stamp = new
                count = count + 1 if np.linalg.norm(read() - f0) > force else 0
                if count >= 2:                       # two readings running: not a spike
                    touched = True
                    self.arm.stop()
                    break
                self.sleep(0.002)
        except BaseException:
            self.arm.stop()
            raise
        self.sleep(0.2)
        return self.height() if touched else math.nan

    def one(self) -> float:
        h0 = self.height()
        first = self.down(FAST, FAST_FORCE, h0 - LOWEST)
        if math.isnan(first):
            self.lift(h0 - self.height())
            raise MotionError("came all the way down without feeling the table; backed off")
        self.lift(0.005)
        second = self.down(SLOW, SLOW_FORCE, 0.010)
        self.lift(h0 - self.height())
        if math.isnan(second) or abs(second - first) > 0.004:
            raise MotionError(f"the two contacts disagree ({first * 1000:.1f}, {second * 1000:.1f} mm); backed off")
        return second / float(-(self.flange()[:3, 2] @ self.up))

    def run(self, ws: Workspace, route: list[list[np.ndarray]]) -> list[float]:
        lengths = []
        for i, stops in enumerate(route):
            for q in stops:
                self.mover.move(q)
            lengths.append(self.one())
            self.log(f"touch {i + 1}/{len(route)}: fingertips {lengths[-1] * 1000:.2f} mm past the flange")
        for q in way_back(ws, route, self.arm.joints()) or []:
            self.mover.move(q)
        return lengths


def accept(lengths: list[float]) -> float:
    if max(lengths) - min(lengths) > SPREAD or not 0.08 < min(lengths) <= max(lengths) < 0.33:
        raise CalibrationError(f"touches gave {[round(x * 1000, 1) for x in lengths]} mm; they should agree within "
                               f"{SPREAD * 1000:.0f} mm. Nothing saved")
    return float(np.median(lengths))
