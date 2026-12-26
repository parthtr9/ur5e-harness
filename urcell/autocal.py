"""Calibration views the arm takes by itself.

Planning good views needs the camera's place on the flange, which is what is being
measured. So it goes in two stages:

  wiggle   a few 8 to 15 deg wrist moves around where the arm already is. They need no
           geometry, only that the board is in view, and give a first solution.
  views    with that solution, tilted views around the board are planned and every
           path is checked against the zones below before the arm moves.

Zones are in the bench frame: origin at the board's first corner, x along its long
side (toward the left arm; the right arm is at the low end), y away from the overhead camera's pole, z up. They cover what is known to
be there (table, overhead camera pole, the other arm). They do not cover people.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .arm import JOINT_LIMIT, LimitError, LinkDropped, MotionError
from .calibration import View
from .geometry import angle_between, apply, from_pose, inverse, transform
from .kinematics import RADII, flange_pose, joint_line, joint_points
from .vision import BOARD, Optics, VisionError, find_board

WIGGLE = np.radians([[0, 0, 0], [8, 0, 0], [6, 6, 10], [0, 8, 0], [-6, 6, -10], [-8, 0, 0], [-6, -6, 10],
                     [0, -8, 0], [6, -6, -10], [0, 0, 15], [0, 0, -15],
                     [5, 0, 5], [0, 5, -12], [-4, -4, 0], [0, -5, 12], [-5, 4, 6]])       # wrist 1, 2, 3
FORCE_LIMIT = 25.0            # N of change while moving that means "touched something"
MAX_FROM_START = np.radians([60, 50, 60, 100, 100, 150])      # keeps the arm's shape and the cables' wrap
MAX_STEP = math.radians(75)   # largest joint change in one move
GRIPPER_ROW = 0.55            # below this fraction of the image the gripper hides the board


def bench_frame(T_base_board: np.ndarray) -> np.ndarray:
    """T_base_bench. The board's own z points into the table, so turn it over about x."""
    if T_base_board[2, 2] > 0:
        raise LimitError("the board appears upside down; the first solution is wrong")
    return T_base_board @ np.diag([1.0, -1, -1, 1])


@dataclass
class Zones:
    pole: np.ndarray                       # (x, y): the overhead camera stands on it
    pole_radius: float = 0.12
    clearance: float = 0.12                # tool and wrist above the table
    other_arm_x: float = -0.10             # nothing goes past this toward the other arm...
    other_arm_high_x: float = 0.22         # ...and at the height of its gripper, not past this
    other_arm_z: float = 0.75
    people_y: float = 0.25                 # tool and wrist stay this side of the table's far edge
    ceiling: float = 1.20
    from_right: bool = False               # this is the right arm: the other one is at high x, parked at its home

    def violation(self, q: np.ndarray, T_bench_base: np.ndarray, tool: np.ndarray) -> str | None:
        """Why configuration q is not allowed, or None. tool: (N, 4) spheres x, y, z, r in the flange frame."""
        joints = joint_points(q)
        chain = np.vstack([[0, 0, 0], joints])
        F = flange_pose(q)
        t = apply(F, tool[:, :3])
        base = np.vstack([a + (b - a) * s for a, b in zip(chain[1:-1], chain[2:]) for s in np.linspace(0, 1, 6)])
        links = np.r_[np.repeat(np.maximum(RADII[:-1], RADII[1:]), 6)]
        # the tool against the arm's own upper arm, forearm and base column
        for a, b, r in ((chain[0], chain[1], 0.09), (chain[1], chain[2], 0.075), (chain[2], chain[3], 0.07)):
            s = np.clip((t - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            gap = np.linalg.norm(t - (a + s[:, None] * (b - a)), axis=1) - tool[:, 3] - r
            if gap.min() < 0.03:
                return "the tool comes too close to the arm itself"
        p = apply(T_bench_base, np.vstack([base, t]))
        r = np.r_[links, tool[:, 3]]
        wrist = np.r_[np.arange(len(base)) >= 18, np.ones(len(t), bool)]
        if np.any(p[wrist, 2] - r[wrist] < self.clearance):
            return "too close to the table"
        if np.any(p[:, 2] + r > self.ceiling):
            return "too high"
        if np.any(np.linalg.norm(p[:, :2] - self.pole, axis=1) - r < self.pole_radius):
            return "too close to the overhead camera's pole"
        low = p[:, 0] - r
        if self.from_right:
            high = p[:, 0] + r
            if np.any(high > self.other_arm_x) or np.any(high[p[:, 2] + r > self.other_arm_z] > self.other_arm_high_x):
                return "too close to the other arm"
        elif np.any(low < self.other_arm_x) or np.any(low[p[:, 2] + r > self.other_arm_z] < self.other_arm_high_x):
            return "too close to the other arm"
        if np.any(p[wrist, 1] + r[wrist] > self.people_y):
            return "over the edge where people stand"
        return None


PARKED_LEFT_X = 0.72         # m: the left arm upright at its home stands past x = 0.87, so this leaves 15 cm
PARKED_LEFT_HIGH_X = 0.45    # m: but up at the height of its level gripper


def zones_for(T_base_board: np.ndarray, pole: np.ndarray, **kw) -> Zones:
    """The zones for whichever arm this is, told by which end of the board its base is at."""
    base_x = inverse(bench_frame(T_base_board))[0, 3]
    if base_x > BOARD.corners[:, 0].mean():
        return Zones(pole, **kw)
    return Zones(pole, other_arm_x=PARKED_LEFT_X, other_arm_high_x=PARKED_LEFT_HIGH_X, from_right=True, **kw)


def tool_spheres(T_flange_cam: np.ndarray, tool_length: float) -> np.ndarray:
    c = T_flange_cam[:3, 3]
    return np.array([[0, 0, tool_length * 0.35, 0.06], [0, 0, tool_length * 0.75, 0.055], [0, 0, tool_length, 0.03],
                     [*(c * 0.5), 0.05], [*c, 0.05]])


def inverse_kinematics(T: np.ndarray, near: np.ndarray, steps: int = 60) -> np.ndarray | None:
    """Nominal UR5e joints for a flange pose, starting from near. Within a few mm of the real arm: enough for viewpoints."""
    q = np.array(near, float)

    def err(q):
        F = flange_pose(q)
        R = T[:3, :3] @ F[:3, :3].T
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.trace(R) < 1.0:                              # over 90 deg away: keep the direction, full length
            w = w / max(np.linalg.norm(w), 1e-9)
        return np.r_[T[:3, 3] - F[:3, 3], 0.3 * w]
    for _ in range(steps):
        e = err(q)
        if np.linalg.norm(e) < 2e-4:
            return q
        J = np.column_stack([(err(q + d) - e) / 1e-6 for d in 1e-6 * np.eye(6)])
        dq = -np.linalg.solve(J.T @ J + 1e-5 * np.eye(6), J.T @ e)
        q += dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
    return None


def visible(T_cam_board: np.ndarray, optics: Optics) -> int:
    p = apply(T_cam_board, BOARD.corners)
    if np.any(p[:, 2] < 0.1):
        return 0
    uv = p[:, :2] / p[:, 2:] * [optics.fx, optics.fy] + [optics.cx, optics.cy]
    ok = (uv > 25).all(1) & (uv[:, 0] < optics.width - 25) & (uv[:, 1] < optics.height * GRIPPER_ROW)
    return int(ok.sum())


class Workspace:
    """Bundles what a path check needs once a first solution exists."""

    def __init__(self, T_flange_cam, T_base_board, zones: Zones, q_start: np.ndarray, tool_length: float,
                 limits: np.ndarray = MAX_FROM_START, max_step: float = MAX_STEP):
        self.limits, self.max_step = limits, max_step
        self.X, self.B, self.zones, self.start = T_flange_cam, T_base_board, zones, np.asarray(q_start, float)
        self.T_bench_base = inverse(bench_frame(T_base_board))
        self.tool = tool_spheres(T_flange_cam, tool_length)
        self.own: Callable[[np.ndarray], str | None] | None = None       # Scene.alone: the arm against itself

    def problem(self, q0: np.ndarray, q1: np.ndarray) -> str | None:
        if np.any(np.abs(q1 - self.start) > self.limits):
            return "too far from the starting shape"
        if np.any(np.abs(q1) > JOINT_LIMIT):
            return "beyond a joint's +-360 degrees"
        step = float(np.max(np.abs(q1 - q0)))
        if step > self.max_step:
            return "too large a joint move"
        path = joint_line(q0, q1, max(2, int(step / math.radians(2)) + 1))
        for q in path:
            why = self.zones.violation(q, self.T_bench_base, self.tool)
            if why:
                return why
        return self.own(np.array(path)) if self.own else None

    def connect(self, q0: np.ndarray, q1: np.ndarray, tries: int = 250) -> list[np.ndarray] | None:
        """Stops from q0 to q1 (q1 included), every leg checked: straight, or by way of one point in between."""
        if self.problem(q0, q1) is None:
            return [q1]
        if self.problem(q1, q1) or self.problem(q0, q0):
            return None                                    # no way round helps if an end isn't allowed
        rng = np.random.default_rng(0)                     # the same plan every time
        best = None
        for _ in range(tries):
            via = q0 + rng.uniform(0, 1) * (q1 - q0) + np.r_[rng.uniform(-0.45, 0.45, 4), 0, 0]
            size = np.abs(via - q0).max() + np.abs(q1 - via).max()
            if (best is None or size < best[0]) and self.problem(q0, via) is None and self.problem(via, q1) is None:
                best = (size, via)
        return None if best is None else [best[1], q1]


def candidates(ws: Workspace, optics: Optics) -> list[tuple[np.ndarray, np.ndarray]]:
    """(joints, T_base_cam) for reachable, collision-free views around the board."""
    bench = bench_frame(ws.B)
    centre = (inverse(bench) @ ws.B @ np.r_[BOARD.corners.mean(0), 1])[:3]
    now = inverse(bench) @ flange_pose(ws.start) @ ws.X
    ray = optics.rays([[optics.cx, 0.30 * optics.height]])[0]          # aim the board above the gripper in the image
    ray /= np.linalg.norm(ray)
    out = []
    flat = np.array([now[0, 0], now[1, 0], 0]) / np.hypot(now[0, 0], now[1, 0])
    for tilt in (0, 14, 25, 35):
        for az in (range(0, 360, 45) if tilt else (0,)):
            for spin in (0, -35, 35, -70, 70):
                for dist in (0.60, 0.48):
                    a, s = math.radians(az), math.radians(spin)
                    d = -np.array([math.sin(math.radians(tilt)) * math.cos(a), math.sin(math.radians(tilt)) * math.sin(a),
                                   math.cos(math.radians(tilt))])          # viewing direction
                    x = np.array([math.cos(s) * flat[0] - math.sin(s) * flat[1], math.sin(s) * flat[0] + math.cos(s) * flat[1], 0])
                    x -= d * (x @ d)
                    x /= np.linalg.norm(x)
                    W = np.column_stack([x, np.cross(d, x), d])
                    px = np.array([1.0, 0, 0]) - ray * ray[0]
                    px /= np.linalg.norm(px)
                    R = W @ np.column_stack([px, np.cross(ray, px), ray]).T
                    C = bench @ transform(R, centre - d * dist)
                    if visible(inverse(C) @ ws.B, optics) < 24:
                        continue
                    q = inverse_kinematics(C @ inverse(ws.X), ws.start)
                    if q is None or ws.problem(q, q):
                        continue
                    out.append((q, C))
    return out


def choose_route(ws: Workspace, views, count: int, q_now: np.ndarray) -> list[list[np.ndarray]]:
    """Views as different in angle as possible, in an order whose every move is allowed.
    Each entry is the stops leading to one view; the view is its last stop."""
    if not views:
        return []
    axis = [C[:3, :3] for _, C in views]
    picked = [int(np.argmax([angle_between(R, axis[0]) for R in axis]))]
    gap = np.array([angle_between(R, axis[picked[0]]) for R in axis])
    while len(picked) < min(count + 6, len(views)):
        k = int(np.argmax(gap))
        if gap[k] < math.radians(6):
            break
        picked.append(k)
        gap = np.minimum(gap, [angle_between(R, axis[k]) for R in axis])
    route, q, left = [], np.asarray(q_now, float), list(picked)
    while left and len(route) < count:
        left.sort(key=lambda k: float(np.max(np.abs(views[k][0] - q))))
        for k in left:
            if ws.problem(q, views[k][0]) is None:
                q = views[k][0]
                route.append([q])
                left.remove(k)
                break
        else:                                              # nothing straight ahead: try going round
            for k in left:
                stops = ws.connect(q, views[k][0])
                if stops:
                    q = views[k][0]
                    route.append(stops)
                    left.remove(k)
                    break
            else:
                break
    return route


def way_back(ws: Workspace, route: list[list[np.ndarray]], q: np.ndarray) -> list[np.ndarray] | None:
    """Checked stops from q to the start: directly, or to the first view and out the way the arm came in."""
    direct = ws.connect(q, ws.start)
    if direct or not route:
        return direct
    for stops in route:
        entry = ws.connect(q, stops[-1])
        out = [*reversed(route[0][:-1]), ws.start] if stops is route[0] else ws.connect(stops[-1], ws.start)
        if entry and out and not any(ws.problem(a, b) for a, b in zip([stops[-1], *out], out)):
            return entry + out
    return None


class AutoViews:
    def __init__(self, arm, camera, T_flange_tcp: np.ndarray, on_view: Callable, speed: float = 0.25,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep):
        self.arm, self.camera, self.T_tf = arm, camera, inverse(T_flange_tcp)
        self.on_view, self.v, self.log, self.sleep = on_view, speed, log, sleep

    def move(self, q: np.ndarray) -> None:
        for _ in range(3):
            try:
                return self._move(q)
            except LinkDropped as e:       # it stopped on the checked line to q, so the rest of it is checked too
                self.log(f"  {e}. Carrying on")
                self.sleep(0.5)
        raise MotionError("the connection keeps dropping; stopped")

    def _felt(self) -> np.ndarray:
        """Force in the hand's own frame. The sensor's zero is off by up to 22 N there (measured 2026-12-23); in the base
        frame that error turns with the hand and looked like 26 N of touch on the way home."""
        return flange_pose(self.arm.joints())[:3, :3].T @ np.asarray(self.arm.rx.getActualTCPForce()[:3])

    def _move(self, q: np.ndarray) -> None:
        f0 = self._felt()
        self.arm.move_joints(q, self.v, 0.5, wait=False)
        try:
            while self.arm.poll():
                f = float(np.linalg.norm(self._felt() - f0))
                if f > FORCE_LIMIT:
                    raise MotionError(f"felt {f:.0f} N while moving; stopped where it is")
                self.sleep(0.005)
        except BaseException:
            self.arm.stop()
            raise

    def capture(self) -> View | None:
        self.sleep(0.6)
        q = self.arm.joints()
        image = self.camera.frame()
        T = from_pose(self.arm.tcp_pose()) @ self.T_tf
        if np.max(np.abs(self.arm.joints() - q)) > 0.0005:
            self.log("  skipped: the arm was still moving")
            return None
        try:
            s = find_board(image, self.camera.optics, min_corners=16)
        except VisionError as e:
            self.log(f"  skipped: {e}")
            return None
        v = View(T, s.ids, s.uv)
        self.on_view(image, v, q)
        return v

    def wiggle(self) -> list[View]:
        start, views = self.arm.joints(), []
        targets = [start + np.r_[0, 0, 0, d] for d in WIGGLE]
        for q in targets:
            self.arm.check_move(q, self.v)                 # all of them before the first
        try:
            for i, q in enumerate(targets):
                self.log(f"wiggle {i + 1}/{len(targets)}")
                if i:
                    self.move(q)
                v = self.capture()
                if v:
                    views.append(v)
                elif i == 0:
                    raise LimitError("the board isn't visible from where the arm is now")
        finally:
            if self.arm.has_control and not self.arm.moving:
                self.move(start)
        return views

    def run(self, ws: Workspace, route: list[list[np.ndarray]]) -> list[View]:
        views = []
        for i, stops in enumerate(route):
            now = self.arm.joints()
            if any(ws.problem(a, b) for a, b in zip([now, *stops], stops)):
                stops = ws.connect(now, stops[-1])         # an earlier view was skipped
            if not stops:
                self.log(f"view {i + 1}/{len(route)} left out: no checked path to it")
                continue
            self.log(f"view {i + 1}/{len(route)}: largest joint move "
                     f"{math.degrees(max(np.max(np.abs(b - a)) for a, b in zip([now, *stops], stops))):.0f} deg")
            for q in stops:
                self.move(q)
            v = self.capture()
            if v:
                views.append(v)
        back = way_back(ws, route, self.arm.joints())
        if back is None:
            self.log("no checked path back to the start; staying at the last view")
        for q in back or []:
            self.move(q)
        return views
