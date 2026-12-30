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
from .kinematics import RADII, chain, chains, flange_pose, joint_line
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
        return next(iter(self.first_violation(np.atleast_2d(q), T_bench_base, tool)), (0, None))[1]

    def first_violation(self, qs: np.ndarray, T_bench_base: np.ndarray, tool: np.ndarray) -> list[tuple[int, str]]:
        """[(index, why)] of the first of many configurations (N, 6) that is not allowed, or []."""
        bad = self.violations(qs, T_bench_base, tool)
        k = int(np.argmax(bad.any(0)))                     # the first with anything wrong
        return [(k, WHY[int(np.argmax(bad[:, k]))])] if bad[:, k].any() else []

    def violations(self, qs: np.ndarray, T_bench_base: np.ndarray, tool: np.ndarray) -> np.ndarray:
        """(6, N): which of WHY is wrong with each configuration."""
        o, _, R = chains(qs)                               # o: the base, then the joints and the flange
        t = tool[:, :3] @ R.transpose(0, 2, 1) + o[:, 6, None]
        # the tool against the arm's own upper arm, forearm and base column
        a, d = o[:, None, :3], (o[:, 1:4] - o[:, :3])[:, None]
        v = t[:, :, None] - a
        along = np.clip((v * d).sum(-1) / (d * d).sum(-1), 0, 1)
        v -= along[..., None] * d
        own = (np.sqrt((v * v).sum(-1)) - tool[:, 3, None] - _OWN_R).min((1, 2)) < 0.03
        links = o[:, 1:6, None] + (o[:, 2:7] - o[:, 1:6])[:, :, None] * _SIXTHS
        p = np.concatenate([links.reshape(len(o), 30, 3), t], 1) @ T_bench_base[:3, :3].T + T_bench_base[:3, 3]
        r = np.r_[_LINK_R, tool[:, 3]]                     # from 18 on it is wrist and tool
        x, y, top = p[..., 0], p[..., 1], p[..., 2] + r
        if self.from_right:
            high = x + r
            other = (high > self.other_arm_x).any(1) | ((high > self.other_arm_high_x) & (top > self.other_arm_z)).any(1)
        else:
            low = x - r
            other = (low < self.other_arm_x).any(1) | ((low < self.other_arm_high_x) & (top > self.other_arm_z)).any(1)
        return np.stack([own, (p[:, 18:, 2] - r[18:] < self.clearance).any(1), (top > self.ceiling).any(1),
                         (np.hypot(x - self.pole[0], y - self.pole[1]) - r < self.pole_radius).any(1), other,
                         (y[:, 18:] + r[18:] > self.people_y).any(1)])


WHY = ("the tool comes too close to the arm itself", "too close to the table", "too high", "too close to the overhead camera's pole",
       "too close to the other arm", "over the edge where people stand")
_OWN_R = np.array([0.09, 0.075, 0.07])
_SIXTHS = np.linspace(0, 1, 6)[:, None]
_LINK_R = np.repeat(np.maximum(RADII[:-1], RADII[1:]), 6)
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
    """Nominal UR5e joints for a flange pose, starting from near. Within a few mm of the real arm: enough for viewpoints.
    72% of a build's planning was in here (2026-12-29), so it is in plain numbers with the exact derivatives instead of differences."""
    q = [float(x) for x in near]
    (ta, tb, tc, tx), (td, te, tf, ty), (tg, th, ti, tz) = np.asarray(T, float)[:3].tolist()
    for _ in range(steps):
        frames, (a, b, c, d, e, f, g, h, i) = chain(q)
        x, y, z = frames[6][0]
        # R = wanted @ now.T, how far there is still to turn; w = its axis times sin of the angle
        r00, r01, r02 = ta * a + tb * b + tc * c, ta * d + tb * e + tc * f, ta * g + tb * h + tc * i
        r10, r11, r12 = td * a + te * b + tf * c, td * d + te * e + tf * f, td * g + te * h + tf * i
        r20, r21, r22 = tg * a + th * b + ti * c, tg * d + th * e + ti * f, tg * g + th * h + ti * i
        wx, wy, wz = 0.5 * (r21 - r12), 0.5 * (r02 - r20), 0.5 * (r10 - r01)
        far = r00 + r11 + r22 < 1.0                        # over 90 deg away: keep the direction, full length
        size = math.sqrt(wx * wx + wy * wy + wz * wz)
        if far:
            big = max(size, 1e-9)
            wx, wy, wz = wx / big, wy / big, wz / big
        ex, ey, ez = tx - x, ty - y, tz - z
        if math.sqrt(ex * ex + ey * ey + ez * ez + 0.09 * (wx * wx + wy * wy + wz * wz)) < 2e-4:
            return np.array(q)
        rows = []                                          # one per joint: how that error changes with it
        for (ox, oy, oz), (ax, ay, az) in frames[:6]:
            lx, ly, lz = x - ox, y - oy, z - oz
            # turning the hand by a turns R by -R [a]x
            m21, m12 = -(r20 * -az + r22 * ax), -(r10 * ay - r11 * ax)
            m02, m20 = -(r00 * ay - r01 * ax), -(r21 * az - r22 * ay)
            m10, m01 = -(r11 * az - r12 * ay), -(r00 * -az + r02 * ax)
            ux, uy, uz = 0.5 * (m21 - m12), 0.5 * (m02 - m20), 0.5 * (m10 - m01)
            if far and size > 1e-9:
                k = ux * wx + uy * wy + uz * wz
                ux, uy, uz = (ux - k * wx) / size, (uy - k * wy) / size, (uz - k * wz) / size
            elif far:
                ux, uy, uz = ux / 1e-9, uy / 1e-9, uz / 1e-9
            rows.append((-(ay * lz - az * ly), -(az * lx - ax * lz), -(ax * ly - ay * lx), 0.3 * ux, 0.3 * uy, 0.3 * uz))
        J = np.array(rows)                                 # transposed already
        dq = np.linalg.solve(J @ J.T + _DAMP, J @ np.array((ex, ey, ez, 0.3 * wx, 0.3 * wy, 0.3 * wz)))
        dq = dq.tolist()
        k = -min(1.0, 0.3 / max(max(map(abs, dq)), 1e-9))
        q = [u + k * v for u, v in zip(q, dq)]
    return None


_DAMP = 1e-5 * np.eye(6)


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
        bad = self.zones.first_violation(path if step else path[:1], self.T_bench_base, self.tool)
        if bad:
            return bad[0][1]
        return self.own(np.array(path)) if self.own else None

    def connect(self, q0: np.ndarray, q1: np.ndarray, tries: int = 250) -> list[np.ndarray] | None:
        """Stops from q0 to q1 (q1 included), every leg checked: straight, or by way of one point in between."""
        if self.problem(q0, q1) is None:
            return [q1]
        if self.problem(q1, q1) or self.problem(q0, q0):
            return None                                    # no way round helps if an end isn't allowed
        rng = np.random.default_rng(0)                     # the same plan every time
        vias = np.array([q0 + rng.uniform(0, 1) * (q1 - q0) + np.r_[rng.uniform(-0.45, 0.45, 4), 0, 0] for _ in range(tries)])
        size = np.abs(vias - q0).max(1) + np.abs(q1 - vias).max(1)
        ok = ~self.zones.violations(vias, self.T_bench_base, self.tool).any(0)          # all at once: most of them end here
        for k in np.argsort(size, kind="stable"):          # the shortest way first, so the first that is clear is the one
            if ok[k] and self.problem(q0, vias[k]) is None and self.problem(vias[k], q1) is None:
                return [vias[k], q1]
        return None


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
