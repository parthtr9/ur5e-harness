"""One arm picks up the brick and hands it to the other: `ur handover`.

The giver grips one end of the brick from straight above, leaving the other end free, and
holds it level between the arms. The taker comes in leaning LEAN outward, so the two wrists
have room, and closes on the free end. Only when its jaws measure the brick's width does the
giver open, back straight out and go home. The taker then lays the brick down on its own side.

Positions are in the bench frame both calibrations share. The whole thing is planned against
the collision map before the first move, and the second half again once the brick is in the
giver's hand. If the taker misses, the giver puts the brick back where it was.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .autocal import AutoViews, bench_frame, inverse_kinematics
from .calibration import away_from_camera
from .collision import Scene, line as joint_path
from .geometry import apply, inverse, transform
from .kinematics import flange_pose, lowest_on_path
from .pick import DESCEND_SPEED, HOVER, STROKE, TIP_CLEARANCE, PickError, Picker
from .vision import VisionError

OFFSET = 0.075                 # m from the brick's middle to each hand
LEAN = math.radians(25)        # the taker's tilt outward; more would push its camera into the table at the end
GRIP_UP = TIP_CLEARANCE + 0.010 * math.sin(LEAN)        # taker's fingertips over the brick's underside, tilt allowed for
BACK = 0.10                    # m each hand comes in and backs out along its own fingers
MAX_SKEW = math.radians(6)      # how crooked the brick may sit in the giver's hand
SAME_WIDTH = 0.0012            # m, how closely both hands must agree on the brick's width before one lets go
GAP = 0.045                    # m the arms keep from each other during the exchange
STOP = 0.025
MIDDLE = [(x, y, 0.25) for x, y in ((0.27, -0.05), (0.34, -0.05), (0.20, -0.05), (0.27, -0.12), (0.34, -0.12), (0.20, -0.12))]
ANGLES = (0, 20, -20, 40, -40, 60, -60)                  # of the held brick, deg from the bench's x
DOWN = {"left": ((0.50, -0.15), (0.45, -0.12), (0.52, -0.20), (0.45, -0.20)),
        "right": ((0.05, -0.15), (0.00, -0.12), (0.10, -0.20), (0.05, -0.20))}
REACH = math.radians(345)      # joints turn +-360


class HandoverError(PickError):
    pass


def hand(along: np.ndarray, tip_length: float, tip: np.ndarray, out: np.ndarray, lean: float = 0.0) -> np.ndarray:
    """T_bench_flange with the fingertips at tip, the free end of a gripped brick toward `out` (level, unit),
    and the tool pointing down, tilted so that its top leans the other way."""
    u, z = np.asarray(out, float), np.array([0.0, 0, -1])
    z, u = math.cos(lean) * z + math.sin(lean) * u, math.cos(lean) * u - math.sin(lean) * z
    F = np.column_stack([along, np.cross([0, 0, 1.0], along), [0, 0, 1.0]])
    R = np.column_stack([u, np.cross(z, u), z]) @ F.T
    return transform(R, np.asarray(tip) - R @ [0, 0, tip_length])


def solutions(T_base_flange: np.ndarray, near: np.ndarray, start: np.ndarray) -> list[np.ndarray]:
    """Different joint solutions, least movement from near first."""
    found = []
    turns = ([0] * 6, [0, 0, 0, 0, 0, 90], [0, 0, 0, 0, 0, -90], [0, 0, 0, 0, 0, 180], [40, 0, 0, 0, 0, 40],
             [-40, 0, 0, 0, 0, -40], [0, -20, 60, -40, 0, 0])
    for q0, d in [(near, turns[0])] + [(start, d) for d in turns]:
        q = inverse_kinematics(T_base_flange, q0 + np.radians(d), 35)
        if q is None:
            continue
        q = near + ((q - near + np.pi) % (2 * np.pi) - np.pi)
        q = np.where(q > REACH, q - 2 * np.pi, np.where(q < -REACH, q + 2 * np.pi, q))
        if np.abs(q).max() < REACH and not any(np.abs(q - x).max() < 0.05 for x in found):
            found.append(q)
    return sorted(found, key=lambda q: float(np.abs(q - near).max()))


@dataclass
class Plan:
    middle: np.ndarray                  # the brick's centre at the exchange, bench frame
    out: np.ndarray                     # unit direction along the brick, giver to taker
    give: list[np.ndarray]              # the giver's stops from holding the brick up to the exchange
    enter: list[np.ndarray]             # the taker's stops from home to BACK short of the brick
    take: np.ndarray                    # its joints with the fingers on the brick
    down: list[np.ndarray]              # its stops from there to HOVER above the place to put it
    laid: np.ndarray                    # joints with the brick on the table
    place: tuple[float, float]


class Planner:
    """Joint paths for the exchange, checked on the collision map and against the table."""

    def __init__(self, scene: Scene, along: dict[str, np.ndarray], starts: dict[str, np.ndarray], homes: dict[str, np.ndarray],
                 floors: dict[str, tuple[float, float]], length: float):
        self.scene, self.along, self.starts, self.homes, self.floors, self.length = scene, along, starts, homes, floors, length

    def base(self, name: str, T_bench_flange: np.ndarray) -> np.ndarray:
        return inverse(self.scene.bases[name]) @ T_bench_flange

    def clear(self, name: str, a: np.ndarray, b: np.ndarray, other: str, q_other: np.ndarray, gap: float = GAP) -> bool:
        path = joint_path(a, b)
        height, tool = self.floors[name]
        if np.abs(b - a).max() > math.radians(170) or lowest_on_path(path, tool)[0] < height + 0.005:
            return False
        return self.scene.trouble({name: path, other: q_other}, gap, every=True) is None

    def way(self, name: str, a: np.ndarray, b: np.ndarray, other: str, q_other: np.ndarray, tries: int = 60) -> list[np.ndarray] | None:
        """Straight, by the arm's usual start pose, or by one point in between."""
        if self.clear(name, a, b, other, q_other):
            return [b]
        s = self.starts[name]
        if self.clear(name, a, s, other, q_other) and self.clear(name, s, b, other, q_other):
            return [s, b]
        rng = np.random.default_rng(0)
        for _ in range(tries):
            via = a + rng.uniform(0, 1) * (b - a) + np.r_[rng.uniform(-0.5, 0.5, 4), 0, 0]
            if self.clear(name, a, via, other, q_other) and self.clear(name, via, b, other, q_other):
                return [via, b]
        return None

    def straight(self, name: str, q: np.ndarray, T_from: np.ndarray, T_to: np.ndarray, other: str, q_other: np.ndarray) -> np.ndarray | None:
        """Joints along a straight line without turning, or None if it can't be done smoothly or comes too close."""
        path = [q]
        for s in np.linspace(0, 1, 7)[1:]:
            T = T_to.copy()
            T[:3, 3] = T_from[:3, 3] + s * (T_to[:3, 3] - T_from[:3, 3])
            k = inverse_kinematics(self.base(name, T), path[-1])
            if k is None or np.abs(k - path[-1]).max() > 0.35:
                return None
            path.append(k)
        path = np.array(path)
        return path if self.scene.trouble({name: path, other: q_other}, GAP, every=True) is None else None

    def brick(self, name: str, q: np.ndarray, middle: np.ndarray, out: np.ndarray) -> np.ndarray:
        """The brick's two ends in this arm's flange frame, for the collision map."""
        ends = middle + np.array([[-0.5], [0.5]]) * self.length * out
        return apply(inverse(self.scene.bases[name] @ flange_pose(q)), ends)

    def taker(self, name: str, middle: np.ndarray, out: np.ndarray, up: float = 0.0) -> np.ndarray:
        """T_bench_flange of the leaning hand on a level brick; up: backed off along its fingers."""
        tip = middle + OFFSET * out + [0, 0, GRIP_UP]        # middle: on the brick's underside
        T = hand(self.along[name], self.scene.tools[name].tip, tip, -out, LEAN)
        T[:3, 3] -= up * T[:3, 2]
        return T

    def plan(self, giver: str, taker: str, q_held: np.ndarray, deadline: float = 40.0) -> Plan:
        """q_held: the giver's joints, brick in hand and lifted, held `OFFSET` from its middle."""
        t0, why = time.monotonic(), "no position both arms can reach"
        toward = 1.0 if self.scene.bases[taker][0, 3] > self.scene.bases[giver][0, 3] else -1.0
        tools = self.scene.tools
        saved = {n: tools[n].held for n in tools}
        try:
            for deg, middle in itertools.product(ANGLES, MIDDLE):
                if time.monotonic() - t0 > deadline:
                    why += " in the time allowed"
                    break
                out = toward * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
                middle = np.array(middle)
                self.scene.touching.clear()
                tip = middle - OFFSET * out + [0, 0, TIP_CLEARANCE]
                T_give = hand(self.along[giver], tools[giver].tip, tip, out)
                for q_give in solutions(self.base(giver, T_give), q_held, self.starts[giver])[:2]:
                    tools[taker].held = None
                    tools[giver].held = self.brick(giver, q_give, middle, out)
                    self.scene.touching.clear()
                    give = self.way(giver, q_held, q_give, taker, self.homes[taker])
                    if give is None:
                        why = "no clear way to the middle for the giving arm"
                        continue
                    self.scene.let_touch(taker, giver)
                    T_in, T_take = self.taker(taker, middle, out, BACK), self.taker(taker, middle, out)
                    for q_in in solutions(self.base(taker, T_in), self.starts[taker], self.starts[taker])[:3]:
                        enter = self.way(taker, self.homes[taker], q_in, giver, q_give)
                        if enter is None:
                            why = "no clear way in for the taking arm"
                            continue
                        slide = self.straight(taker, q_in, T_in, T_take, giver, q_give)
                        if slide is None:
                            why = "the taking arm can't close in on the brick"
                            continue
                        T_off = T_give.copy()
                        T_off[2, 3] += BACK
                        tools[giver].held, tools[taker].held = None, self.brick(taker, slide[-1], middle, out)
                        self.scene.let_touch(giver, taker)
                        leave = self.straight(giver, q_give, T_give, T_off, taker, slide[-1])
                        home = None if leave is None else self.way(giver, leave[-1], self.homes[giver], taker, slide[-1])
                        lay = None if home is None else self.lay(taker, slide[-1], giver)
                        if lay is None:
                            why = "no clear way out and down after the exchange"
                            tools[taker].held, tools[giver].held = None, self.brick(giver, q_give, middle, out)
                            continue
                        return Plan(middle, out, give, enter, slide[-1], *lay)
        finally:
            for n in tools:
                tools[n].held = saved[n]
            self.scene.touching.clear()
        raise HandoverError(f"can't plan the handover from here: {why}")

    def lay(self, taker: str, q_take: np.ndarray, giver: str):
        """(stops to above the place, joints on the table, place) for the taker, the giver at home."""
        for (x, y), deg in itertools.product(DOWN[taker], (0, 30, -30, 60, -60, 90, -90)):
            sign = 1.0 if taker == "left" else -1.0
            out = sign * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
            T_down = self.taker(taker, np.array([x, y, 0.002]), out)
            T_up = T_down.copy()
            T_up[2, 3] += HOVER
            for q_up in solutions(self.base(taker, T_up), q_take, self.starts[taker])[:2]:
                down = self.straight(taker, q_up, T_up, T_down, giver, self.homes[giver])
                stops = None if down is None else self.way(taker, q_take, q_up, giver, self.homes[giver], tries=15)
                if stops:
                    return stops, down[-1], (x, y)
        return None


class Handover:
    def __init__(self, giver: Picker, taker: Picker, planner: Planner, guard, speed: float = 0.25,
                 log: Callable[[str], None] = print, photo: Callable[[str], None] = lambda name: None,
                 sleep: Callable[[float], None] = time.sleep):
        self.g, self.t, self.planner, self.guard, self.log, self.photo, self.sleep = giver, taker, planner, guard, log, photo, sleep
        self.giver, self.taker = giver.arm.name, taker.arm.name
        self.movers = {p.arm.name: AutoViews(p.arm, None, np.eye(4), None, speed, log, sleep) for p in (giver, taker)}
        self.scene = guard.scene

    def go(self, name: str, stops) -> None:
        for q in stops:
            self.movers[name].move(q)

    def home(self, name: str) -> None:
        other = self.taker if name == self.giver else self.giver
        arm = {self.giver: self.g, self.taker: self.t}[name].arm
        q_other = {self.giver: self.g, self.taker: self.t}[other].arm.joints()
        stops = self.planner.way(name, arm.joints(), self.planner.homes[name], other, q_other, tries=200)
        if stops is None:
            raise HandoverError(f"no clear way home for {name}; it stays where it is")
        self.go(name, stops)

    def rehearse(self) -> None:
        """Before anything moves: find the brick and plan everything as if the pick had gone to plan."""
        from .pick import grasp_flange
        b = self.g.find()
        up = transform(np.eye(3), self.g.cal.T_base_table[:3, 2] * HOVER)
        why = None
        for T in grasp_flange(self.g.cal, b, flange_pose(self.planner.starts[self.giver]), TIP_CLEARANCE, OFFSET):
            q = inverse_kinematics(up @ T, self.planner.starts[self.giver])
            if q is None:
                why = why or HandoverError(f"{self.giver} can't reach the end of the brick from there; move it nearer the middle")
                continue
            try:
                p = self.planner.plan(self.giver, self.taker, q)
                self.log(f"planned: exchange over ({p.middle[0]:.2f}, {p.middle[1]:.2f}) m, 25 cm up; then down at ({p.place[0]:.2f}, {p.place[1]:.2f})")
                return
            except HandoverError as e:
                why = e
        raise why

    def run(self) -> None:
        gaps = self.guard.plan_gap, self.guard.stop_gap
        try:
            self._run(gaps)
        finally:                                    # however it ends, the normal distances apply again
            self.guard.plan_gap, self.guard.stop_gap = gaps
            self.scene.touching.clear()

    def _run(self, gaps) -> None:
        g, t = self.g, self.t
        stops = self.planner.way(self.giver, g.arm.joints(), self.planner.starts[self.giver], self.taker, t.arm.joints())
        if stops is None:
            raise HandoverError(f"no clear way for {self.giver} to its start pose")
        self.go(self.giver, stops)
        t.gripper.open()
        r = g.pick(OFFSET)
        self.log(f"{self.giver} has the brick by one end (jaws at {r.jaw_position}/1000)")
        self.photo("1-picked")
        self.planner.length = g.spec.length
        q_up = g.arm.joints()
        p = self.planner.plan(self.giver, self.taker, q_up)
        self.guard.plan_gap, self.guard.stop_gap = GAP - 0.005, STOP
        self.go(self.giver, p.give)
        self._must_hold(g, "carrying it to the middle")
        try:
            p.middle, p.out = self.offered()
        except (HandoverError, VisionError) as e:
            self._put_back(q_up, gaps)
            raise HandoverError(f"{e}; {self.giver} put the brick back")
        self.photo("2-offered")
        if not self._take(p):
            self._put_back(q_up, gaps)
            raise HandoverError(f"{self.taker} didn't get hold of the brick, so {self.giver} put it back")
        self._let_go(p)
        self.guard.plan_gap, self.guard.stop_gap = gaps
        self.home(self.giver)
        self.photo("5-given")
        self._lay(p)

    def offered(self) -> tuple[np.ndarray, np.ndarray]:
        """(centre of the brick's underside, direction to its free end) from where the giver's hand really is.
        The plan's joints come from the nominal arm, a few mm off the real one; the controller knows better."""
        T, cal = self.scene.bases[self.giver] @ self.g.flange(), self.g.cal
        out = T[:3, :3] @ away_from_camera(cal.T_flange_cam)
        if abs(out[2]) > 0.02:
            raise HandoverError(f"the brick is tilted {math.degrees(math.asin(out[2])):.1f} deg; stopped")
        out = out * [1, 1, 0] / np.linalg.norm(out[:2])
        R = self.scene.bases[self.giver][:3, :3]
        seen = R @ self.g.held_out(R.T @ out) * [1, 1, 0]
        seen /= np.linalg.norm(seen)
        skew = math.atan2(out[0] * seen[1] - out[1] * seen[0], out @ seen)
        self.log(f"the brick sits {math.degrees(skew):+.1f} deg crooked in {self.giver}'s hand")
        if abs(skew) > MAX_SKEW:
            raise HandoverError("that is too crooked to hand over")
        out = seen
        return (T @ np.r_[cal.tip, 1])[:3] - [0, 0, TIP_CLEARANCE] + OFFSET * out, out

    def _must_hold(self, p: Picker, when: str) -> None:
        s = p.gripper.state()
        if not p.has_brick(s):
            raise HandoverError(f"{p.arm.name} lost the brick while {when} ({s}); stopped where it is")

    def _bench(self, name: str, T_bench_flange: np.ndarray) -> np.ndarray:
        return self.planner.base(name, T_bench_flange)

    def _take(self, p: Plan) -> bool:
        t = self.t
        self.scene.let_touch(self.taker, self.giver)
        self.go(self.taker, p.enter)
        self.photo("3-reaching")
        away = self._bench(self.taker, self.planner.taker(self.taker, p.middle, p.out, BACK))
        on = self._bench(self.taker, self.planner.taker(self.taker, p.middle, p.out))
        try:
            t.line(away, DESCEND_SPEED)                     # the last joint move ends within a millimetre or two of this
            t.line(on, DESCEND_SPEED, guarded=True)
        except PickError as e:
            self.log(str(e))
            return False
        s = t.gripper.grasp()
        same = abs(s.position - self.g.gripper.state().position) / 1000 * STROKE
        if t.has_brick(s) and same > SAME_WIDTH:        # on a corner or the studs: it would slip out
            self.log(f"{self.taker}'s jaws are {same * 1000:.1f} mm off the width {self.giver} measures")
        elif t.has_brick(s):
            self.log(f"{self.taker} has the other end (jaws at {s.position}/1000)")
            self.photo("4-both-holding")
            return True
        self.log(f"{self.taker} has no proper grip ({s})")
        t.gripper.open()
        t.line(away, DESCEND_SPEED)
        return False

    def _let_go(self, p: Plan) -> None:
        g, t = self.g, self.t
        g.gripper.open()
        tools = self.scene.tools
        tools[self.giver].held = None
        tools[self.taker].held = self.planner.brick(self.taker, t.arm.joints(), p.middle, p.out)
        self.scene.touching.clear()
        self.scene.let_touch(self.giver, self.taker)
        self.sleep(0.3)
        self._must_hold(t, f"{self.giver} was letting go")
        up = transform(np.eye(3), g.cal.T_base_table[:3, 2] * BACK)
        g.line(up @ g.flange(), DESCEND_SPEED)
        self.scene.touching.clear()
        self._must_hold(t, f"{self.giver} was backing out")
        self.log(f"{self.giver} let go; {self.taker} still holds the brick")

    def _lay(self, p: Plan) -> None:
        t = self.t
        self.go(self.taker, p.down)
        self._must_hold(t, "carrying it to its side")
        down = self.scene.bases[self.taker] @ flange_pose(p.laid)
        T_up = self._bench(self.taker, transform(np.eye(3), [0, 0, HOVER]) @ down)
        t.line(T_up, DESCEND_SPEED)
        for higher in (0.0, 0.004, 0.008):                  # it hangs a mm or two lower in the hand than planned: try less far
            try:
                t.line(self._bench(self.taker, transform(np.eye(3), [0, 0, higher]) @ down), DESCEND_SPEED, guarded=True)
                break
            except PickError as e:
                self.log(str(e))
        else:
            raise HandoverError(f"{self.taker} can't set the brick down there; it is still holding it")
        t.gripper.open()
        self.scene.tools[self.taker].held = None
        away = down.copy()
        away[:3, 3] -= BACK * down[:3, 2]
        t.line(self._bench(self.taker, away), DESCEND_SPEED)
        self.photo("6-laid-down")
        self.home(self.taker)

    def _put_back(self, q_up: np.ndarray, gaps) -> None:
        self.home(self.taker)
        self.guard.plan_gap, self.guard.stop_gap = gaps
        self.scene.touching.clear()
        stops = self.planner.way(self.giver, self.g.arm.joints(), q_up, self.taker, self.t.arm.joints(), tries=200)
        if stops is None:
            raise HandoverError(f"{self.giver} still holds the brick and has no clear way back")
        self.go(self.giver, stops)
        self.g.place()
        self.home(self.giver)
