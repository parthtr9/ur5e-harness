"""Pick a brick off the table: look, hover, descend, grip, lift, check.

Every position comes from the calibration and a fresh image; no pose is taught.
The brick is measured twice: roughly from wherever it is visible, then from a
camera pose straight above it. The camera is vertical for that second look so
the brick's sides can't shift its apparent centre across the jaws.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable

import numpy as np

from .arm import Arm, LimitError, LinkDropped, MotionError
from .calibration import GOOD_MM, Calibration, CalibrationError, away_from_camera, jaw_axis
from .geometry import angle_between, from_pose, inverse, to_pose, transform
from .vision import BLUE_BRICK, Brick, BrickPose, VisionError, brick_line, find_brick

LOOK_DISTANCE = 0.40         # m, camera to table; the options farther away are for bricks close to the arm
LOOK_DISTANCES = (0.40, 0.47, 0.54)
LOOK_TILTS = tuple(math.radians(d) for d in (0, 12, 22))     # along the brick, toward an upright tool
LOOK_ROW = 0.33              # where in the image (fraction of its height) to put the brick: above the fingers
HOVER = 0.10                 # m, fingertips above the grasp
TIP_CLEARANCE = 0.004        # m, fingertips above the table when gripping
DESCEND_SPEED = 0.03         # m/s
CONTACT_FORCE = 15.0         # N of change during a descent that means "touched something"
AIM_ACROSS = 0.003           # m, how far off the brick's line the jaws may be just before descending
AIM_ALONG = 0.012            # m, the same along the brick, where the view is less exact and it matters less
AIM_YAW = math.radians(2.5)
LENGTHS = (0.17, 0.34)       # m, bricks that can be handed over and seen whole
MAX_JOINT_TRAVEL = math.radians(150)
STROKE = 0.026               # m, jaw opening at position 1000
WIDTH_TOL = 0.004            # m, how far the closed jaws may be from the brick's width


class PickError(MotionError):
    pass


def down_orientation(T_base_table: np.ndarray, axis_f: np.ndarray, axis_table_yaw: float) -> np.ndarray:
    """Rotation (base <- flange) with the tool straight down and flange vector axis_f along that yaw on the table."""
    z = np.array([0.0, 0, -1])
    a = np.array([math.cos(axis_table_yaw), math.sin(axis_table_yaw), 0.0])
    f = np.array([axis_f[0], axis_f[1], 0.0]) / np.hypot(axis_f[0], axis_f[1])
    F = np.column_stack([f, np.cross([0, 0, 1.0], f), [0, 0, 1.0]])
    W = np.column_stack([a, np.cross(z, a), z])
    return T_base_table[:3, :3] @ W @ F.T


def by_turn(options: list[np.ndarray], current: np.ndarray) -> list[np.ndarray]:
    """Least wrist turn first."""
    return sorted(options, key=lambda T: angle_between(T, current))


def grasp_flange(cal: Calibration, brick: BrickPose, current: np.ndarray, tip_height: float,
                 offset: float = 0.0) -> list[np.ndarray]:
    """T_base_flange options with the jaws across the brick's width, over its centre or offset (m) from it.
    With an offset the longer part of the brick always sticks out on the side away from the wrist camera."""
    T = cal.T_base_table
    point = (T @ np.r_[brick.center, tip_height, 1.0])[:3]
    out = []
    for turn in (math.pi / 2, -math.pi / 2):         # the gripper is symmetric
        R = down_orientation(T, jaw_axis(cal.T_flange_cam), brick.yaw + turn)
        out.append(transform(R, point - R @ (away_from_camera(cal.T_flange_cam) * offset) - R @ cal.tip))
    return by_turn(out, current)


@lru_cache(maxsize=8)
def _ray(o) -> np.ndarray:
    return o.rays([[o.cx, LOOK_ROW * o.height]])[0]


def look_flange(cal: Calibration, brick: BrickPose, current: np.ndarray, distance: float = LOOK_DISTANCE,
                tilt: float = 0.0) -> list[np.ndarray]:
    """T_base_flange options with the camera pointing down at the brick, jaws already across it.

    tilt leans the view along the brick's length. That shows an end face, which shifts the
    centre a few mm along the brick, where it doesn't matter, and not across the jaws."""
    T, o, out = cal.T_base_table, cal.optics, []
    ray = _ray(o)
    for turn in (math.pi / 2, -math.pi / 2):
        yaw = brick.yaw + turn
        x, z = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0, -1])
        R = np.column_stack([x, np.cross(z, x), z])
        c, s = math.cos(tilt), math.sin(tilt)
        tool = cal.T_flange_cam[:3, :3].T[:, 2]            # the tool's axis as the camera sees it
        R = min((R @ np.array([[1, 0, 0], [0, c, -k * s], [0, k * s, c]]) for k in (1, -1)), key=lambda M: (M @ tool)[2])
        C = transform(R, np.r_[brick.center, 0.0] - R @ ray * distance)
        out.append(T @ C @ inverse(cal.T_flange_cam))
    return by_turn(out, current)


@dataclass
class Result:
    brick: BrickPose
    jaw_position: int
    lifted: bool


class Picker:
    """camera and overhead need frame(); overhead may be None. confirm(text) -> bool is asked before motion."""

    def __init__(self, arm: Arm, camera, gripper, cal: Calibration, T_flange_tcp: np.ndarray,
                 confirm: Callable[[str], bool], overhead=None, workspace=None, brick: Brick = BLUE_BRICK, joint_speed: float = 0.25,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep):
        if cal.table_error_mm > GOOD_MM:
            raise CalibrationError(f"{cal.arm}'s calibration error is {cal.table_error_mm:.1f} mm; a pick needs "
                                   f"{GOOD_MM:.0f} mm or better. Recalibrate with more tilted views")
        self.arm, self.camera, self.gripper, self.cal, self.overhead = arm, camera, gripper, cal, overhead
        self.T_ft, self.confirm, self.spec, self.v = T_flange_tcp, confirm, brick, joint_speed
        self.log, self.sleep, self.ws = log, sleep, workspace

    # ------------------------------------------------------------------ seeing

    def flange(self) -> np.ndarray:
        return from_pose(self.arm.tcp_pose()) @ inverse(self.T_ft)

    def on_table(self, xy) -> bool:
        """xy in the table frame. The tabletop, measured in the bench frame; blue things beside it are not bricks."""
        from .autocal import bench_frame
        x, y = (inverse(bench_frame(self.cal.T_base_board)) @ self.cal.T_base_table @ np.array([*xy, 0, 1]))[:2]
        return -0.66 < x < 1.13 and -0.54 < y < 0.08

    def _line_near(self, rough: BrickPose, image: np.ndarray, T_table_cam: np.ndarray) -> BrickPose:
        """rough, moved sideways and turned to where the wrist camera sees the brick. Its place along its length stays."""
        d, h = np.array([math.cos(rough.yaw), math.sin(rough.yaw)]), rough.length / 2
        T = transform(np.eye(3), [0, 0, -self.spec.body_height]) @ T_table_cam
        t, left = brick_line(image, self.cal.optics, T, rough.center, d, (-h, h), self.spec, even=0.002)
        return replace(rough, center=rough.center + left * np.array([-t[1], t[0]]), yaw=math.atan2(t[1], t[0]))

    def see_close(self, rough: BrickPose) -> BrickPose:
        """Across the jaws and the angle from the wrist camera, lengthwise from the overhead one: a lamp's reflection
        can hide an end from close up, and lengthwise a few mm don't matter."""
        self.sleep(0.4)
        T = inverse(self.cal.T_base_table) @ self.flange() @ self.cal.T_flange_cam
        return self._line_near(rough, self.camera.frame(), T)

    def see_wrist(self) -> BrickPose:
        self.sleep(0.4)
        image = self.camera.frame()
        T = inverse(self.cal.T_base_table) @ self.flange() @ self.cal.T_flange_cam
        return find_brick(image, self.cal.optics, T, self.spec, on_table=self.on_table)

    def see_hover(self, want: BrickPose) -> BrickPose:
        """The brick from just above it: its line if that is near where it was, else a wider search for a brick that
        has moved. In that search the gripper hides the end away from the camera, so it is placed by its line
        and the end near the camera; if that end is outside the picture too, its place along the line is kept."""
        self.sleep(0.4)
        F = inverse(self.cal.T_base_table) @ self.flange()
        image = self.camera.frame()
        try:
            return self._line_near(want, image, F @ self.cal.T_flange_cam)
        except VisionError:
            pass
        try:
            b = find_brick(image, self.cal.optics, F @ self.cal.T_flange_cam, self.spec, length_tol=0.8,
                           on_table=self.on_table, cut_ok=True)
        except VisionError as e:
            raise PickError(f"last look before descending: {e}; stopped above it")
        d = np.array([math.cos(b.yaw), math.sin(b.yaw)])
        if d @ (F[:3, :3] @ away_from_camera(self.cal.T_flange_cam))[:2] < 0:
            d = -d
        if b.outline.reshape(-1, 2)[:, 1].min() <= 1:
            center = b.center + d * (d @ (want.center - b.center))
        else:
            center = b.center + d * (self.spec.length - b.length) / 2
        return BrickPose(center, b.yaw, b.length, b.width, b.outline)

    @staticmethod
    def _off(want: BrickPose, now: BrickPose, slack: float = AIM_ALONG) -> str | None:
        """How the brick has moved, or None if the jaws still fit."""
        turn = (now.yaw - want.yaw + math.pi / 2) % math.pi - math.pi / 2
        d, c, s = now.center - want.center, math.cos(want.yaw), math.sin(want.yaw)
        along, across = d @ [c, s], d @ [-s, c]
        if abs(across) <= AIM_ACROSS and abs(along) <= slack and abs(turn) <= AIM_YAW:
            return None
        if abs(across) <= AIM_ACROSS and abs(turn) <= AIM_YAW:
            return f"only lengthwise, {along * 1000:.0f} mm"
        return f"{along * 1000:.0f} mm along, {across * 1000:.0f} mm across, {math.degrees(turn):.1f} deg"

    def see_overhead(self) -> BrickPose:
        o = self.cal.overhead
        T = inverse(self.cal.T_base_table) @ o["T_base_cam"]
        return find_brick(self.overhead.frame(), o["optics"], T, self.spec, length_tol=0.10, width_max=0.035, on_table=self.on_table,
                          glare=False)

    def measure(self) -> float:
        """Take the brick's length from the overhead camera, so any 2-wide blue brick will do. The close look refines it."""
        o = self.cal.overhead
        T = inverse(self.cal.T_base_table) @ o["T_base_cam"]
        lo, hi = LENGTHS
        any_length = replace(self.spec, length=(lo + hi) / 2)
        b = find_brick(self.overhead.frame(), o["optics"], T, any_length, length_tol=(hi - lo) / (hi + lo), width_max=0.035,
                       on_table=self.on_table, glare=False)
        self.spec = replace(self.spec, length=b.length)
        self.log(f"overhead camera: the brick is about {b.length * 1000:.0f} mm long")
        return b.length

    def find(self) -> BrickPose:
        if self.overhead is not None and self.cal.overhead:
            b = self.see_overhead()
            self.log("overhead camera: " + describe(b))
        else:
            b = self.see_wrist()
            self.log("wrist camera: " + describe(b))
        return b

    def held_out(self, out_base: np.ndarray) -> np.ndarray:
        """out_base: where the held brick should point (level, base frame). Returns where it does, seen from above.
        Only the angle comes from the picture: where the jaws are is known better from the arm."""
        o, T = self.cal.overhead, self.cal.T_base_table
        tip = inverse(T) @ self.flange() @ np.r_[self.cal.tip, 1]
        out = T[:3, :3].T @ out_base
        level = transform(np.eye(3), [0, 0, tip[2] - TIP_CLEARANCE + self.spec.body_height])
        self.sleep(0.4)
        d, _ = brick_line(self.overhead.frame(), o["optics"], inverse(level) @ inverse(T) @ o["T_base_cam"], tip[:2],
                           out[:2] / np.linalg.norm(out[:2]), (0.03, self.spec.length / 2 + 0.06), self.spec)
        return T[:3, :3] @ np.r_[d, 0.0]

    def has_brick(self, s) -> bool:
        """The gripper says "holding" even when it closed on nothing, so the jaw opening must fit the brick too."""
        return s.holding and abs(s.position / 1000 * STROKE - self.spec.width) <= WIDTH_TOL

    # ------------------------------------------------------------------ moving

    loaded = False                                        # a brick in the jaws, as far as is known
    empty_v: float | None = None                          # rad/s with nothing in the jaws; None: as with a brick

    def _way(self, T_base_flange: np.ndarray, what: str) -> list[np.ndarray]:
        """Checked joint stops to a flange pose, or LimitError with the reason."""
        q0 = self.arm.joints()
        pose = to_pose(T_base_flange @ self.T_ft)
        # Asking the controller for an unreachable pose kills its control script, so rule those out here first.
        from .autocal import inverse_kinematics
        near = q0 if self.ws is None else inverse_kinematics(T_base_flange, q0)
        if self.ws is not None and (near is None or self.ws.problem(near, near)):        # plans are made from the working pose,
            other = inverse_kinematics(T_base_flange, self.ws.start)                      # so what they found is reached from there
            near = other if other is not None and self.ws.problem(other, other) is None else near
        if near is None:
            raise LimitError(f"no joint solution for {what}: the brick is out of reach at this angle")
        q = np.asarray(self.arm.ctl.getInverseKinematics(pose.tolist(), near.tolist()), float)
        if q.shape != (6,):
            raise LimitError(f"no joint solution for {what}: the brick is out of reach at this angle")
        if self.ws is not None and np.max(np.abs(q - near)) > math.radians(5):
            raise MotionError(f"{what}: the controller and this program disagree on the joint angles; stopped")
        travel = float(np.max(np.abs(q - q0)))
        if self.ws is None and travel > MAX_JOINT_TRAVEL:                # a workspace limits every leg by itself
            raise LimitError(f"{what} would swing a joint {math.degrees(travel):.0f} deg")
        stops = [q] if self.ws is None else self.ws.connect(q0, q)
        if stops is None:                                 # by way of the working pose, from where every target was planned
            out, back = self.ws.connect(q0, self.ws.start), self.ws.connect(self.ws.start, q)
            stops = [*out, *back] if out and back else None
        if stops is None:
            raise LimitError(f"{what}: no path that stays clear of the arm itself, the table, the camera pole and the "
                             f"other arm ({self.ws.problem(q, q) or self.ws.problem(q0, q)})")
        self.arm.check_move(stops[0], self.pace())
        return stops

    def pace(self) -> float:
        """rad/s for the next joint move."""
        return self.v if self.empty_v is None or self.loaded else self.empty_v

    def joint_move(self, options: list[np.ndarray], what: str) -> np.ndarray:
        """Go to the first option with a clear path. Returns the one used."""
        why = None
        for T in options:
            try:
                stops = self._way(T, what)
                break
            except LimitError as e:
                why = why or e
        else:
            raise why
        q0 = self.arm.joints()
        travel = max(float(np.max(np.abs(b - a))) for a, b in zip([q0, *stops], stops))
        x, y, z = T[:3, 3] * 1000
        if not self.confirm(f"{what}: flange to ({x:.0f}, {y:.0f}, {z:.0f}) mm, largest joint move "
                            f"{math.degrees(travel):.0f} deg at {self.pace():g} rad/s. Clear path?"):
            raise PickError("cancelled")
        for q in stops:
            self._again(lambda: self.arm.move_joints(q, self.pace()))
        return T

    def _again(self, move: Callable[[], None]) -> None:
        """Do a move; if the link drops on the way (the arm is stopped then), do the rest of it."""
        for left in (2, 1, 0):
            try:
                return move()
            except LinkDropped as e:
                if not left:
                    raise
                self.log(f"  {e}. Carrying on")
                self.sleep(0.5)

    def line(self, T_base_flange: np.ndarray, speed: float, guarded: bool = False) -> None:
        self._again(lambda: self._line(T_base_flange, speed, guarded))

    def _line(self, T_base_flange: np.ndarray, speed: float, guarded: bool) -> None:
        pose = to_pose(T_base_flange @ self.T_ft)
        if not guarded:
            self.arm.move_linear(pose, speed)
            return
        start, f0 = self.flange(), np.asarray(self.arm.rx.getActualTCPForce()[:3])
        self.arm.move_linear(pose, speed, wait=False)
        try:
            while self.arm.poll():
                f = float(np.linalg.norm(np.asarray(self.arm.rx.getActualTCPForce()[:3]) - f0))
                if f > CONTACT_FORCE:
                    self.arm.stop()
                    break
                self.sleep(0.004)
            else:
                return
        except BaseException:
            self.arm.stop()
            raise
        self.arm.move_linear(to_pose(start @ self.T_ft), speed)
        raise PickError(f"touched something on the way down ({f:.0f} N); stopped and backed off")

    # ------------------------------------------------------------------ the task

    def pick(self, offset: float = 0.0) -> Result:
        """offset: grip this far (m) from the middle of the brick, leaving the other end free."""
        if self.cal.tip is None:
            raise CalibrationError(f"the fingertip position is unknown. Run: ur touch {self.cal.arm}")
        rough = self.find()
        far = max(1.0, self.spec.length / BLUE_BRICK.length)       # a longer brick needs a wider view
        self.joint_move([T for t in LOOK_TILTS for d in far * np.array(LOOK_DISTANCES)
                         for T in look_flange(self.cal, rough, self.flange(), d, t)], "Look from above")
        b = self.see_close(rough) if self.overhead is not None and self.cal.overhead else self.see_wrist()
        self.log("close look:      " + describe(b))
        slack = min(0.025, max(AIM_ALONG, b.length / 2 - offset - 0.012))      # lengthwise, before the grip nears the end
        moved = 1000 * float(np.linalg.norm(b.center - rough.center))
        if moved > 40:
            raise PickError(f"the two looks disagree by {moved:.0f} mm; something moved or the calibration is off")
        up = transform(np.eye(3), self.cal.T_base_table[:3, 2] * HOVER)
        self.gripper.open()
        hover = self.joint_move([up @ T for T in grasp_flange(self.cal, b, self.flange(), TIP_CLEARANCE, offset)], "Hover over the brick")
        for left in (3, 2, 1, 0):
            now = self.see_hover(b)
            off = self._off(b, now, slack)
            if off is None:
                break
            if off.startswith("only"):         # a reflection hiding the end looks just like this, so don't chase it
                raise PickError(f"last look before descending: the brick seems to have slid {off}; stopped above it")
            if not left:
                raise PickError(f"the brick keeps moving ({off}); stopped above it")
            self.log(f"last look:       the brick moved ({off}); aiming again")
            b = now
            hover = self.joint_move([up @ T for T in grasp_flange(self.cal, b, self.flange(), TIP_CLEARANCE, offset)][:1], "Aim again")
        grasp = inverse(up) @ hover
        if not self.confirm(f"Descend {HOVER * 1000:.0f} mm at {DESCEND_SPEED * 1000:.0f} mm/s and grip. "
                            "Are the open jaws lined up on both sides of the brick?"):
            raise PickError("cancelled")
        self.line(grasp, DESCEND_SPEED, guarded=True)
        s = self.gripper.grasp()
        if not self.has_brick(s):
            self.gripper.open()
            self.line(hover, DESCEND_SPEED)
            raise PickError(f"nothing in the jaws ({s}); opened and backed off")
        self._holding(offset)
        self.line(hover, DESCEND_SPEED)
        self.sleep(0.5)
        after = self.gripper.state()
        if not self.has_brick(after):
            raise PickError(f"lost the brick while lifting ({after})")
        self._grasp, self._hover = grasp, hover
        return Result(b, after.position, True)

    def _holding(self, offset: float | None) -> None:
        """The held brick counts as part of the arm on the collision map. offset: as in pick; None: let go."""
        self.loaded = offset is not None
        guard = getattr(self.arm, "guard", None)
        if guard is not None:
            d, half = away_from_camera(self.cal.T_flange_cam), self.spec.length / 2
            guard.scene.tools[self.arm.name].held = None if offset is None else np.array(
                [self.cal.tip + d * (offset - half), self.cal.tip + d * (offset + half)])

    def place(self, shift=(0.0, 0.0)) -> None:
        """Put the held brick down where it came from, moved by shift (m, table x/y)."""
        T = self.cal.T_base_table
        S = transform(np.eye(3), T[:3, :3] @ np.r_[shift, 0.0])
        hover, down = S @ self._hover, S @ transform(np.eye(3), T[:3, 2] * 0.001) @ self._grasp
        if np.any(shift):
            if not self.confirm(f"Carry the brick {shift[0] * 1000:.0f}, {shift[1] * 1000:.0f} mm sideways and put it down?"):
                raise PickError("cancelled; still holding the brick")
            self.line(hover, 0.08)
        self.line(down, DESCEND_SPEED, guarded=True)
        self.gripper.open()
        self._holding(None)
        self.line(hover, DESCEND_SPEED)


def describe(b: BrickPose) -> str:
    return (f"brick at table ({b.center[0] * 1000:.1f}, {b.center[1] * 1000:.1f}) mm, yaw {math.degrees(b.yaw):.1f} deg, "
            f"measures {b.length * 1000:.0f} x {b.width * 1000:.0f} mm")
