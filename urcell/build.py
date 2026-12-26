"""Build with 2x4 LEGO bricks on the baseplate: `ur build designs/pyramid.yaml`.

Once, at the start: look at the plate's studs and touch them with closed fingertips for their true height; look at every
loose brick. All of it is written down (NOTES_FILE), so a run that stopped goes on from there without looking again.
Every brick:
  straight to a loose brick, grip it across its width (only if the grip misses: look at that one again)
  lower it until it touches; keep a light, even push and slide it along a small spiral, without lifting or stopping,
  until it drops into the studs; push it on
  let go, close the fingers and press the top once in the middle, and once beside the brick it adjoins, if any
  as the fingers come off, the top must be one brick above the studs. A brick that isn't on stands up to 1.7 mm higher

Every move into contact is slow and watched: it ends at the force it was asked for, and above HARD_LIMIT it backs off.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Callable

import numpy as np

from .arm import ArmError, LimitError, LinkDropped
from .config import REPO_ROOT
from .geometry import inverse, transform
from .pick import HOVER, TIP_CLEARANCE, Picker, PickError, grasp_flange, jaw_axis, look_flange
from .studs import BRICK, PITCH, STUD, Grid, Loose, Seen
from .vision import Brick as Spec
from .vision import BrickPose, VisionError

PLATE_FILE = REPO_ROOT / "calibration" / "plate.json"
PLATE_STUDS = 32
NOTES_FILE = REPO_ROOT / "calibration" / "build.json"
NOTES_LAST = 2 * 3600        # s: after that things on the table have probably moved

# forces, N, on top of whatever the sensor reads in free air
TOUCH = 5.0                  # "something is there"
SEARCH_PUSH = 15.0           # while feeling for the studs
SEAT_PUSH = 20.0             # once they're found, brick still in the fingers
PRESS_SPEED = 0.004          # m/s
PRESS = 40.0                 # closed fingertips on top of the brick
HARD_LIMIT = 60.0            # never more than this: stop and back off
SIDE_LIMIT = 25.0            # sideways, while pressing
KEYED = 12.0                 # sideways while sliding: twice what rubbing gives, so the studs already hold the brick

FEEL_SPEED = 0.006           # m/s, whenever contact is expected
SLOW = 0.05                  # m/s the last centimetre or two before that
CARRY = 0.20                 # m/s in the open
IN = 0.0006                  # m onto the studs, measured from where they were felt, before the hand lets go
SUNK = 0.0008                # m past first contact that means "on the studs"
RING, REACH = 0.0004, 0.0016 # m, the spiral: between its rings, and farthest. Far below 4 mm, so never onto the next stud
SLIDE = 0.002                # m/s along the spiral
TICK = 0.008                 # s, steering while sliding
GIVE = 0.0002                # m/s sideways per newton, once the studs have hold of the brick
YIELD = 0.0001               # m/s of up or down per newton of too much or too little push
LEVEL = 0.0006               # m, how far a pressed brick's top may be from where it should be
GRIP_FORCE = 80              # %, about 40 N, twice the push: pressing must not slide the brick up the fingers
LOOSE = Spec(length=0.0318, width=0.0158, body_height=BRICK, height=BRICK + STUD)
SIZES = ((4, 2), (2, 2))           # studs along and across
JAWS = (0.031, 0.012)            # m, half of what the open jaws take up across and along a brick: 13 mm open, 16 mm of finger, 2 spare
ASIDE = (0.03, -0.03)         # m, along the brick
LOOKS = (0.22, 0.28)         # m, camera to table; 0.21 is right at the table clearance, and a real arm is a few mm off the model
TURNS = (0, 60, -60, 30, -30, 90, -90)      # deg, camera against the brick; the same for brick and studs


class BuildError(PickError):
    pass


# ----------------------------------------------------------------------------------------- the design


@dataclass(frozen=True)
class Brick:
    col: int
    row: int
    layer: int = 0
    cols: int = 4
    rows: int = 2
    colour: str | None = None    # None: whichever is there

    @property
    def middle(self) -> tuple[float, float]:
        return self.col + (self.cols - 1) / 2, self.row + (self.rows - 1) / 2

    @property
    def size(self) -> tuple[int, int]:
        """Studs along and across, whichever way it goes on."""
        return max(self.cols, self.rows), min(self.cols, self.rows)

    @property
    def turn(self) -> float:
        """Its long side against the plate's columns."""
        return 0.0 if self.cols >= self.rows else math.pi / 2

    def over(self) -> "Brick":
        """The same with columns and rows swapped."""
        return replace(self, col=self.row, row=self.col, cols=self.rows, rows=self.cols)

    def touch(self, built: list["Brick"]) -> tuple[float, float]:
        """(col, row) under it where closed fingertips, across the brick, stand on two studs."""
        if not self.turn:
            return self.touch_col(built), self.middle[1]
        return self.middle[0], self.over().touch_col([o.over() for o in built])

    def finger_turns(self, built: list["Brick"]) -> list[float]:
        """Which way its gripped length may lie against the columns: the fingers stand along that length's two sides, about
        two studs thick, and nothing may be there yet. A square brick has two ways."""
        out = []
        for t in (0.0, math.pi / 2):
            b, others = (self.over(), [o.over() for o in built]) if t else (self, built)
            if b.cols < b.rows:
                continue
            side = {(c, r) for c in range(b.col, b.col + b.cols) for r in (b.row - 2, b.row - 1, b.row + b.rows, b.row + b.rows + 1)}
            if not any(o.layer >= b.layer and o.studs() & side for o in others):
                out.append(t)
        return out

    def touch_col(self, built: list["Brick"]) -> int:
        """The column nearest its middle that has studs under it."""
        under = set().union(set(), *(o.studs() for o in built if o.layer == self.layer - 1)) if self.layer else self.studs()
        return min((c for c, r in self.studs() if (c, self.row) in under and (c, self.row + self.rows - 1) in under),
                   key=lambda c: (abs(c - self.middle[0]), c))

    def studs(self) -> set[tuple[int, int]]:
        return {(c, r) for c in range(self.col, self.col + self.cols) for r in range(self.row, self.row + self.rows)}


def load_design(path) -> list[Brick]:
    import yaml
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        bricks = [Brick(int(b["at"][0]), int(b["at"][1]), int(b.get("layer", 0)), *map(int, b.get("size", (4, 2))),
                        b.get("colour", b.get("color"))) for b in d["bricks"]]
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise BuildError(f"{path}: every brick needs at: [column, row] and layer, and size: [columns, rows] if it isn't 4 by 2 ({type(e).__name__}: {e})") from None
    from .studs import COLOURS
    if wrong := {str(b.colour) for b in bricks if b.colour is not None and b.colour not in COLOURS}:
        raise BuildError(f"{path}: no such brick colour: {', '.join(sorted(wrong))}. Known: {', '.join(COLOURS)}")
    if any(b.size not in SIZES for b in bricks):
        raise BuildError(f"{path}: only these sizes: " + ", ".join(f"{w}x{n}" for n, w in SIZES))
    check_design(bricks)
    return bricks


def build_start(poses, arm: str) -> np.ndarray:
    """The pose an arm plans its building from. Joints may only go so far from it, so it decides how much of the table is
    in reach: from its calibration pose, elbow straight, the left arm can't fold back to its own side."""
    return poses.get(arm, "build_start" if "build_start" in poses.names(arm) else "cal_start")


def check_design(bricks: list[Brick]) -> None:
    """In building order: on the plate, resting on something, not inside another brick, and room for the fingers."""
    done: list[Brick] = []
    for n, b in enumerate(bricks, 1):
        if b.layer < 0 or min(b.col, b.row) < 0 or b.col + b.cols > PLATE_STUDS or b.row + b.rows > PLATE_STUDS:
            raise BuildError(f"brick {n} is off the plate")
        if any(o.layer == b.layer and o.studs() & b.studs() for o in done):
            raise BuildError(f"brick {n} is where another brick already is")
        if any(o.layer > b.layer and o.studs() & b.studs() for o in done):
            raise BuildError(f"brick {n} goes under a brick that is already there")
        held = set().union(*(o.studs() for o in done if o.layer == b.layer - 1)) & b.studs() if b.layer else b.studs()
        if not held or any(not min(x) <= m <= max(x) for x, m, along in zip(zip(*held), b.middle, (b.cols >= b.rows, b.rows >= b.cols)) if along):
            raise BuildError(f"brick {n} has nothing under its middle; it would tip when pressed")
        if not b.finger_turns(done):
            raise BuildError(f"brick {n} leaves no room for the fingers beside it")
        done.append(b)


# ----------------------------------------------------------------------------------------- what a run has seen and done


class Notes:
    """Kept on disk after every step, so that a run that stopped knows where everything is."""

    def __init__(self, arm: str, cal, design: list[Brick], path: Path = NOTES_FILE):
        self.path = path
        self.key = json.loads(json.dumps(dict(arm=arm, design=[[b.col, b.row, b.layer, b.cols, b.rows, b.colour] for b in design],
                                              calibration=[np.asarray(m).tolist() for m in (cal.T_base_table, cal.T_flange_cam, cal.tip)])))
        self.done, self.grid, self.plate_z, self.loose = 0, None, 0.0, []
        self.hand: tuple[str, np.ndarray] | None = None     # ("held" | "let go", flange pose that sets the brick on its studs)

    def load(self) -> bool:
        """True if there are notes of this very design, arm and calibration, not too old."""
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if d["key"] != self.key or not 0 <= time.time() - d["time"] < NOTES_LAST:
                return False
            g = d["grid"]
            self.grid = Grid(np.array(g["origin"]), g["yaw"], g["studs"], g["spread"], g["size"])
            self.done, self.plate_z = d["done"], d["plate_z"]
            self.loose = [Loose(np.array(b[:2]), *b[2:]) for b in d["loose"]]
            self.hand = (d["hand"][0], np.array(d["hand"][1])) if d["hand"] else None
            return True
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return False

    def save(self) -> None:
        g = self.grid
        d = dict(key=self.key, time=time.time(), done=self.done, plate_z=self.plate_z,
                 grid=dict(origin=[float(x) for x in g.origin], yaw=float(g.yaw), studs=g.studs, spread=float(g.spread), size=float(g.size)),
                 loose=[[float(b.center[0]), float(b.center[1]), float(b.yaw), float(b.match), b.colour, list(b.studs)] for b in self.loose],
                 hand=[self.hand[0], self.hand[1].tolist()] if self.hand else None)
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(d), encoding="utf-8")
        new.replace(self.path)                            # never half a file

    def begin(self) -> None:
        """Nothing seen or built yet. Tells a run that is started again that starting from the beginning is right."""
        self.path.write_text(json.dumps(dict(key=self.key, time=time.time(), fresh=True)), encoding="utf-8")

    def fresh(self) -> bool:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d["key"] == self.key and d["fresh"] and 0 <= time.time() - d["time"] < NOTES_LAST
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def forget(self) -> None:
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------- the plate


def save_plate(path: Path = PLATE_FILE, **what) -> None:
    """T_bench_plate: the plate's middle, at the stud tops. learned: {arm: flange-frame offset, m} from earlier
    bricks. felt: {arm: height of the stud tops as its fingertips felt it, table frame}."""
    d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    d.update({k: np.asarray(v).tolist() if not isinstance(v, dict) else v for k, v in what.items()})
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")


def learned_offset(arm: str, path: Path = PLATE_FILE):
    return json.loads(path.read_text(encoding="utf-8")).get("learned", {}).get(arm, (0.0, 0.0))


def plate_grid(cal, path: Path = PLATE_FILE) -> tuple[Grid, float]:
    """Where the plate was last seen: (stud grid, height of the stud tops), in this arm's table frame."""
    from .autocal import bench_frame
    if not path.exists():
        raise BuildError("the baseplate hasn't been located yet (calibration/plate.json)")
    T = inverse(cal.T_base_table) @ bench_frame(cal.T_base_board) @ np.array(json.loads(path.read_text(encoding="utf-8"))["T_bench_plate"])
    g = Grid(np.zeros(2), math.atan2(T[1, 0], T[0, 0]), 0, 0.0, 1.0)
    g.origin = T[:2, 3] - g.at((PLATE_STUDS - 1) / 2, (PLATE_STUDS - 1) / 2)
    return g, float(json.loads(path.read_text(encoding="utf-8")).get("felt", {}).get(cal.arm, T[2, 3]))


def spiral(length: float) -> np.ndarray | None:
    """Sideways offset after sliding this far (m) along the spiral; None past its end."""
    a = RING / (2 * math.pi)                              # radius grows by a per radian
    turn = math.sqrt(2 * length / a)                      # exact enough past the first half turn; slower before it
    return None if a * turn > REACH else a * turn * np.array([math.cos(turn), math.sin(turn)])


# ----------------------------------------------------------------------------------------- the hand


@dataclass
class Placed:
    height_error: float      # m, the pressed top against where it should be
    tilt: float              # m, the top's height near the neighbour against the middle; 0 without a neighbour
    found: np.ndarray        # m, sideways offset at which it dropped on, table frame
    searched: float          # s of sliding until it did


class Builder:
    """p: a Picker for the arm that builds. see_studs(near) -> Grid and see_brick(rough) -> Loose look from where the
    arm is now; they are attributes so that tests can stand in for the camera."""

    def __init__(self, p: Picker, plate: Grid, plate_z: float, learned=(0.0, 0.0)):
        self.p, self.plate, self.plate_z = p, plate, plate_z
        self.learned = np.asarray(learned, float)         # flange frame: how far off the camera's aim turned out to be
        self.built: list[Brick] = []
        self.seen: list[Seen] = []                        # the loose bricks still there, as seen from above; table frame
        self.grid: Grid | None = None                     # seen and felt once per run; the plate is taped down
        self.turn = TURNS[0]
        self.note: Callable[[str | None, np.ndarray | None], None] = lambda state, T: None     # told what the hand holds
        self.laps: dict[str, float] = {}
        self._lap = time.perf_counter()
        p.spec = LOOSE
        self.see_studs, self.see_brick, self.nudging = self._see_studs, self._see_brick, self._nudging

    def lap(self, name: str | None) -> None:
        """The time since the last call went into `name`."""
        now = time.perf_counter()
        if name:
            self.laps[name] = self.laps.get(name, 0.0) + now - self._lap
        self._lap = now

    # seeing

    def _picture(self):
        self.p.sleep(0.35)
        return self.p.camera.frame(), inverse(self.p.cal.T_base_table) @ self.p.flange() @ self.p.cal.T_flange_cam

    def _see_studs(self, near) -> Grid:
        from .studs import find_studs
        image, T = self._picture()
        return find_studs(image, self.p.cal.optics, T, self.plate, near, self.plate_z)

    def _see_brick(self, rough):
        from .studs import COLOURS, find_brick_2x4
        image, T = self._picture()
        known, found, why = self.colour_at(rough), [], None
        for colour in [known] if known else COLOURS:
            try:
                found.append(find_brick_2x4(image, self.p.cal.optics, T, rough, studs=self.spot(rough).studs, colour=colour))
            except VisionError as e:
                why = e if why is None or "no " + colour not in str(e) else why
        if not found:
            raise why
        return min(found, key=lambda b: np.linalg.norm(b.center - rough))

    def colour_at(self, xy) -> str | None:
        """The colour of the loose brick there; None if nobody looked."""
        return self.spot(xy).colour

    def spot(self, xy) -> Seen:
        """What was seen there from above; a 2x4 along the plate if nobody looked."""
        near = min(self.seen, key=lambda s: np.linalg.norm(s.xy - xy), default=None)
        if near is None or np.linalg.norm(near.xy - xy) >= 0.03:
            return Seen(np.asarray(xy, float), None, self.plate.yaw)
        return near if near.yaw is not None else near._replace(yaw=self.plate.yaw)

    def grip_yaws(self, xy, yaw: float | None = None, studs=None) -> list[float]:
        """Which way the jaws can go round the loose brick there: across its length, a square one either way, and never
        where a finger would come down on another loose brick."""
        s = self.spot(xy)
        yaw, studs, out = s.yaw if yaw is None else yaw, studs or s.studs, []
        for y in (yaw, yaw + math.pi / 2)[:2 if studs[0] == studs[1] else 1]:
            u, free = np.array([math.cos(y), math.sin(y)]), True
            for o in self.seen:
                if np.linalg.norm(o.xy - s.xy) < 0.012:
                    continue                              # itself
                d, a = o.xy - xy, (self.plate.yaw if o.yaw is None else o.yaw) - y
                half = np.abs([[math.cos(a), math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array(o.studs) * PITCH / 2
                along, across = abs(d @ u), abs(d @ [-u[1], u[0]])
                free &= bool(along > half[0] + JAWS[1] or across > half[1] + JAWS[0])
            if free:
                out.append(y)
        return out

    def before(self, brick: Brick) -> list[Brick]:
        """What will be on the plate when this brick goes on."""
        return self.built

    def hover(self, T: np.ndarray) -> np.ndarray | None:
        """Joints HOVER above that flange pose, if the arm can be there and go down."""
        from .autocal import inverse_kinematics
        ws = self.p.ws
        q = inverse_kinematics(self.shifted(T, z=HOVER), ws.start)
        if q is None or ws.problem(q, q):
            return None
        low = inverse_kinematics(T, q)
        return None if low is None or (ws.own and ws.own(low)) else q

    def plans(self, brick: Brick, center, yaw: float | None = None, studs=None) -> list["Plan"]:
        """Every way to take the loose brick there and set it down as the design says, the least joint travel first."""
        out, grid, ws = [], self.grid or self.plate, self.p.ws
        for y in self.grip_yaws(center, yaw, studs):
            got = BrickPose(np.asarray(center, float), y, 0.032, 0.016, None)
            for T in grasp_flange(self.p.cal, got, self.p.flange(), TIP_CLEARANCE):
                q1 = None if ws is None else self.hover(T)
                if ws is not None and q1 is None:
                    continue
                for t in brick.finger_turns(self.before(brick)):
                    for half in (0.0, math.pi):           # a brick looks the same turned half round
                        turn = (grid.yaw + t + half - y + math.pi) % (2 * math.pi) - math.pi
                        P = self.aim(brick, T, got, turn)
                        q2 = None if ws is None else self.hover(P)
                        if ws is None:
                            out.append(Plan(T, P, None, None, abs(turn)))
                        elif q2 is not None:
                            out.append(Plan(T, P, q1, q2, float(np.abs(q2 - q1).max())))
        return sorted(out, key=lambda p: p.travel)

    def views(self, center, yaw: float, turn: float, distance: float) -> list[np.ndarray]:
        b = BrickPose(np.asarray(center, float), yaw + math.radians(turn), 0.032, 0.016, None)
        return look_flange(self.p.cal, b, self.p.flange(), distance)

    # feeling

    def _force(self) -> np.ndarray:
        """Force on the hand, table frame: z up."""
        return self.p.cal.T_base_table[:3, :3].T @ np.asarray(self.p.arm.rx.getActualTCPForce()[:3], float)

    def rest(self) -> np.ndarray:
        """What the sensor reads with nothing touching."""
        f = []
        for _ in range(25):
            f.append(self._force())
            self.p.sleep(0.008)
        if np.ptp(np.array(f)[:, 2]) > 6:
            raise BuildError("the force reading isn't steady; something may be pulling on the hand")
        return np.mean(f, axis=0)

    def height(self) -> float:
        """Fingertips over the table."""
        return float((inverse(self.p.cal.T_base_table) @ self.p.flange() @ np.r_[self.p.cal.tip, 1])[2])

    def shifted(self, T: np.ndarray, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
        return transform(np.eye(3), self.p.cal.T_base_table[:3, :3] @ [x, y, z]) @ T

    def push(self, down: float, force: float, zero: np.ndarray, speed: float = FEEL_SPEED) -> tuple[float, float]:
        """Straight down by at most `down` until the hand feels `force`. Returns (fingertip height, force reached).
        If the link drops on the way (the arm is stopped then), it does the rest of the same push."""
        end = self.height() - down
        for left in (2, 1, 0):
            try:
                return self._push(max(self.height() - end, 1e-4), force, zero, speed)
            except LinkDropped as e:
                if not left:
                    raise
                self.p.log(f"  {e}. Carrying on")
                self.p.sleep(0.5)

    def _push(self, down: float, force: float, zero: np.ndarray, speed: float) -> tuple[float, float]:
        from .geometry import to_pose
        arm, start = self.p.arm, self.p.flange()
        arm.move_linear(to_pose(self.shifted(start, z=-down) @ self.p.T_ft), speed, wait=False)
        f, last, stamp = 0.0, [], None
        try:
            while arm.poll():
                new = arm.rx.getTimestamp()
                if new == stamp:                          # the same reading again proves nothing
                    self.p.sleep(0.001)
                    continue
                stamp = new
                d = self._force() - zero
                last = (last + [d])[-3:]                  # one noisy sample isn't contact
                m = np.median(last, axis=0)
                f, side = float(m[2]), float(np.hypot(*m[:2]))
                if d[2] > HARD_LIMIT or side > SIDE_LIMIT:
                    arm.stop()
                    self.p.line(self.shifted(self.p.flange(), z=0.003), SLOW)
                    raise BuildError(f"too much force ({d[2]:.0f} N down, {side:.0f} N sideways); backed off")
                if len(last) == 3 and f >= force:
                    arm.stop()
                    break
                self.p.sleep(0.001)
        except BuildError:
            raise
        except BaseException:
            arm.stop()
            raise
        return self.height(), f

    def feel(self, T_above: np.ndarray, expect: float, slack: float = 0.006) -> tuple[float, np.ndarray]:
        """From T_above down to first contact, expected with the fingertips at height `expect`. (height, free-air force)"""
        self.go(T_above, CARRY)
        for gap, speed in ((0.010, CARRY), (slack, SLOW)):
            drop = self.height() - expect - gap
            if drop > 0:
                self.p.line(self.shifted(self.p.flange(), z=-drop), speed, guarded=speed == SLOW)
        zero = self.zero = self.rest()
        z, f = self.push(2 * slack, TOUCH, zero)
        if f < TOUCH:
            self.go(T_above, SLOW)
            raise BuildError(f"nothing there: felt nothing down to {z * 1000:.1f} mm, expected contact near {expect * 1000:.1f} mm")
        return z, zero

    # one brick

    def ready(self, options: list[np.ndarray], what: str) -> np.ndarray:
        return self.p.joint_move(options, what)

    def go(self, T: np.ndarray, speed: float, guarded: bool = False) -> None:
        if np.abs(T - self.p.flange()).max() > 2e-5:
            self.p.line(T, speed, guarded)

    def rise(self) -> None:
        """Straight up to where joint moves are allowed again."""
        up = self.plate_z + HOVER - self.height()
        if up > 0:
            self.go(self.shifted(self.p.flange(), z=up), CARRY)

    def survey(self, near: tuple[float, float], turn: float, dist: float, touch: tuple[float, float], layer: int,
               across: float = 0.0) -> None:
        """See the stud grid around `near`, and feel how high the studs are at `touch` (on the given layer)."""
        p = self.p
        aim = self.plate.at(*near)
        p.gripper.move(0, speed=100)
        for again in (False, True):
            self.look(aim, self.plate.yaw, turn, dist, "Look at the studs")
            grid = self.see_studs(near)
            p.log(f"studs seen: {grid.studs}, {np.round((grid.at(*near) - aim) * 1000, 1)} mm from where the plate was")
            if again:
                break
            under = self.plate_z + layer * BRICK
            spot = BrickPose(grid.at(*touch), grid.yaw + across, 0.032, 0.016, None)
            T_high = self.ready([self.shifted(T, z=HOVER) for T in grasp_flange(p.cal, spot, p.flange(), under)], "Over the studs")
            top, _ = self.feel(T_high, under)
            self.go(T_high, CARRY)
            p.log(f"stud tops felt at {top * 1000:.1f} mm (expected {under * 1000:.1f})")
            self.plate_z = top - layer * BRICK
            if abs(top - under) < 0.0005:                 # else the look assumed the wrong height: once more
                break
        self.grid = grid

    def look_round(self, first: Brick, roughs: list[np.ndarray], spare: list[np.ndarray] = ()) -> list[Loose]:
        """The one look at the start: the plate, then every loose brick, all with the camera turned the same way.
        What turns out not to be a brick is replaced by a spare, if one is."""
        near = first.middle
        self.turn, dist, same = self.one_view(first, roughs)
        # between two studs across the brick, never in the gap between four: the fingertips can't drop in there
        self.survey(near, self.turn, dist, first.touch(self.built), first.layer, first.turn)
        return self.look_all(roughs, spare, dist if same else None)

    def look_all(self, roughs: list[np.ndarray], spare: list[np.ndarray], dist: float | None) -> list[Loose]:
        """Every loose brick close up. One that is no good is replaced by a spare, of the same colour if there is one."""
        self.p.gripper.begin(1000)
        out, spare = [], list(spare)
        for rough in roughs:
            colour, d = self.colour_at(rough), dist
            while True:
                try:
                    out.append(self.look_at(rough, d))
                    break
                except (VisionError, LimitError, BuildError) as e:
                    self.p.log(f"  not a brick the arm can use, at {np.round(rough * 1000)} mm: {e}")
                if not spare:
                    raise BuildError(f"only {len(out)} of {len(roughs)} loose bricks found close up")
                k = next((i for i, s in enumerate(spare) if self.colour_at(s) == colour), 0)
                rough, d = spare.pop(k), None
        return out

    def one_view(self, first: Brick, roughs: list[np.ndarray]) -> tuple[float, float, bool]:
        """(camera turn, distance, True) that works over the plate and every loose brick; False if it takes several."""
        aim = self.plate.at(*first.middle)
        try:
            return *self.choose_view(*roughs, aim), True
        except LimitError:
            for rough in roughs:
                self.choose_view(rough)                   # raises if one can't be seen at all
            return *self.choose_view(aim), False

    def look_at(self, rough, dist: float | None = None) -> Loose:
        if dist is None:
            self.turn, dist = self.choose_view(rough)
        why = None
        for spot, turn, d in islice(self.ways_to_look(rough, dist), 5):
            try:
                self.look(spot, self.plate.yaw, turn, d, "Look at a loose brick")
                loose = self.see_brick(rough)
                break
            except (VisionError, LimitError) as e:
                why = e
                if str(e).startswith("no ") and isinstance(e, VisionError):
                    raise
                self.p.log(f"  {e}; looking again from the side")
        else:
            raise why
        if np.linalg.norm(loose.center - rough) > 0.025:
            raise BuildError("the loose brick isn't where it was seen from above")
        return loose

    def ways_to_look(self, rough, dist: float):
        """A lamp's reflection can hide an end of a brick; seen from elsewhere it is somewhere else on it. First as planned,
        then from beside it, then with the camera turned. Only what the arm can do."""
        yield rough, self.turn, dist
        if self.p.ws is None:
            for shift in ASIDE:
                yield rough + shift * np.array([math.cos(self.plate.yaw), math.sin(self.plate.yaw)]), self.turn, dist
            return
        for shift in ASIDE:
            spot = rough + shift * np.array([math.cos(self.plate.yaw), math.sin(self.plate.yaw)])
            try:
                yield spot, *self.choose_view(spot)
            except LimitError:
                pass
        for d in LOOKS:
            for turn in TURNS:
                if (turn, d) != (self.turn, dist) and self.reachable(self.views(rough, self.plate.yaw, turn, d)):
                    yield rough, turn, d

    def aim(self, brick: Brick, T_grip: np.ndarray, got: BrickPose, turn: float) -> np.ndarray:
        """The flange pose that sets the brick gripped at `got` on the stud tops: the same hand-to-brick relation at the
        target as at the grip, so what the camera gets wrong cancels out, and what earlier bricks taught."""
        T = self.carry(T_grip, got, (self.grid or self.plate).at(*brick.middle), turn, self.plate_z + brick.layer * BRICK)
        R = self.p.cal.T_base_table[:3, :3].T @ T[:3, :3]
        return self.shifted(T, *(R @ np.r_[self.learned, 0.0])[:2])

    def grip(self, brick: Brick, loose: Loose) -> np.ndarray | None:
        """Get that loose brick. The flange pose for putting it down, or None, back above it, if it isn't there."""
        p = self.p
        plans = self.plans(brick, loose.center, loose.yaw, loose.studs)
        if not plans:
            raise BuildError("there is no way to take that brick and set it down; nothing was touched")
        ways: list[Plan] = []                             # per way of gripping it, the best way of setting it down
        for x in plans:
            if all(x.grip is not w.grip for w in ways):
                ways.append(x)
        above = [self.shifted(w.grip, z=HOVER) for w in ways]
        T_hover = p.joint_move(above, "Over the brick")
        way = ways[next(i for i, T in enumerate(above) if T is T_hover)]
        T_grip, T_place = way.grip, way.place
        p.gripper.open(speed=100)
        self.go(self.shifted(T_grip, z=0.020), CARRY)     # fingertips still above the brick's top
        try:
            self.go(T_grip, SLOW, guarded=True)
        except PickError as e:                            # a finger came down on it
            p.log(f"  {e}")
            self.go(T_hover, CARRY)
            return None
        self.note("held", T_place)                        # before the jaws close: from here on it may be in the hand
        s = p.gripper.grasp(force=GRIP_FORCE, speed=100)
        if not self.has_brick(s):
            p.log(f"  nothing in the jaws ({s})")
            p.gripper.open(speed=100)
            self.go(T_hover, SLOW)
            return None
        self.go(T_hover, CARRY)
        if not self.has_brick(p.gripper.state()):
            raise BuildError("lost the brick while lifting")
        p._holding(0.0)
        self.seen = [s for s in self.seen if np.linalg.norm(s.xy - loose.center) > 0.012]
        return T_place

    def place(self, brick: Brick, loose: Loose) -> Placed:
        """Take that loose brick, seen earlier, and press it on where the design says."""
        self.laps = {}
        self.lap(None)
        self.p.gripper.begin(1000)
        T_place = self.grip(brick, loose)
        if T_place is None:
            self.p.log("the brick isn't where it was; looking at it again")
            T_place = self.grip(brick, self.look_at(loose.center))
            if T_place is None:
                raise BuildError("nothing in the jaws, twice; opened and backed off")
        self.lap("fetch")
        return self.put(brick, T_place)

    def put(self, brick: Brick, T_place: np.ndarray) -> Placed:
        """The brick is in the hand; T_place is the flange pose that would set it on the stud tops."""
        p, top = self.p, self.plate_z + brick.layer * BRICK
        R = p.cal.T_base_table[:3, :3].T @ T_place[:3, :3]
        self.note("held", T_place)
        try:
            self.ready([self.shifted(T_place, z=HOVER)], "Over the target with the brick")
            self.lap("carry")
            seconds = 0.0
            for again in (True, False):
                found, s, zero = self.search(T_place, top + TIP_CLEARANCE)
                seconds += s
                z, _ = self.push(0.003, SEAT_PUSH, zero)
                deep = top + TIP_CLEARANCE - z            # 0: lying on top of the studs; STUD: all the way on
                if deep >= IN:
                    break
                if not again:                             # let go now, and the press would shove it aside (2026-12-23)
                    raise BuildError(f"the brick is only {deep * 1000:.1f} mm onto the studs")
                p.log(f"  only {deep * 1000:.1f} mm onto the studs; looking for them again")
                self.go(self.shifted(p.flange(), z=0.004), SLOW)
        except ArmError as e:
            self.rise()
            raise BuildError(f"{e}. {p.arm.name} still holds the brick, clear of the plate") from None
        p.log(f"{deep * 1000:.1f} mm onto the studs after sliding {seconds:.1f} s, {np.round(found * 1000, 1)} mm from the aim")
        self.lap("fit")
        T_on = self.shifted(T_place, *found)
        self.note("let go", T_on)                         # first: if the gripper's answer gets lost, the brick is on all the same
        p.gripper.open(speed=100)
        p._holding(None)
        self.learned = self.learned + (R.T @ np.r_[found, 0.0])[:2]
        self.go(self.shifted(p.flange(), z=0.014), CARRY)
        error, tilt = self.press_top(brick, T_on, top)
        self.note(None, None)
        self.lap("press")
        self.built.append(brick)
        return Placed(error, tilt, found, seconds)

    def go_on(self, brick: Brick, hand: tuple[str, np.ndarray], loose: Loose | None = None) -> Placed:
        """Finish a brick a stopped run left in the hand, or put down but not pressed yet. loose: where it was fetched."""
        state, T = hand
        self.laps = {}
        self.lap(None)
        if state == "let go":
            self.p.gripper.open(speed=100)
        self.rise()
        if state == "held":
            if not self.has_brick(self.p.gripper.state()):
                if loose is not None:                     # stopped just before the jaws had it
                    return self.place(brick, loose)
                raise BuildError("the brick isn't in the hand any more. Put it with the loose ones and start again with --look")
            self.p._holding(0.0)
            return self.put(brick, T)
        self.p.gripper.move(0, speed=100)
        self.ready([self.shifted(T, z=HOVER)], "Over the brick to press")
        error, tilt = self.press_top(brick, T, self.plate_z + brick.layer * BRICK)
        self.note(None, None)
        self.lap("press")
        self.built.append(brick)
        return Placed(error, tilt, np.zeros(2), 0.0)

    def carry(self, T_grip: np.ndarray, got: BrickPose, target: np.ndarray, turn: float, top: float) -> np.ndarray:
        """The flange pose that puts the brick gripped at `got` on `target`, turned by that much, its underside on the stud tops."""
        c, s = math.cos(turn), math.sin(turn)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        move = transform(R, np.r_[target - R[:2, :2] @ got.center, top])
        T = self.p.cal.T_base_table
        return T @ move @ inverse(T) @ T_grip

    @contextmanager
    def _nudging(self):
        """Gives send(offset): steer the hand to where it is now plus offset (x, y, z; table frame, a few mm), 125 times
        a second, without turning it."""
        from .kinematics import flange_pose, lowest_point
        q0 = self.p.arm.joints()
        F = flange_pose(q0)

        def moved(q):
            G = flange_pose(q)
            W = G[:3, :3] @ F[:3, :3].T
            return np.r_[G[:3, 3] - F[:3, 3], 0.5 * np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]])]
        J = np.column_stack([moved(q0 + d) / 1e-6 for d in 1e-6 * np.eye(6)])
        if np.linalg.cond(J) > 200:
            raise BuildError("the arm is too stretched or folded here to slide sideways")
        K = np.linalg.inv(J)[:, :3] @ self.p.cal.T_base_table[:3, :3]
        # The fingertips work a few mm over the table here, far under min_height. Sideways and down this only ever
        # goes as far as the offsets in _slide allow, with the force watched; the floor is just below that.
        floor = lowest_point(q0, self.p.arm.cfg.tool_length)[0] - STUD - 0.0025
        with self.p.arm.stream(hz=1 / TICK, floor=floor) as s:
            yield lambda offset: s.send(q0 + K @ offset)

    def search(self, T_place: np.ndarray, expect: float) -> tuple[np.ndarray, float, np.ndarray]:
        """Lower the brick until it touches and slide it until it drops in. (offset, seconds, free-air force)"""
        for left in (2, 1, 0):
            try:
                first, zero = self.feel(self.shifted(T_place, z=HOVER) if left == 2 else self.shifted(T_place, z=0.004), expect, slack=0.003)
                if first < expect - 0.001:                # it went in at the first touch
                    base = inverse(self.p.cal.T_base_table)
                    return (base @ self.p.flange())[:2, 3] - (base @ T_place)[:2, 3], 0.0, zero
                return *self._slide(T_place, first), zero
            except LinkDropped as e:
                if not left:
                    raise
                self.p.log(f"  {e}. Trying that part again")
                self.p.sleep(0.5)
                self.p.line(self.shifted(self.p.flange(), z=0.003), SLOW)

    def _slide(self, T_place: np.ndarray, first: float) -> tuple[np.ndarray, float]:
        base = inverse(self.p.cal.T_base_table)
        offset, slid, held, last = np.zeros(3), 0.0, 0.0, []
        start = (base @ self.p.flange())[:2, 3]
        zero = self.zero
        with self.nudging() as send:
            for n in range(int(60 / TICK)):
                last = (last + [self._force() - zero])[-3:]
                f = np.median(last, axis=0)
                if last[-1][2] > HARD_LIMIT or np.hypot(*f[:2]) > SIDE_LIMIT:
                    raise BuildError(f"too much force while sliding ({last[-1][2]:.0f} N down, {np.hypot(*f[:2]):.0f} N sideways)")
                if n * TICK > 0.3 and np.hypot(*f[:2]) > KEYED:
                    offset[:2] = (base @ self.p.flange())[:2, 3] - start
                    for _ in range(int(0.8 / TICK)):      # the studs have it: give way to them
                        side = (self._force() - zero)[:2]
                        offset[:2] += np.clip(GIVE * side, -0.003, 0.003) * TICK
                        send(offset)
                    break
                sunk = first - self.height()
                if sunk > SUNK:
                    break
                searching = n * TICK > 0.3                # before that, just push
                if n == int(0.3 / TICK) and sunk < 0.0004:
                    first -= max(sunk, 0.0)               # only squashed by the push, not dropping in
                    sunk = 0.0
                falling = sunk > 0.0002 or (searching and f[2] < 0.5 * SEARCH_PUSH)
                if falling and held < 1.0:                # an opening: stay where it began, the arm trails a bit
                    if held == 0.0:
                        offset[:2] = (base @ self.p.flange())[:2, 3] - start
                    held += TICK
                elif searching:
                    if not falling:
                        held = 0.0
                    slid += SLIDE * TICK
                    at = spiral(slid)
                    if at is None:
                        raise BuildError(f"the studs weren't found within {REACH * 1000:.1f} mm of the aim")
                    offset[:2] = at
                offset[2] += np.clip(YIELD * (f[2] - SEARCH_PUSH), -0.003, 0.003) * TICK
                offset[2] = np.clip(offset[2], -STUD - 0.0015, 0.002)
                send(offset)
            else:
                raise BuildError("the brick neither dropped in nor finished its search")
        if not self.has_brick(self.p.gripper.state()):
            raise BuildError("the brick slipped out of the fingers while pressing")
        return (base @ self.p.flange())[:2, 3] - (base @ T_place)[:2, 3], n * TICK

    def neighbour(self, brick: Brick) -> int:
        """+1 or -1: the end (along its length) that adjoins a brick already there; 0 if neither does."""
        if brick.turn:
            brick, built = brick.over(), [o.over() for o in self.built]
        else:
            built = self.built
        for o in built:
            if o.layer == brick.layer and o.row < brick.row + brick.rows and brick.row < o.row + o.rows:
                if o.col == brick.col + brick.cols:
                    return 1
                if o.col + o.cols == brick.col:
                    return -1
        return 0

    def press_top(self, brick: Brick, T_at: np.ndarray, top: float) -> tuple[float, float]:
        """Closed fingertips on top, once in the middle. Only if that leaves it off its height: near the neighbour, if there is
        one, and in the middle again. T_at: the flange pose at which the brick was let go. (height error, change by pressing again)"""
        p, want = self.p, top + BRICK                     # its stud tops, once it is fully on
        try:
            p.gripper.begin(0)                            # they close on the way there
            T_top = self.shifted(T_at, z=want - (top + TIP_CLEARANCE))
            side = self.neighbour(brick)
            jaws = p.cal.T_base_table[:3, :3].T @ T_at[:3, :3] @ np.r_[jaw_axis(p.cal.T_flange_cam)[:2], 0]        # they were across its length
            yaw = math.atan2(jaws[1], jaws[0]) + math.pi / 2
            way = np.array([math.cos(yaw), math.sin(yaw)])
            if way @ [math.cos(self.grid.yaw + brick.turn), math.sin(self.grid.yaw + brick.turn)] * (side or 1) < 0:
                way = -way
            far = 0.012 if brick.size[0] > 2 else -0.004
            z = []
            for d in (0.004, *([far] if side else []), 0.004):       # always on two studs, never between four
                if z:
                    self.go(self.shifted(p.flange(), z=0.003), SLOW)                         # clear of the studs before going sideways
                self.go(self.shifted(T_top, *(way * d), z=0.003), CARRY if not z else SLOW)
                if not z:
                    p.gripper.move(0, speed=100)          # closed for certain before they touch anything
                z.append(self.press(want))
                if len(z) == 1 and abs(z[0] - want) <= LEVEL:
                    break
        finally:
            self.rise()
        error = z[-1] - want
        tilt = z[-1] - z[0]
        p.log(f"pressed {len(z)}x: top is {error * 1000:+.1f} mm from fully on")
        if abs(error) > LEVEL:
            raise BuildError(f"the brick isn't fully on: its top is {error * 1000:+.1f} mm off")
        return error, tilt

    def press(self, want: float) -> float:
        """One press down here. Returns the height at which the fingertips come off again: not squashed by the push."""
        from .geometry import to_pose
        arm, zero = self.p.arm, self.rest()
        z, f = self.push(self.height() - want + 0.002, PRESS, zero, PRESS_SPEED)
        if f < TOUCH:
            raise BuildError("there is no brick where it was put down")
        try:
            arm.move_linear(to_pose(self.shifted(self.p.flange(), z=0.003) @ self.p.T_ft), 0.005, wait=False)
            seen, busy = [], True
            while busy:
                busy = arm.poll()
                seen.append(((self._force() - zero)[2], self.height()))
                if busy and len(seen) > 10 and all(f < TOUCH / 2 for f, _ in seen[-10:]):
                    arm.stop()                            # off it: the rest of this slow lift shows nothing
                    break
                if busy:
                    self.p.sleep(0.002)
            on = [b for (f, _), (g, b) in zip(seen, seen[1:]) if min(f, g) >= TOUCH]       # two in a row: not a spike
            z = on[-1] if on else z
        except LinkDropped as e:                          # pressed already; only the measuring is left
            self.p.log(f"  {e}. Measuring again")
            self.p.sleep(0.5)
            self.p.line(self.shifted(self.p.flange(), z=want + 0.003 - self.height()), SLOW)
            z, _ = self.feel(self.p.flange(), want, slack=0.003)
        except BaseException:
            arm.stop()
            raise
        return z

    @staticmethod
    def has_brick(s) -> bool:
        return s.holding and abs(s.position / 1000 * 0.026 - 0.0160) <= 0.0015

    # where to look from

    def choose_view(self, *points) -> tuple[float, float]:
        """One camera turn and distance that works over all of them."""
        if self.p.ws is None:
            return TURNS[0], LOOKS[0]
        for d in LOOKS:
            for t in sorted(TURNS, key=lambda t: t != self.turn):     # the same as before if it works: errors repeat, and learned covers them
                if all(self.reachable(self.views(c, self.plate.yaw, t, d)) for c in points):
                    return t, d
        raise LimitError("no camera angle works there")

    def reachable(self, options) -> bool:
        from .autocal import inverse_kinematics
        for T in options:
            q = inverse_kinematics(T, self.p.ws.start)
            if q is not None and self.p.ws.problem(q, q) is None:
                return True
        return False

    def look(self, center, yaw, turn, dist, what) -> None:
        self.p.joint_move(self.views(center, yaw, turn, dist), what)


@dataclass(frozen=True)
class Plan:
    """One way to do a brick: flange poses for gripping it and for setting it on the stud tops, the joints above both."""
    grip: np.ndarray
    place: np.ndarray
    q_grip: np.ndarray | None
    q_place: np.ndarray | None
    travel: float


def fits(brick: Brick, spot: Seen) -> bool:
    return (None in (brick.colour, spot.colour) or brick.colour == spot.colour) and brick.size == spot.studs


def rehearse(b: Builder, todo: list[Brick], loose: list[np.ndarray]) -> list[int]:
    """Which loose brick goes where in the design, checked on paper: the arm can see, grip and place each one with a clear way
    in between. The first in the list that will do is taken. Returns indices into loose."""
    ws, out, q = b.p.ws, [], b.p.ws.start
    all_seen, built = b.seen, b.built

    def way(q0, q1):
        return ws.connect(q0, q1) or (ws.connect(q0, ws.start) and ws.connect(ws.start, q1))
    try:
        for n, brick in enumerate(todo, 1):
            name = " ".join(filter(None, (brick.colour, "2x2" if brick.size == (2, 2) else "")))
            why = f"no loose {name}".rstrip() + " brick left"
            later = {o.colour for o in todo[n:]} - {None}     # any colour will do: leave those that others need
            for k in sorted(range(len(loose)), key=lambda k: brick.colour is None and b.colour_at(loose[k]) in later):
                if k in out or not fits(brick, b.spot(loose[k])):
                    continue
                try:
                    b.choose_view(loose[k])               # raises if the wrist camera can't get over it
                except LimitError as e:
                    why = e
                    continue
                if not b.grip_yaws(loose[k]):
                    why = "another loose brick is too close beside it"
                    continue
                plans = b.plans(brick, loose[k])
                good = next((x for x in plans if way(q, x.q_grip) and way(x.q_grip, x.q_place)), None)
                if good is None:
                    why = "no clear path" if plans else "gripping or placing it is out of reach"
                    continue
                q = good.q_place
                out.append(k)
                b.seen = [s for s in b.seen if np.linalg.norm(s.xy - loose[k]) > 0.012]           # taken: more room for the next
                b.built = [*b.built, brick]
                break
            else:
                raise LimitError(f"brick {n} of these {len(todo)}: no loose brick works ({why})")
    finally:
        b.seen, b.built = all_seen, built
    return out
