"""Build with 2x4 LEGO bricks on the baseplate: `ur build designs/pyramid.yaml`.

Once, at the start: look at the plate's studs and touch them with closed fingertips for their true height; look at every
loose brick. All of it is written down (NOTES_FILE), so a run that stopped goes on from there without looking again.
Every brick:
  straight to a loose brick, grip it across its width (only if the grip misses: look at that one again)
  lower it until it touches; keep a light, even push and slide it along a small spiral, without lifting or stopping,
  until it drops into the studs; push it on
  let go, close the fingers and press the top once in the middle, and once beside the brick it adjoins, if any
  as the fingers come off, the top must be one brick above the studs. A brick that isn't on stands up to 1.7 mm higher

What goes wrong is put right if `mends` allows it, at most that many times per brick (urcell.build_two does; `ur build` stops):
  still in the hand        put it down on the table, look, grip it afresh, try again; the next time with a spare brick
  let go, but not right    look where it is. In its place and nearly down: press again, at both ends. Else take it off and
                           place it again. If the camera can't tell, nothing is touched and the build stops
  lost                     look over the plate, then the table from above; take it from there. Not found: feel that nothing lies
                           on the model, then a spare
Every brick is looked at once more after it was pressed.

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
LOOKED = REPO_ROOT / "logs" / "looks"      # close-ups that showed no brick

# forces, N, on top of whatever the sensor reads in free air
TOUCH = 5.0                  # "something is there"
SEARCH_PUSH = 15.0           # while feeling for the studs
SEAT_PUSH = 20.0             # once they're found, brick still in the fingers
PRESS_SPEED = 0.004          # m/s
PRESS = 40.0                 # closed fingertips on top of the brick
HARD_LIMIT = 60.0            # never more than this: stop and back off
SIDE_LIMIT = 25.0            # sideways, while pressing
GAP = 0.0016                 # m away from the brick it goes beside, on the way down: there are 0.2 mm between them, and the aim is up to 1.1 mm
                             # off, so straight down it met the other one's edge (brick 7 of the house, 2026-12-25). Then it slides over.
KEYED = 12.0                 # sideways while sliding: twice what rubbing gives, so the studs already hold the brick

FEEL_SPEED = 0.006           # m/s, whenever contact is expected
SLOW = 0.05                  # m/s the last centimetre or two before that
CARRY = 0.25                 # m/s in the open; the cap in arms.yaml
EMPTY = 1.25                 # so many times faster do the joints go without a brick, up to the cap in arms.yaml
FEEL_FAST = 0.010            # m/s until something is touched, where it only has to be found, not measured. From contact to standstill take about
                             # 0.03 s (the middle one of 3 readings at 125 Hz, the command, 1 ms of braking): 0.3 mm, at 40 N/mm 12 N on top of TOUCH
IN = 0.00095                 # m onto the studs, measured from where they were felt, before the hand lets go: with less it looks for them again
LIFTS = 15                   # tries, a second and more apart, to go up with a brick while the other arm is in the way
HALF_IN = 0.0006             # and after looking twice this will do: it is pressed. Of 4 real bricks 0.7 to 0.8 on, one went on so (17 s) and one after
                             # one repair (24 s); back to the table and twice more took 69 s (brick 4 of the pyramid, 2026-12-30)
CLEAR = 0.0005                 # m over the studs while a brick is moved across to the one beside it
SUNK = 0.0008                # m past first contact that means "on the studs"
RING, REACH = 0.0004, 0.0028 # m, the spiral: between its rings, and farthest. Well below 4 mm, so never onto the next stud. With 1.6 bricks 7,
                             # 16 and 19 of the house weren't found and went back to the table (2026-12-25), which takes longer than looking on
SLIDE = 0.004                # m/s along the spiral, the first time over it
AGAIN = 0.003                # and if that finds nothing, the same way back to the middle before the brick goes back to the table: 36 s for both; the
                             # one round at 2 mm/s until 2026-12-29 took 31 s, and a repair takes 50 s or more
STUCK_IN = 0.35              # s: an opening the brick doesn't sink any deeper into for so long isn't its place. Until 2026-12-29 1 s, however it went
DROP = 0.0045                # m/s down at most while it falls into an opening. 0.1 s behind (servoJ), 40 N/mm: 18 N on top of what the push asks for
TICK = 0.008                 # s, steering while sliding
LET_GO = 740                 # per mille: jaws opened that far (19.2 mm) are 1.6 mm clear of the brick on both sides, and the hand may rise
GIVE = 0.0002                # m/s sideways per newton, once the studs have hold of the brick
YIELD = 0.0001               # m/s of up or down per newton of too much or too little push
LEVEL = 0.0006               # m, how far too high a pressed brick's top may be
DEEP = 0.003                 # and how far too low: no brick can go on too far, so that is only the stack giving way or the felt height being off.
                             # Any lower, something is missing. (Brick 18 of the house was taken off for 0.8 mm too low, 2026-12-25.)
PULL = 6.0                   # N: a brick that resists being lifted is on, and stays on, whatever the camera says (the user's rule). Pulling
# harder took whole columns out of the model: four blue ones on 2026-12-25, three brown ones on 2026-12-28, there at 25 N because the camera was "sure"
ON_ITS_SIDE = 0.0119       # m between the fingers with a brick that lies on its side: 9.6 and a stud; 12.1 measured on 2026-12-28
STRAY_CLEAR = 0.070        # m from the middle of a low brick's place to one left lying on the plate: open fingers, and half of it
ASK = "PLEASE HELP"          # in the reason for giving up: a person has to do something, so nothing starts again by itself
GRIP_FORCE = 80              # %, about 40 N, twice the push: pressing must not slide the brick up the fingers
LOOSE = Spec(length=0.0318, width=0.0158, body_height=BRICK, height=BRICK + STUD)
SIZES = ((4, 2), (2, 2))           # studs along and across
JAWS = (0.031, 0.012)            # m, half of what the open jaws take up across and along a brick: 13 mm open, 16 mm of finger, 2 spare
BETWEEN = 0.011              # m, half of the gap between the open jaws, 2 spare: what is in there isn't touched
ASIDE = (0.065, -0.065)       # m to the side of the brick, for looking at it. Right above it the camera sees the ceiling lamps mirrored in its
                              # top: 18 of 36 found there, 41 of 43 from 55 mm or more beside it (real pictures, 2026-12-25)
LOOKS = (0.22, 0.28)         # m, camera to table; 0.21 is right at the table clearance, and a real arm is a few mm off the model
NEAR, STRAIGHT = 0.0025, math.radians(4)      # a brick this close to its place may be pressed again there; any farther it is taken off
CAUGHT = 0.00165             # m too high at most, for pressing its ends to be any use: at 1.7 it only lies on the studs. It was 1.3, and
                             # brick 8 at 1.4 was taken off three times before it was pressed at its place, and was on (2026-12-28)
GAINING = 0.0002             # m a round of pressing both ends has to bring, for another one
NEARBY = 0.0012              # m around where a brick was let go to search for the studs when it is put back there: they are right there
STALE_AIM = 0.0008           # m of learned offset that is worth leaving out for a second search before the brick goes back to the table
OTHER_STUD, OTHER_WAY = 0.004, math.radians(10)     # a brick that is all the way down is on the right studs, or 8 mm off
PLATE_SEEN = 0.85            # share of the free plate that has to be in view to say that nothing fell on it
OVER_TOWER, BESIDE = 0.012, 0.045     # m, open fingers with a brick stay this far over what is built, wherever they are this near to it
TURNS = (0, 60, -60, 30, -30, 90, -90)      # deg, camera against the brick; the same for brick and studs
FIX_FILE = REPO_ROOT / "calibration" / "look_fix.json"         # what the wrist cameras get wrong, from scripts/fit_looks.py; works without it
GLIMPSE = 0.6                # how well the outline of a brick beside the one looked at has to match; the poorest good look of its own has 0.62
PATCH = 0.034                # m around a brick's middle that must be in the picture
LOW = 0.75                   # share of the picture's height below which the gripper hides things
UNSEEN = 0.0                 # Loose.match of a brick only the overhead camera has seen yet


def place_of(brick) -> str:
    """Its place in the model, as the notes write it."""
    return f"{brick.col},{brick.row},{brick.layer}"


class BuildError(PickError):
    pass


class InHand(BuildError):
    """It didn't go on, and the arm still has it in its jaws: worth another try."""


class Astray(BuildError):
    """The hand let go of it, or lost it, and it isn't on as it should be. high: m, its top against where it should be, if felt."""

    def __init__(self, text: str, high: float | None = None):
        super().__init__(text)
        self.high = high


class Firm(BuildError):
    """The brick to be taken off is really on."""


class GaveUp(BuildError):
    """Tried often enough. The arm is out of the way and nothing is in a hurry."""


def swap(new: Path, path: Path, patience: float = 3.0) -> None:
    """new takes the place of path. Windows refuses that while any program has path open, if only to read it: our own page did, and it
    ended a build at brick 11 (2026-12-30). Whoever reads it is done in milliseconds."""
    end = time.monotonic() + patience
    while True:
        try:
            new.replace(path)
            return
        except PermissionError:
            if time.monotonic() > end:
                raise
            time.sleep(0.01)


class Stuck(ArmError):
    """It holds a brick and can't go up with it. Not a BuildError: those are put right by fetching another brick, and the hand is full."""


class Missing(VisionError):
    """The camera sees the place, and no brick there."""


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
        two studs thick, and nothing may be there yet; opened to let go they reach nearly three studs. A square brick has two ways."""
        out = []
        for t in (0.0, math.pi / 2):
            b, others = (self.over(), [o.over() for o in built]) if t else (self, built)
            if b.cols < b.rows:
                continue
            side = {(c, r) for c in range(b.col, b.col + b.cols) for r in (b.row - 2, b.row - 1, b.row + b.rows, b.row + b.rows + 1)}
            mid, half, reach = b.middle, JAWS[1] / PITCH, JAWS[0] / PITCH
            opened = [o for o in others if o.layer >= b.layer and o.row != b.row and abs(o.middle[0] - mid[0]) < o.cols / 2 + half - 1e-6
                      and b.rows / 2 - 1e-6 < abs(o.middle[1] - mid[1]) + o.rows / 2 and abs(o.middle[1] - mid[1]) - o.rows / 2 < reach - 1e-6]
            if not opened and not any(o.layer >= b.layer and o.studs() & side for o in others):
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
        swap(new, self.path)                              # never half a file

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


def look_fix(cal, path: Path = FIX_FILE) -> tuple[np.ndarray, np.ndarray] | None:
    """(a, M): a wrist camera sees everything a + M f off, in its own axes, f being how far beside its foot it is. The camera's place on the
    flange is only known to 1-2 mm and 0.5 deg: on 738 real sightings (2026-12-28) one and the same brick was seen up to 2.2 mm apart
    from different sides, and 0.2 mm (95 of 100: 0.7) once this was taken off. Only for the calibration it was measured with."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))[cal.arm]
        if np.abs(np.array(d["T_flange_cam"]) - cal.T_flange_cam).max() > 1e-9:
            return None
        return np.array(d["a"]), np.array(d["M"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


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
        self.mends = 0                                    # how often one brick may be put right; 0: stop at once
        self.tries: dict[Brick, int] = {}
        self.half: list[Brick] = []                       # pressed once though they were hardly on their studs
        self.known: dict[str, str] = {}                   # see TwoNotes: what was found out once isn't measured again
        self.strays: list[list[float]] = []
        self.source: Loose | None = None                  # where the brick in work lay on the table, and its colour
        self.spares: list[Seen] = []                      # loose bricks no part of the plan, only seen from above
        self.restock: Callable[[Loose], None] = lambda loose: None     # told that the brick in work is now this loose one
        self._pressed = False
        self.beside = np.zeros(2)                         # how far off its middle the brick is held, at its place
        self.errors, self.levelled = [], False            # see level()
        self.seen_on = None                               # the last picture of a brick on the plate, and where it was taken from
        self.fix: tuple[np.ndarray, np.ndarray] | None = None           # see look_fix
        self.as_needed = False                            # look at loose bricks only when they are wanted, not all at the start
        self.felt = False                                 # the height of the plate's studs is known from an earlier run
        self.proved: set[Brick] = set()                   # seen in their places, beyond doubt, after they were pressed
        self.looked = None                                # the last close-up of loose bricks, and where it was taken from
        self.sure = True                                  # did the last look at the plate see all of the brick's outline?
        self.laps: dict[str, float] = {}
        self._lap = time.perf_counter()
        p.spec = LOOSE
        if (cfg := getattr(p.arm, "cfg", None)) is not None:                # None: only planning
            p.arm.brisk, p.empty_v = True, min(EMPTY * p.v, cfg.motion.max_joint_speed)
        if p.ws is not None:
            own = p.ws.own
            p.ws.own = lambda path: (own(path) if own else None) or (self.tower(path) if np.ndim(path) == 2 else None)
        self.keep_all = False
        self.reach = REACH                                # how far _slide searches for the studs
        self.let_go: tuple | None = None                  # (brick, flange pose, found offset in the flange frame) of the last one let go
        self.owed = np.zeros(2)                           # what the aim in work already has of that offset; learned once the brick is on
        self.T_held: np.ndarray | None = None
        self.near = False                                 # the hand is just above the place, the brick in it: no trip there
        self.reseated: set[Brick] = set()                 # put back once where they were let go; the next time they are looked at
        self.reaimed: set[Brick] = set()                  # searched for a second time without what was learned
        self.gone: Brick | None = None                    # the press went into thin air: its place needn't be felt again
        self.unswept = False                              # a lost brick wasn't looked for: it could lie on the model
        self.refused: list[np.ndarray] = []               # table xy of loose bricks the controller won't let the hand down to
        self.away, self.gap = np.zeros(2), 0.0            # which way to stay off the brick beside this one's place, and how far
        self.see_studs, self.see_brick, self.nudging = self._see_studs, self._see_brick, self._nudging
        self.see_on, self.see_strays, self.glimpse = self._see_on, self._see_strays, self._glimpse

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
        g = find_studs(image, self.p.cal.optics, T, self.plate, near, self.plate_z)
        at = g.at(*near)
        return replace(g, origin=g.origin + self.trued(at, T) - at)

    def trued(self, xy: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Where something seen at xy (table) really is, without what this camera is known to get wrong. T: table <- camera."""
        if self.fix is None:
            return xy
        a, M = self.fix
        return xy - T[:2, :2] @ (a + M @ (T[:2, :2].T @ (xy - T[:2, 3])))

    def _see_brick(self, rough):
        from .studs import COLOURS, find_brick_2x4
        image, T = self.looked = self._picture()
        known, found, why = self.colour_at(rough), [], None
        for colour in [known] if known else COLOURS:
            try:
                at = find_brick_2x4(image, self.p.cal.optics, T, rough, studs=self.spot(rough).studs, colour=colour)
                found.append(replace(at, center=self.trued(at.center, T)))
            except VisionError as e:
                why = e if why is None or "no " + colour not in str(e) else why
        self._keep(image, T, rough, known, None if found else why)
        if not found:
            raise why
        return min(found, key=lambda b: np.linalg.norm(b.center - rough))

    def _glimpse(self, rough, image, T) -> Loose | None:
        """A brick that wasn't aimed at, in the same picture; None unless it is plain to see."""
        from .studs import find_brick_2x4
        s = self.spot(rough)
        if s.colour is None:
            return None
        try:
            at = find_brick_2x4(image, self.p.cal.optics, T, rough, studs=s.studs, colour=s.colour)
        except VisionError:
            return None
        m = math.pi / 2 if s.studs[0] == s.studs[1] else math.pi
        turn = (at.yaw - s.yaw + m / 2) % m - m / 2
        at = replace(at, center=self.trued(at.center, T))
        return at if at.match >= GLIMPSE and abs(turn) < math.radians(10) and np.linalg.norm(at.center - rough) < 0.012 else None

    def in_picture(self, xy, T: np.ndarray, z: float = BRICK) -> tuple[float, float] | None:
        """Where in the picture from there (table <- camera) a brick at that place is, px; None if not all of it is in clear view."""
        o, p = self.p.cal.optics, (inverse(T) @ np.r_[xy, z, 1])[:3]
        if p[2] < 0.1:
            return None
        u, v, m = p[0] / p[2] * o.fx + o.cx, p[1] / p[2] * o.fy + o.cy, PATCH / p[2] * o.fx
        return (u, v) if m < u < o.width - m and m < v < o.height * LOW else None

    def others_seen(self, roughs: dict[int, np.ndarray]) -> dict[int, Loose]:
        """Which of these the last picture shows too. Real ones show five bricks at once, and a look of its own takes 3 s."""
        if self.looked is None:
            return {}
        image, T = self.looked
        return {k: at for k, r in roughs.items() if self.in_picture(r, T) and (at := self.glimpse(r, image, T)) is not None}

    def most_at_once(self, ways, others: list[np.ndarray]):
        """Those ways to look first that show the most of the others too, away from the middle of the picture, where the lamps' reflections are."""
        if not others or self.p.ws is None:
            return ways

        def shown(way) -> int:
            spot, turn, d = way
            T = inverse(self.p.cal.T_base_table) @ self.views(spot, self.plate.yaw, turn, d)[0] @ self.p.cal.T_flange_cam
            at = [self.in_picture(r, T) for r in others]
            return sum(p is not None and abs(p[0] - self.p.cal.optics.width / 2) > 150 for p in at)
        return sorted(ways, key=shown, reverse=True)

    def _keep(self, image, T, rough, colour, why) -> None:
        """Save a close-up that showed no brick, or every one if self.keep_all, with where it should be: to see why afterwards."""
        if why is None and not self.keep_all:
            return
        import cv2
        try:
            LOOKED.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%H%M%S')}-{self.p.arm.name}-{colour}-{'ok' if why is None else 'MISSED'}-{int(time.monotonic() * 1000) % 1000:03d}"
            cv2.imwrite(str(LOOKED / f"{name}.png"), image)
            (LOOKED / f"{name}.json").write_text(json.dumps(dict(T=T.tolist(), rough=list(map(float, rough)), colour=colour, why=str(why or ""),
                                                 studs=list(self.spot(rough).studs), yaw=float(self.spot(rough).yaw))), encoding="utf-8")
        except (OSError, cv2.error) as e:
            self.p.log(f"  couldn't save the picture: {e}")

    def _see_on(self, brick: Brick, want: np.ndarray, top: float) -> Loose:
        """The brick that should be at `want`, its underside at height top. Another colour only counts exactly there: beside it,
        that is just another brick. Raises Missing if there is none, VisionError if the picture doesn't settle it."""
        self.seen_on = self._picture()
        return self.judge_on(brick, want, top)

    def judge_on(self, brick: Brick, want: np.ndarray, top: float) -> Loose:
        """_see_on, from the last picture of the plate."""
        from .studs import COLOURS, find_brick_2x4
        image, T = self.seen_on
        known = brick.colour or (self.source.colour if self.source else None)
        why, self.sure = None, True
        for colour in [known] if known else [c for c in COLOURS if c != "white"]:                # the plate is white
            try:
                at = find_brick_2x4(image, self.p.cal.optics, T, want, z=top, studs=brick.size, colour=colour)
                return at if self.off(brick, at, NEAR, STRAIGHT) is None else self.second_opinion(brick, at, image, T, want, top, colour)
            except VisionError as e:
                if why is None or not str(e).startswith("no "):
                    why = e
        if not str(why).startswith("no "):
            if not known:
                raise why
            from .onplate import find_among
            self.sure = False                             # others of its colour touch it: judged by what of it shows beside them
            yaw = (self.grid or self.plate).yaw + brick.turn
            return find_among(image, self.p.cal.optics, T, want, top, brick.size, known, self.boxes(brick), yaw)
        for colour in [c for c in COLOURS if known and c not in (known, "white")]:
            try:
                at = find_brick_2x4(image, self.p.cal.optics, T, want, z=top, studs=brick.size, colour=colour)
            except VisionError:
                continue
            if self.off(brick, at) is None:
                return at
        raise Missing(f"there is {why}")

    def second_opinion(self, brick: Brick, at: Loose, image, T, want, top, colour: str) -> Loose:
        """Colour alone ran the brick together with the one beside it: in some light a yellow one counts as brown, and brown brick 13 of the
        house, in its place, was seen 10 mm off and pulled out with the two under it (2026-12-28). onplate knows what stands where.
        Only what both see counts as sure."""
        from .onplate import find_among
        try:
            other = find_among(image, self.p.cal.optics, T, want, top, brick.size, colour, self.boxes(brick), (self.grid or self.plate).yaw + brick.turn)
        except VisionError:
            self.sure = False
            return at
        self.sure = bool(np.linalg.norm(other.center - at.center) < 0.003)
        return at if self.sure else other

    def boxes(self, brick: Brick) -> list:
        """What else is built, for urcell.onplate."""
        from .onplate import box
        g = self.grid or self.plate
        return [box(g.at(*o.middle), g.yaw + o.turn, o.size, self.plate_z + o.layer * BRICK) for o in self.built if o != brick]

    def _see_strays(self, brick: Brick, pictures) -> tuple[list[np.ndarray], float]:
        from .onplate import strays
        g, m = self.grid or self.plate, (PLATE_STUDS - 1) / 2
        return strays(pictures, self.p.cal.optics, g.at(m, m), g.yaw, PLATE_STUDS * PITCH / 2 - 0.006, self.plate_z, self.boxes(brick))

    def colour_at(self, xy) -> str | None:
        """The colour of the loose brick there; None if nobody looked."""
        return self.spot(xy).colour

    def spot(self, xy) -> Seen:
        """What was seen there from above; a 2x4 along the plate if nobody looked."""
        near = min(self.seen, key=lambda s: np.linalg.norm(s.xy - xy), default=None)
        if near is None or np.linalg.norm(near.xy - xy) >= 0.03:
            return Seen(np.asarray(xy, float), None, self.plate.yaw)
        return near if near.yaw is not None else near._replace(yaw=self.plate.yaw)

    def grip_yaws(self, xy, yaw: float | None = None, studs=None, others: list[Seen] | None = None) -> list[float]:
        """Which way the jaws can go round the loose brick there: across its length, a square one either way, and never
        where a finger would come down on another loose brick. others: what stands around it, if it isn't on the table."""
        s = self.spot(xy) if others is None else Seen(np.asarray(xy, float))
        yaw, studs, out = s.yaw if yaw is None else yaw, studs or s.studs, []
        for y in (yaw, yaw + math.pi / 2)[:2 if studs[0] == studs[1] else 1]:
            u, free = np.array([math.cos(y), math.sin(y)]), True
            for o in self.seen if others is None else others:
                if others is None and np.linalg.norm(o.xy - s.xy) < 0.012:
                    continue                              # itself
                d, a = o.xy - xy, (self.plate.yaw if o.yaw is None else o.yaw) - y
                half = np.abs([[math.cos(a), math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array(o.studs) * PITCH / 2
                along, across = abs(d @ u), abs(d @ [-u[1], u[0]])
                between = others is not None and across + half[1] < BETWEEN              # in line with it, as in a wall
                free &= bool(along > half[0] + JAWS[1] or across > half[1] + JAWS[0] or between)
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

    def allowed(self, T: np.ndarray) -> bool:
        """Would the controller take the hand there? It refused brick 8's loose one, in reach on paper, with the hand already over it
        (99 s, 2026-12-28). Only for choosing: from elsewhere its answer may differ, so nothing is ruled out by it."""
        from .geometry import to_pose
        ask = getattr(self.p.arm, "allows", None)
        return ask is None or bool(ask(to_pose(T @ self.p.T_ft)))

    def standing(self, brick: Brick, level: int | None = None) -> list[Seen]:
        """The other bricks on the plate that reach as high as this one, or as one on that layer."""
        g = self.grid or self.plate
        return [Seen(g.at(*o.middle), None, g.yaw + o.turn, o.size) for o in self.built if o.layer >= (brick.layer if level is None else level) and o != brick]

    def plans(self, brick: Brick, center, yaw: float | None = None, studs=None, under: float = 0.0,
              level: int | None = None) -> list["Plan"]:
        """Every way to take the loose brick there and set it down as the design says, the least joint travel first.
        under: height of what it lies on; above 0 it is on the plate, among the bricks there, on layer `level` (else its own)."""
        out, grid, ws, center = [], self.grid or self.plate, self.p.ws, np.asarray(center, float)
        ways = [(y, 0.0) for y in self.grip_yaws(center, yaw, studs, self.standing(brick, level) if under else None)]
        if under and not ways and yaw is not None and brick.size[0] > 2:       # one stud off its middle, the fingers may pass a neighbour
            ways = [(yaw, o) for o in (0.004, -0.004)
                    if self.grip_yaws(center + o * np.array([math.cos(yaw), math.sin(yaw)]), yaw, studs, self.standing(brick, level))]
        for y, o in ways:
            got = BrickPose(center, y, 0.032, 0.016, None)
            hold = BrickPose(center + o * np.array([math.cos(y), math.sin(y)]), y, 0.032, 0.016, None)
            for T in grasp_flange(self.p.cal, hold, self.p.flange(), under + TIP_CLEARANCE):
                q1 = None if ws is None else self.hover(T)
                if ws is not None and q1 is None:
                    continue
                for t in brick.finger_turns(self.before(brick)):
                    for half in (0.0, math.pi):           # a brick looks the same turned half round
                        turn = (grid.yaw + t + half - y + math.pi) % (2 * math.pi) - math.pi
                        P = self.aim(brick, T, got, turn, under)
                        q2 = None if ws is None else self.hover(P)
                        if ws is None:
                            out.append(Plan(T, P, None, None, abs(turn), (o * math.cos(y + turn), o * math.sin(y + turn))))
                        elif q2 is not None:
                            out.append(Plan(T, P, q1, q2, float(np.abs(q2 - q1).max()), (o * math.cos(y + turn), o * math.sin(y + turn))))
        return sorted(out, key=lambda p: p.travel)

    def views(self, center, yaw: float, turn: float, distance: float) -> list[np.ndarray]:
        b = BrickPose(np.asarray(center, float), yaw + math.radians(turn), 0.032, 0.016, None)
        return look_flange(self.p.cal, b, self.p.flange(), distance)

    def standing_now(self) -> list[Brick]:
        """Everything that may be on the plate by now."""
        return self.built

    def tower(self, path: np.ndarray) -> str | None:
        """Would the fingertips come down into what is built, somewhere on this way between two places? Not for the way
        straight down to a brick's place: that isn't a joint move."""
        from .kinematics import flange_pose
        built = [b for b in self.standing_now() if b.layer]
        if not built:
            return None
        g = self.grid or self.plate
        at, tops = np.array([g.at(*b.middle) for b in built]), np.array([self.plate_z + (b.layer + 1) * BRICK for b in built])
        base = inverse(self.p.cal.T_base_table)
        tips = np.array([(base @ flange_pose(q) @ np.r_[self.p.cal.tip, 1])[:3] for q in path])
        near = np.linalg.norm(tips[:, None, :2] - at[None], axis=2) < BESIDE
        room = np.where(near, tips[:, 2, None] - tops[None], np.inf).min(1)
        if room.min() >= OVER_TOWER or len(room) > 1 and room.min() >= room[0] - 1e-4 and room[-1] > room[0]:
            return None                                   # clear, or on the way up out of there
        return f"the hand {room.min() * 1000:.0f} mm over what is already built"

    # feeling

    def _force(self) -> np.ndarray:
        """Force on the hand, table frame: z up."""
        return self.p.cal.T_base_table[:3, :3].T @ np.asarray(self.p.arm.rx.getActualTCPForce()[:3], float)

    def rest(self) -> np.ndarray:
        """What the sensor reads with nothing touching."""
        for left in (2, 1, 0):
            f = []
            for _ in range(25):
                f.append(self._force())
                self.p.sleep(0.008)
            if np.ptp(np.array(f)[:, 2]) <= 6:
                return np.mean(f, axis=0)
            if left:                                      # a cable may still be swinging
                self.p.sleep(0.6)
        raise BuildError("the force reading isn't steady; something may be pulling on the hand")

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

    def feel(self, T_above: np.ndarray, expect: float, slack: float = 0.006, slow: float = 0.010, last: float = FEEL_SPEED) -> tuple[float, np.ndarray]:
        """From T_above down to first contact, expected with the fingertips at height `expect`; watched and
        slow from `slow` above it. (height, free-air force). last: m/s from `slack` above it on"""
        self.go(T_above, CARRY)
        for gap, speed in ((slow, CARRY), (slack, SLOW)):
            drop = self.height() - expect - gap
            if drop > 0:
                self.p.line(self.shifted(self.p.flange(), z=-drop), speed, guarded=speed == SLOW)
        zero = self.zero = self.rest()
        z, f = self.push(2 * slack, TOUCH, zero, last)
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
        tall = max([b.layer + 1 for b in self.standing_now()], default=0) * BRICK
        up = self.plate_z + max(HOVER, tall + OVER_TOWER) - self.height()
        if up > 0:
            self.go(self.shifted(self.p.flange(), z=up), CARRY)

    def survey(self, near: tuple[float, float], turn: float, dist: float, touch: tuple[float, float], layer: int,
               across: float = 0.0) -> None:
        """See the stud grid around `near`, and feel how high the studs are at `touch` (on the given layer)."""
        p = self.p
        aim = self.plate.at(*near)
        if self.felt:                                     # it is taped to the table: 0.2 mm at most between any two runs
            grid = self.grid = self.studs_from_somewhere(aim, near, turn, dist)
            p.log(f"studs seen: {grid.studs}, {np.round((grid.at(*near) - aim) * 1000, 1)} mm from where the plate was; their height is known")
            return
        p.gripper.move(0, speed=100)
        for again in (False, True):
            grid = self.studs_from_somewhere(aim, near, turn, dist)
            p.log(f"studs seen: {grid.studs}, {np.round((grid.at(*near) - aim) * 1000, 1)} mm from where the plate was")
            if again:
                break
            under = self.plate_z + layer * BRICK
            spot = BrickPose(grid.at(*touch), grid.yaw + across, 0.032, 0.016, None)
            T_high = self.ready([self.shifted(T, z=HOVER) for T in grasp_flange(p.cal, spot, p.flange(), under)], "Over the studs")
            top, _ = self.feel(T_high, under)
            if abs(top - under) >= 0.0005:                # everything hangs on this one touch. Stopping late (a busy laptop) only ever reads too low
                more, _ = self.feel(self.shifted(p.flange(), z=0.004), top)          # (0.8 mm in a rehearsal, 2026-12-29: no brick passed after that)
                p.log(f"  felt {(top - under) * 1000:+.1f} mm from where it was expected; touched again: {(more - under) * 1000:+.1f}")
                top = max(top, more)
            self.go(T_high, CARRY)
            p.log(f"stud tops felt at {top * 1000:.1f} mm (expected {under * 1000:.1f})")
            self.plate_z = top - layer * BRICK
            if abs(top - under) < 0.0005:                 # else the look assumed the wrong height: once more
                break
        self.grid = grid

    def studs_from_somewhere(self, aim, near, turn: float, dist: float) -> Grid:
        """The stud grid, seen as planned, or if the arm can't get there or the picture is no good, from another side."""
        ways = [(turn, dist)] + [(t, d) for d in LOOKS for t in TURNS if (t, d) != (turn, dist)]
        why, tried = None, 0
        for t, d in ways:
            if tried == 4:
                break
            if (t, d) != (turn, dist) and self.p.ws is not None and not self.reachable(self.views(aim, self.plate.yaw, t, d)):
                continue
            try:
                self.look(aim, self.plate.yaw, t, d, "Look at the studs")
                tried += 1
                return self.see_studs(near)
            except (LimitError, VisionError) as e:
                why = e
                self.p.log(f"  {e}; looking at the studs from another side")
        raise why

    def look_round(self, first: Brick, roughs: list[np.ndarray], spare: list[np.ndarray] = ()) -> list[Loose]:
        """The one look at the start: the plate, then every loose brick, all with the camera turned the same way.
        What turns out not to be a brick is replaced by a spare, if one is."""
        near = first.middle
        self.turn, dist, same = self.one_view(first, roughs)
        # between two studs across the brick, never in the gap between four: the fingertips can't drop in there
        self.survey(near, self.turn, dist, first.touch(self.built), first.layer, first.turn)
        return self.look_all(roughs, spare, dist if same else None)

    def look_all(self, roughs: list[np.ndarray], spare: list[np.ndarray], dist: float | None) -> list[Loose]:
        """Every loose brick close up, as many as possible in each picture. One that is no good is replaced by a spare, of the same colour if
        there is one. as_needed: it stops once the first one is seen; those no picture showed yet come back as UNSEEN."""
        self.p.gripper.begin(1000)
        out, spare = {}, list(spare)
        for i, rough in enumerate(roughs):
            if i in out:
                continue
            if self.as_needed and out:
                break
            colour, d = self.colour_at(rough), dist
            while True:
                left = {k: r for k, r in enumerate(roughs) if k > i and k not in out}
                try:
                    self.looked = None
                    out[i] = self.look_at(rough, d, list(left.values()))
                    out.update(self.others_seen(left))
                    break
                except (VisionError, LimitError, BuildError) as e:
                    self.p.log(f"  not a brick the arm can use, at {np.round(rough * 1000)} mm: {e}")
                    out.update(self.others_seen(left))
                if not spare:
                    raise BuildError(f"only {len(out)} of {len(roughs)} loose bricks found close up")
                k = next((i for i, s in enumerate(spare) if self.colour_at(s) == colour), 0)
                rough, d = spare.pop(k), None
        unseen = lambda s: Loose(np.asarray(s.xy, float), s.yaw, UNSEEN, s.colour, s.studs)
        return [out[i] if i in out else unseen(self.spot(r)._replace(xy=r)) for i, r in enumerate(roughs)]

    def one_view(self, first: Brick, roughs: list[np.ndarray]) -> tuple[float, float, bool]:
        """(camera turn, distance, True) that works over the plate and every loose brick; False if it takes several."""
        aim = self.plate.at(*first.middle)
        try:
            return *self.choose_view(*roughs, aim), True
        except LimitError:
            for rough in roughs:
                self.sight(rough)                         # raises if one can't be seen at all
            return *self.choose_view(aim), False

    def look_at(self, rough, dist: float | None = None, others: list[np.ndarray] = (), most: int = 5) -> Loose:
        if dist is None:
            _, self.turn, dist = self.sight(rough)
        why = None
        for spot, turn, d in islice(self.easy_first(self.most_at_once(self.ways_to_look(rough, dist), others)), most):
            try:
                self.look(spot, self.plate.yaw, turn, d, "Look at a loose brick")
                loose = self.see_brick(rough)
                break
            except (VisionError, LimitError) as e:
                why = e                                   # a lamp can also hide its colour altogether
                self.p.log(f"  {e}; looking again from the side")
        else:
            raise why
        if np.linalg.norm(loose.center - rough) > 0.025:
            raise BuildError("the loose brick isn't where it was seen from above")
        return loose

    def off_centre(self, spot, turn: float) -> list[np.ndarray]:
        """Where to point the camera so that `spot` is off to one side of the picture, or to the other."""
        a = self.plate.yaw + math.radians(turn) + math.pi / 2                                    # the picture's long side
        return [np.asarray(spot, float) + shift * np.array([math.cos(a), math.sin(a)]) for shift in ASIDE]

    def easy_first(self, ways):
        """The ways to look that the arm can go to straight from here, then the others: those can take 10 s of planning each."""
        if self.p.ws is None:
            yield from ways
            return
        from .autocal import inverse_kinematics
        now, later = self.p.arm.joints(), []
        for spot, turn, d in ways:
            to = (inverse_kinematics(T, self.p.ws.start) for T in self.views(spot, self.plate.yaw, turn, d))
            if any(q is not None and self.p.ws.problem(now, q) is None for q in to):
                yield spot, turn, d
                now = self.p.arm.joints()
            else:
                later.append((spot, turn, d))
        yield from later

    def sight(self, rough) -> tuple[np.ndarray, float, float]:
        """The first way there is to look at a brick there."""
        for way in self.ways_to_look(rough, LOOKS[0]):
            return way
        raise LimitError("no camera angle works there")

    def ways_to_look(self, rough, dist: float):
        """From beside it, with the camera turned as for the studs if that can be, then turned otherwise; from right above last.
        Only what the arm can do."""
        if self.p.ws is None:
            for spot in (*self.off_centre(rough, self.turn), rough):
                yield spot, self.turn, dist
            return
        ways = [(t, d) for d in sorted(LOOKS, key=lambda d: d != dist) for t in sorted(TURNS, key=lambda t: t != self.turn)]
        for straight in (False, True):
            for turn, d in ways:
                for spot in ([rough] if straight else self.off_centre(rough, turn)):
                    if self.reachable(self.views(spot, self.plate.yaw, turn, d)):
                        yield spot, turn, d

    def aim(self, brick: Brick, T_grip: np.ndarray, got: BrickPose, turn: float, under: float = 0.0) -> np.ndarray:
        """The flange pose that sets the brick gripped at `got` on the stud tops: the same hand-to-brick relation at the
        target as at the grip, so what the camera gets wrong cancels out, and what earlier bricks taught."""
        T = self.carry(T_grip, got, (self.grid or self.plate).at(*brick.middle), turn, self.plate_z + brick.layer * BRICK - under)
        R = self.p.cal.T_base_table[:3, :3].T @ T[:3, :3]
        return self.shifted(T, *(R @ np.r_[self.learned, 0.0])[:2])

    def grip(self, brick: Brick, loose: Loose, under: float = 0.0, level: int | None = None) -> np.ndarray | None:
        """Get that loose brick, lying at height `under`. The flange pose for putting it down, or None, back above it, if it isn't there."""
        p = self.p
        plans = self.plans(brick, loose.center, loose.yaw, loose.studs, under, level)
        if not plans:
            raise BuildError("there is no way to take that brick and set it down; nothing was touched")
        if not under:
            fine = [x for x in plans if self.allowed(x.grip)]
            if not fine and self.mends and any(fits(brick, s) and np.linalg.norm(s.xy - loose.center) > 0.012 for s in self.spares):
                self.refused.append(np.asarray(loose.center, float))
                raise LimitError("the controller won't let the hand down to that one, and there is a spare")
            plans = fine or plans                         # without a spare it is worth a try: over it the answer may be another
        ways: list[Plan] = []                             # per way of gripping it, the best way of setting it down
        for x in plans:
            if all(x.grip is not w.grip for w in ways):
                ways.append(x)
        above = [self.shifted(w.grip, z=HOVER) for w in ways]
        T_hover = p.joint_move(above, "Over the brick")
        way = ways[next(i for i, T in enumerate(above) if T is T_hover)]
        T_grip, T_place, self.beside = way.grip, way.place, np.array(way.beside)
        p.gripper.open(speed=100)
        self.go(self.shifted(T_grip, z=0.014), CARRY)     # fingertips still 6 mm above the brick's studs
        try:
            self.go(T_grip, SLOW, guarded=True)
        except LimitError:
            self.refused.append(np.asarray(loose.center, float))
            raise
        except PickError as e:                            # a finger came down on it
            p.log(f"  {e}")
            self.go(T_hover, CARRY)
            return None
        self.note("held", T_place)                        # before the jaws close: from here on it may be in the hand
        s = p.gripper.grasp(force=GRIP_FORCE, speed=100)
        if not self.has_brick(s):
            wide = s.position / 1000 * 0.026
            p.log(f"  it lies on its side: {wide * 1000:.0f} mm between the fingers, not 16" if s.holding and abs(wide - ON_ITS_SIDE) < 0.0015
                  else f"  nothing in the jaws ({s})")
            p.gripper.open(speed=100)
            self.go(T_hover, SLOW)
            return None
        if under:
            self.lift_off(T_grip, T_hover)
        self.up_with_it(brick, T_hover)
        if not self.has_brick(p.gripper.state()):
            if not self.mends:
                raise BuildError("lost the brick while lifting")
            p.log("  lost the brick while lifting")
            p.gripper.open(speed=100)
            return None
        p._holding(0.0)
        self.seen = [s for s in self.seen if np.linalg.norm(s.xy - loose.center) > 0.012]
        return T_place

    def up_with_it(self, brick: Brick, T_hover: np.ndarray) -> None:
        """Up with a brick just gripped. If the other arm is in the way it is waited for, brick in hand: whoever takes that for a brick that
        couldn't be had opens the hand to fetch another one, and drops it (rehearsal, 2026-12-30)."""
        for k in range(LIFTS):
            try:
                return self.go(T_hover, CARRY)
            except LimitError as e:
                if getattr(e, "yields", False) or not self.mends or not self.has_brick(self.p.gripper.state()):
                    raise
                why = str(e)
                if not k:
                    self.p.log(f"  has the brick, but can't go up with it yet: {why}")
                self.p.sleep(1.0)
        raise Stuck(f"couldn't go up with the brick it had just gripped: {why}. {self.p.arm.name} still holds it")

    def lift_off(self, T_grip: np.ndarray, T_hover: np.ndarray) -> None:
        """Up with a brick that lies on others, feeling how hard it holds on. If it is really on, it is let go again: Firm."""
        from .geometry import to_pose
        arm, zero, last = self.p.arm, self.rest(), []
        arm.move_linear(to_pose(self.shifted(T_grip, z=0.012) @ self.p.T_ft), 0.010, wait=False)
        try:
            while arm.poll():
                last = (last + [(self._force() - zero)[2]])[-3:]
                if len(last) == 3 and np.median(last) < -PULL:
                    arm.stop()
                    break
                self.p.sleep(0.002)
            else:
                return
        except BaseException:
            arm.stop()
            raise
        self.go(T_grip, SLOW)                             # nothing has come off yet: back to where it was
        self.p.gripper.open(speed=30)
        self.go(self.shifted(T_grip, z=0.020), SLOW)
        self.go(T_hover, CARRY)
        raise Firm(f"it holds on with more than {PULL:.0f} N, so it is on its studs")

    def place(self, brick: Brick, loose: Loose) -> Placed:
        """Take that loose brick, seen earlier, and press it on where the design says."""
        self.laps = {}
        self.lap(None)
        self.p.gripper.begin(1000)
        self.source, self._pressed = loose, False
        T_place = self.fetch(brick, loose)
        self.lap("fetch")
        return self.put(brick, T_place)

    def fetch(self, brick: Brick, loose: Loose) -> np.ndarray:
        """That loose brick, or if it can't be had, a spare. The flange pose for putting it down."""
        why, T_place = "nothing in the jaws, twice; opened and backed off", None
        try:
            T_place = self.grip(brick, loose)
            if T_place is None:
                self.p.log("the brick isn't where it was; looking at it again")
                T_place = self.grip(brick, self.look_at(loose.center, most=2))
        except (VisionError, LimitError, PickError) as e:
            if not self.mends:
                raise
            why = str(e)
        if T_place is None and not self.mends:
            raise BuildError(why)
        if T_place is None:
            self.count(brick, why)
            self.seen = [s for s in self.seen if np.linalg.norm(s.xy - loose.center) > 0.012]
            try:
                return self.lost(brick, over_plate=False)
            except GaveUp:
                raise
            except (VisionError, LimitError, PickError) as e:
                self.give_up(brick, f"{why}; {e}")
        return T_place

    def put(self, brick: Brick, T_place: np.ndarray) -> Placed:
        """The brick is in the hand; T_place is the flange pose that would set it on the stud tops."""
        return self.finish(brick, lambda: self._put(brick, T_place))

    def _put(self, brick: Brick, T_place: np.ndarray) -> Placed:
        p, top = self.p, self.plate_z + brick.layer * BRICK
        self.known.pop(place_of(brick), None)             # from here on it may be there again
        self.away, self.gap = self.away_from(brick), 0.0
        R = p.cal.T_base_table[:3, :3].T @ T_place[:3, :3]
        self.T_held = T_place
        self.note("held", T_place)
        near, owed, self.owed = self.near, self.owed, np.zeros(2)
        try:
            if not near:
                self.ready([self.shifted(T_place, z=HOVER)], "Over the target with the brick")
            self.lap("carry")
            if self.mends and not self.has_brick(p.gripper.state()):
                self.known[place_of(brick)] = "empty"     # it never got there: nothing to look or feel for
                raise Astray("the brick fell out of the fingers on the way")
            seconds = 0.0
            for again in (True, False):
                found, s, zero = self.search(T_place, top + TIP_CLEARANCE)
                seconds += s
                z, _ = self.push(0.003, SEAT_PUSH, zero)
                deep = top + TIP_CLEARANCE - z            # 0: lying on top of the studs; STUD: all the way on
                if deep >= IN:
                    break
                if not again and deep >= HALF_IN and brick not in self.half:
                    self.half.append(brick)               # once: if the press doesn't do it, it is put right as ever
                    p.log(f"  still only {deep * 1000:.1f} mm onto the studs: pressing it once")
                    break
                if not again:                             # let go now, and the press would shove it aside (2026-12-23)
                    raise InHand(f"the brick is only {deep * 1000:.1f} mm onto the studs")
                p.log(f"  only {deep * 1000:.1f} mm onto the studs; looking for them again")
                self.go(self.shifted(p.flange(), z=0.004), SLOW)
            if not self.has_brick(p.gripper.state()):     # then it was the empty hand that went down so far
                raise Astray("the brick slipped out of the fingers")
        except GaveUp:
            raise
        except (InHand, Astray) as e:
            self.near, self.reach = False, REACH
            self.rise()
            if isinstance(e, InHand) and self.has_brick(p.gripper.state()):
                raise InHand(f"{e}. {p.arm.name} still holds the brick, clear of the plate") from None
            if self.mends:
                self.note("astray", T_place)
            p._holding(None)
            raise Astray(str(e)) from None
        except (PickError, LimitError) as e:              # bumped into something, pushed too hard, couldn't feel properly
            self.near, self.reach = False, REACH
            self.rise()
            if not self.mends:
                raise BuildError(f"{e}. {p.arm.name} still holds the brick, clear of the plate") from None
            if self.has_brick(p.gripper.state()):
                raise InHand(f"{e}. {p.arm.name} still holds the brick, clear of the plate") from None
            self.note("astray", T_place)
            p._holding(None)
            raise Astray(str(e)) from None
        except ArmError as e:
            self.rise()
            raise BuildError(f"{e}. {p.arm.name} still holds the brick, clear of the plate") from None
        p.log(f"{deep * 1000:.1f} mm onto the studs after sliding {seconds:.1f} s, {np.round(found * 1000, 1)} mm from the aim")
        self.lap("fit")
        self.near, self.reach = False, REACH
        T_on, before = self.shifted(T_place, *(found - self.beside)), self.learned                # where to press: over its middle
        self.note("let go", T_on)                         # first: if the gripper's answer gets lost, the brick is on all the same
        p.gripper.open(speed=40, passed=LET_GO)           # not faster: a brick that sticks to one finger is flicked off
        p._holding(None)
        offset = owed + (R.T @ np.r_[found, 0.0])[:2]
        self.learned = self.learned + offset
        self.let_go = brick, self.shifted(T_place, *found), offset
        self.go(self.shifted(p.flange(), z=0.014), CARRY)
        try:
            return self._press(brick, T_on, found, seconds)
        except BuildError:
            self.learned = before                         # that wasn't where the studs are
            raise

    def _press(self, brick: Brick, T_on: np.ndarray, found=np.zeros(2), seconds: float = 0.0, ends: bool = False) -> Placed:
        """It is on its studs, only not all the way."""
        try:
            error, tilt = self.press_top(brick, T_on, self.plate_z + brick.layer * BRICK, ends)
            if self.mends and not self.proven(brick, error, found, ends):      # nothing goes on it or beside it before that
                self.check(brick)
        except BuildError as e:
            self.gone = brick if "there is no brick where" in str(e) else None
            if self.mends:                                # never press there again without looking
                self.note("astray", T_on)
                if not isinstance(e, (InHand, Astray, GaveUp)):
                    raise Astray(str(e)) from None
            raise
        return self._on(brick, Placed(error, tilt, found, seconds))

    def _on(self, brick: Brick, r: Placed) -> Placed:
        self.note(None, None)
        self.lap("press")
        self.built.append(brick)
        self.level(r.height_error)
        return r

    def level(self, error: float) -> None:
        """The plate's height was felt once, with one touch. Felt too low, every brick seems too high, until one good brick doesn't pass
        and is pressed and pulled for nothing (rehearsal, 2026-12-28). Three in a row that are on and all as much too high tell
        that it is the reference. Only upwards, and once: bricks that sit low pass anyway."""
        self.errors = [*self.errors, error][-3:]
        up = float(np.median(self.errors))
        if len(self.errors) == 3 and not self.levelled and up > LEVEL / 2 and max(self.errors) - min(self.errors) < 0.0002:
            self.levelled = True
            self.plate_z += up
            self.p.log(f"  the last three bricks all read {up * 1000:.1f} mm high: so the plate is that much higher than it was felt")

    # when it goes wrong

    def finish(self, brick: Brick, step: Callable[[], Placed]) -> Placed:
        """Do this step; as long as the brick isn't on and the arm can do something about it, do that. Never more than `mends`
        times for one brick."""
        while True:
            try:
                return step()
            except (InHand, Astray) as e:
                if not self.mends:
                    raise
                why = e
            self.count(brick, str(why))
            if isinstance(why, InHand) and "weren't found" in str(why):
                forgot, self.learned = self.learned, np.zeros(2)     # what straight bricks taught points the wrong way for a turned one: it may be that
                if (again := self.reaim(brick, forgot)) is not None:
                    step = again
                    continue
            try:
                step = self.afresh(brick) if isinstance(why, InHand) else self.take_up(brick, why.high)
            except (InHand, Astray) as e:
                step = lambda e=e: (_ for _ in ()).throw(e)
            except GaveUp:
                raise
            except (VisionError, LimitError, PickError) as e:       # that way didn't work: once more, from how things are now
                self.p.log(f"  {e}")
                self.rise()
                again = (InHand if self.has_brick(self.p.gripper.state()) else Astray)(f"{str(why).split('; then: ')[0]}; then: {e}")
                step = lambda e=again: (_ for _ in ()).throw(e)

    def reaim(self, brick: Brick, forgot: np.ndarray) -> Callable[[], Placed] | None:
        """The studs weren't found, but the brick is still in the hand over them: a short second search from where the camera alone puts
        them, once, before it goes all the way back to the table (35 to 70 s each time for 3, 10 and 21, 2026-12-28)."""
        if self.T_held is None or brick in self.reaimed or np.linalg.norm(forgot) < STALE_AIM:
            return None
        self.reaimed.add(brick)
        R = self.p.cal.T_base_table[:3, :3].T @ self.T_held[:3, :3]
        T = self.shifted(self.T_held, *-(R @ np.r_[forgot, 0.0])[:2])
        self.p.log(f"  searching once more, without the {np.linalg.norm(forgot) * 1000:.1f} mm learned from other bricks")

        def step():
            self.reach = 1.3 * NEARBY
            return self._put(brick, T)
        return step

    def reseat(self, brick: Brick) -> Callable[[], Placed] | None:
        """It was let go on its studs, and its ends were pressed, but it stands too high: take it where the hand left it and put it down
        again right there. No look, no trip: the hand knows better than the camera where it is. After a look and a grip by the camera's
        place the studs weren't found again for 3 and 10 (74 and 58 s, 2026-12-28). None: it isn't there; then look for it."""
        p, (whose, T, offset) = self.p, self.let_go or (None, None, None)
        if whose != brick or brick in self.reseated:
            return None
        self.reseated.add(brick)
        p.log("  taking it up where it was let go and putting it down again")
        tip = float((inverse(p.cal.T_base_table) @ T @ np.r_[p.cal.tip, 1])[2])
        T_hover, now = self.shifted(T, z=max(self.height() - tip, 0.020)), p.flange()
        if np.abs(now[:3, :3] - T[:3, :3]).max() < 0.05 and np.linalg.norm(now[:3, 3] - T_hover[:3, 3]) < 0.03:
            self.go(T_hover, CARRY)
        else:                                             # the hand is turned half round since, or somewhere else: that is no straight line
            T_hover = self.ready([self.shifted(T, z=HOVER)], "Over where it was let go")
        self.go(self.shifted(T, z=0.020), CARRY)
        try:
            self.go(T, SLOW, guarded=True)
        except PickError as e:                            # a finger came down on it: it isn't as it was
            p.log(f"  {e}")
            self.go(T_hover, CARRY)
            return None
        self.note("held", T)
        if not self.has_brick(p.gripper.grasp(force=GRIP_FORCE, speed=100)):
            p.gripper.open(speed=100)
            self.go(T_hover, CARRY)
            self.note("astray", T)
            return None
        try:
            self.lift_off(T, T_hover)
        except Firm as e:
            p.log(f"  {e}: it stays; pressing it instead")
            return self.press_ends(brick)
        if not self.has_brick(p.gripper.state()):
            self.rise()
            p.gripper.open(speed=100)
            self.note("astray", T)
            return None
        p._holding(0.0)

        def step():
            self.near, self.owed, self.reach = True, offset, NEARBY
            return self._put(brick, T)
        return step

    def press_ends(self, brick: Brick) -> Callable[[], Placed]:
        """Over its place with closed fingers, to press both ends of it."""
        T_on = self.over(brick, self.plate_z + brick.layer * BRICK + TIP_CLEARANCE)[0]
        self.p.gripper.move(0, speed=100)
        self.ready([self.shifted(T_on, z=HOVER)], "Over the brick to press")
        return lambda: self._press(brick, T_on, ends=True)

    def count(self, brick: Brick, why: str) -> None:
        n = self.tries[brick] = self.tries.get(brick, 0) + 1
        if n > self.mends:
            self.give_up(brick, f"{why}. That was try {n}")
        self.p.log(f"  {why}. Putting it right ({n} of at most {self.mends})")

    def give_up(self, brick: Brick, why: str) -> None:
        self.rise()
        raise GaveUp(why)

    def claim(self, brick: Brick, at=None) -> None:
        """Before leaving the plan: with two arms, the other one has to be out of the way. at: only to fetch the loose brick there."""

    def off(self, brick: Brick, at: Loose, near: float = OTHER_STUD, straight: float = OTHER_WAY) -> str | None:
        """How it lies wrong; None if it doesn't."""
        d = at.center - self.grid.at(*brick.middle)
        m = math.pi / 2 if brick.size[0] == brick.size[1] else math.pi
        turn = (at.yaw - self.grid.yaw - brick.turn + m / 2) % m - m / 2
        if np.linalg.norm(d) <= near and abs(turn) <= straight:
            return None
        along = self.grid.yaw + brick.turn
        way = np.array([[math.cos(along), math.sin(along)], [-math.sin(along), math.cos(along)]]) @ d * 1000
        return (f"it is {np.linalg.norm(d) * 1000:.0f} mm beside its place and {abs(math.degrees(turn)):.0f} deg askew "
                f"({way[0]:+.1f} along it, {way[1]:+.1f} across)")

    def between_studs(self, brick: Brick, at: Loose) -> bool:
        """No brick can be pressed on there: that is never a whole number of studs from its place. Brick 13 of the house was right and was
        taken off again and again because the camera said 10.0 mm along and 1.5 across (2026-12-28)."""
        a = self.grid.yaw + brick.turn
        d = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) @ (at.center - self.grid.at(*brick.middle))
        return bool(np.linalg.norm(d - PITCH * np.round(d / PITCH)) > 0.0018)

    def look_on(self, brick: Brick, views: int = 4, at=None, top: float | None = None) -> Loose:
        """Where that brick of the design really is. Looks from as high over the tallest brick as otherwise over the table.
        at, top: look there on the plate instead of at its place, and it lies at that height."""
        want = (self.grid or self.plate).at(*brick.middle) if at is None else at
        top, why = self.plate_z + brick.layer * BRICK if top is None else top, None
        lift = self.plate_z + BRICK * (1 + max([brick.layer, *(o.layer for o in self.built)]))
        turns = sorted(TURNS, key=lambda t: t != self.turn)
        ways = ([self.shifted(T, z=lift) for T in self.views(spot, self.plate.yaw, t, d)] for straight in (False, True)
                for d in LOOKS for t in turns for spot in ([want] if straight else self.off_centre(want, t)))
        looked = 0
        for options in (w for w in ways if self.p.ws is None or self.reachable(w)):
            if looked == views:
                break
            try:
                self.p.joint_move(options, "Look at the brick on the plate")
            except LimitError as e:                       # that says nothing about the brick
                why = why or e
                continue
            looked += 1
            try:
                at = self.see_on(brick, want, top)
            except VisionError as e:
                why = e if why is None or isinstance(why, (Missing, LimitError)) else why
                self.p.log(f"  {e}" + ("; looking again from the side" if looked < views else ""))
                continue
            if any(np.linalg.norm(o.xy - at.center) < 0.010 for o in self.standing(brick)) or self.is_built(brick, at):
                # then this one isn't there: find_on feels whether that is so
                why = Missing("only bricks that are already on are to be seen there") if why is None or isinstance(why, LimitError) else why
                continue
            return at
        raise why or LimitError("no camera angle works there")

    def can_lie_there(self, brick: Brick, at: Loose) -> bool:
        """Is there a brick below its middle to hold it up at its height? Else it is lower down than it was looked for (brick 20 of the
        house lay on the plate beside the wall, and the jaws closed three times in the air above it, 2026-12-25)."""
        if not brick.layer:
            return True
        g = self.grid or self.plate
        c, s = math.cos(g.yaw), math.sin(g.yaw)
        d = at.center - g.origin
        col, row = (c * d[0] + s * d[1]) / PITCH, (-s * d[0] + c * d[1]) / PITCH
        return any(o.layer == brick.layer - 1 and o.col - 1.0 <= col <= o.col + o.cols and o.row - 1.0 <= row <= o.row + o.rows for o in self.built)

    def is_built(self, brick: Brick, at: Loose) -> bool:
        """Is that one of the bricks below or beside its place, seen from above, rather than the one looked for? They are lower, so
        they seem up to a few mm off their places."""
        g = self.grid or self.plate
        if np.linalg.norm(at.center - g.at(*brick.middle)) < 0.012:
            return False
        return any(o.layer <= brick.layer and at.colour in (None, o.colour) and o.size == tuple(at.studs)
                   and np.linalg.norm(g.at(*o.middle) - at.center) < 0.010 for o in self.built if o != brick)

    def find_on(self, brick: Brick) -> Loose:
        """look_on, but Missing only if there is nothing to feel either: a lamp's reflection can hide a whole 2x2."""
        felt, self.gone = self.gone == brick, None
        try:
            return self.look_on(brick, 2 if felt else 4)
        except Missing as e:
            if felt:                                      # 40 N of closed fingertips went through where it should be: nothing is there
                raise
            high = self.touch(brick)                      # raises Missing if nothing is there
            if high is None:                              # beside a taller one: if it is there after all, the next one bumps into it and backs off
                raise
            raise VisionError(f"{e} to be seen, but " + ("nobody can feel for it" if high is None else "something is there")) from None

    def proven(self, brick: Brick, error: float, found: np.ndarray, ends: bool) -> bool:
        """Is what was felt enough, and somebody else has an eye on it (build_two)? Else it is looked at now."""
        return False

    def check(self, brick: Brick) -> bool:
        """It went down all right; is it the right one, on the right studs? What the camera can't tell is left as it is. True: seen there."""
        try:
            at = self.look_on(brick, 1)
        except (VisionError, LimitError) as e:            # Missing too: it was just felt there
            self.p.log(f"  the camera can't tell whether it is right ({e}); its height was")
            return False
        if (wrong := self.off(brick, at)) and self.sure:
            if self.between_studs(brick, at):
                self.p.log(f"  the camera says {wrong}; but it is all the way down, and there are no studs there: the camera is wrong, it stays")
                return False
            raise Astray(wrong)
        if odd := self.other_colour(brick, at):           # its colour was seen before it was gripped; here a lamp may be on it
            self.p.log(f"  on the plate {odd} by the camera; it was the right colour on the table, so it stays")
        elif self.sure and not wrong:
            self.proved.add(brick)
        return not wrong

    @staticmethod
    def other_colour(brick: Brick, at: Loose) -> str | None:
        return f"it is {at.colour}, not {brick.colour}" if brick.colour and at.colour and at.colour != brick.colour else None

    def over(self, brick: Brick, height: float) -> list[np.ndarray]:
        """Flange poses with the fingertips there over the middle of the brick's place."""
        b = BrickPose(self.grid.at(*brick.middle), self.grid.yaw + brick.turn, 0.032, 0.016, None)
        return grasp_flange(self.p.cal, b, self.p.flange(), height)

    def taller(self, brick: Brick) -> bool:
        """Does a higher brick stand within two studs of its place, where closed fingertips beside its middle would meet it?"""
        around = {(c, r) for c in range(brick.col - 2, brick.col + brick.cols + 2) for r in range(brick.row - 2, brick.row + brick.rows + 2)}
        return any(o.layer > brick.layer and o.studs() & around for o in self.built)

    def touch(self, brick: Brick) -> float | None:
        """How much too high its top is, felt lightly with closed fingertips. None: no room for them there."""
        want = self.plate_z + (brick.layer + 1) * BRICK
        if self.taller(brick):
            return None
        a = self.grid.yaw + brick.turn
        self.p.gripper.move(0, speed=100)
        T = self.ready([self.shifted(T, 0.004 * math.cos(a), 0.004 * math.sin(a), HOVER) for T in self.over(brick, want)], "Over the brick to feel")
        try:
            z, _ = self.feel(T, want, slow=0.030)         # another brick may lie on it
        except BuildError as e:
            if str(e).startswith("nothing there"):
                raise Missing(str(e)) from None
            raise
        except PickError:                                 # something came a lot sooner
            return 0.006
        finally:
            self.rise()
        return z - want

    def take_up(self, brick: Brick, high: float | None = None) -> Callable[[], Placed]:
        """It is on the plate somewhere, not as it should be. Looks first; returns what to do then."""
        p, top = self.p, self.plate_z + brick.layer * BRICK
        self.built = [o for o in self.built if o != brick]
        p.gripper.open(speed=100)
        p._holding(None)
        self.rise()

        def both_ends():
            self._pressed = True
            p.log(f"  it is in its place, {high * 1000:.1f} mm too high: pressing both ends")
            return self.press_ends(brick)
        partly = high is not None and -DEEP <= high <= CAUGHT and not self._pressed
        if high is not None and LEVEL < high <= CAUGHT and self._pressed and (again := self.reseat(brick)) is not None:
            return again
        try:
            if place_of(brick) in self.known:             # felt once is enough (2026-12-28: the same empty place was felt five times)
                raise Missing("its place is empty, as found before")
            at = self.find_on(brick)
            if not self.can_lie_there(brick, at):
                raise Missing(f"{self.off(brick, at)}, with nothing under it there: it fell off")
            if high is None and self.off(brick, at) and self.between_studs(brick, at):
                high = self.touch(brick)                  # raises Missing if nothing is at its place
                if high is not None and is_down(high):
                    p.log(f"  the camera says {self.off(brick, at)}, but it is felt in its place, all the way down: it is on")
                    return lambda: self._on(brick, Placed(high, 0.0, np.zeros(2), 0.0))
            other = self.other_colour(brick, at)
            if self.off(brick, at, NEAR, STRAIGHT) is None:
                if high is None:
                    high = self.touch(brick)
                if high is not None and is_down(high) and not other:
                    p.log("  it is on after all")
                    return lambda: self._on(brick, Placed(high, 0.0, np.zeros(2), 0.0))
                if high is not None and -DEEP <= high <= CAUGHT and not other and not self._pressed:
                    return both_ends()
        except Missing as e:
            p.log(f"  {e}")
            self.known.setdefault(place_of(brick), "empty")
            self.keep()
            T = self.lost(brick)
            return lambda: self._put(brick, T)
        except VisionError:
            if not partly:
                raise
            return both_ends()                            # that far down, the studs have it: it can't be anywhere else
        why = other or self.off(brick, at, NEAR, STRAIGHT) or "it lies on top of the studs"
        p.log(f"  {why}: taking it off")
        if self.seen_on is not None:                      # to see afterwards whether the camera was right
            self._keep(*self.seen_on, at.center, brick.colour, f"on the plate: {why}")
        try:
            wrong = self.off(brick, at) if self.sure else None
            T = self.grip(brick, at, top)
        except Firm as e:
            if wrong or other:
                self.give_up(brick, f"{ASK}: {wrong or other}, and it holds on. Take it off by hand and lay it with the loose bricks of the same arm")
            p.log(f"  {e}: it stays; pressing it instead")
            return self.press_ends(brick)
        if T is None:
            self.note("astray", self.over(brick, top + TIP_CLEARANCE)[0])
            raise Astray("couldn't get hold of it")
        if high is not None and self.tries.get(brick, 0) > 2 and any(fits(brick, s) for s in self.spares):
            p.log("  put down three times and never all the way on: another one")
            self.T_held = T
            return self.afresh(brick)
        if other:
            self.T_held = T
            self.set_down(brick)
            T = self.fresh(brick)
        return lambda: self._put(brick, T)

    def lost(self, brick: Brick, over_plate: bool = True) -> np.ndarray:
        """It is neither in the hand nor where it should be. Finds it on the plate, or takes another; the flange pose for putting it
        down. The table is only searched, from above and with this arm at home, once there is no spare (45 to 52 s, 2026-12-28)."""
        self.rise()
        over_plate = over_plate and self.known.get(place_of(brick)) not in ("looked", "searched")
        spare = any(fits(brick, s) for s in self.spares)
        if over_plate or not spare:
            self.claim(brick)
        if over_plate and (at := self.fallen(brick)) is not None:
            self.p.log("  it lies on the plate")
            T = self.pick_up(brick, at)
            if T is not None:
                return T
            # One try, then another brick (the user's rule, 2026-12-28: it was tried three times, and then a person was asked).
            self.stray(brick, at)
        elif over_plate:
            self.known[place_of(brick)] = "looked"
        given_up_on = self.known.get(place_of(brick)) == "searched"
        if given_up_on and (any(fits(brick, s) for s in self.spares) or self.meant_for_later(brick)):
            self.p.log("  taking another one instead")
            return self.replacement(brick)
        if spare:
            self.unswept = over_plate and not given_up_on # not on the plate: on the table, or, felt for if the next one won't go on either, on the model
            try:
                return self.fresh(brick)
            except GaveUp:
                raise
            except BuildError as e:
                self.p.log(f"  {e}; looking for the lost one")
                self.claim(brick)
                self.rise()
        for s in self.hunt():
            self.seen = [*self.seen, s]                   # it lies there now: no finger may come down on it
            if not fits(brick, s) or any(np.linalg.norm(s.xy - x) < 0.012 for x in self.refused):
                continue
            try:
                at = self.look_at(s.xy)
                if not self.plans(brick, at.center, at.yaw, at.studs):
                    raise BuildError("out of reach")
                self.restock(at)
                self.source = at
                T = self.grip(brick, at)
            except (VisionError, LimitError, BuildError) as e:
                self.p.log(f"  a brick lies loose there, but: {e}")
                continue
            if T is not None:
                self.p.log("  found it on the table")
                return T
        self.p.log("  it isn't to be found")
        if over_plate and not given_up_on:
            self.sweep(brick)
        return self.replacement(brick)

    def pick_up(self, brick: Brick, at: Loose) -> np.ndarray | None:
        """The brick that fell on the plate. None if it can't be had: on its side, wedged, or out of reach."""
        try:
            return self.grip(brick, at, self.plate_z, 0)
        except (Firm, BuildError, LimitError, PickError) as e:
            if isinstance(e, GaveUp):
                raise
            self.p.log(f"  {e}")
            self.rise()
            if self.has_brick(self.p.gripper.state()):
                raise                                     # it has it after all: that is for finish
            return None

    def stray(self, brick: Brick, at: Loose) -> None:
        """Leave that one lying on the plate, and remember it. Asks for help if it is in the way of what still has to go on."""
        g = self.grid or self.plate
        c, s = math.cos(g.yaw), math.sin(g.yaw)
        self.strays.append((np.array([[c, s], [-s, c]]) @ (np.asarray(at.center, float) - g.origin) / PITCH).round(2).tolist())
        self.known[place_of(brick)] = "searched"
        self.note("astray", self.over(brick, self.plate_z + brick.layer * BRICK + TIP_CLEARANCE)[0])
        self.p.log("  can't pick that one up: it stays where it is")
        if any(o.layer * BRICK < 0.018 and np.linalg.norm(g.at(*o.middle) - at.center) < STRAY_CLEAR for o in self.to_come(brick)):
            self.give_up(brick, f"{ASK}: it fell on the plate, can't be picked up, and is in the way there. Take it off and lay it flat with the "
                                "loose bricks of the same arm")

    def to_come(self, brick: Brick) -> list[Brick]:
        """What still has to go on."""
        return [brick]

    def replacement(self, brick: Brick) -> np.ndarray:
        try:
            return self.fresh(brick)
        except GaveUp:
            raise
        except BuildError as e:
            for at in self.meant_for_later(brick)[::-1]:  # the last one first: until then a person may have laid another
                self.p.log("  no spare left: taking one that was meant for later")
                try:
                    at = self.look_at(at.center)
                    if self.plans(brick, at.center, at.yaw, at.studs):
                        self.restock(at)
                        self.source = at
                        if (T := self.grip(brick, at)) is not None:
                            return T
                except (VisionError, LimitError, BuildError) as why:
                    self.p.log(f"  that one is no use: {why}")
            self.give_up(brick, f"{ASK}: {e}" + (". Lay one flat with the loose bricks of the same arm" if "no spare" in str(e) else ""))

    def meant_for_later(self, brick: Brick) -> list[Loose]:
        """Loose bricks of the same kind that other bricks of the plan were to get."""
        return []

    def keep(self) -> None:
        """Writes the notes, where there are any."""

    def fallen(self, brick: Brick) -> Loose | None:
        """The brick, if it lies somewhere on the free part of the plate. From both sides of the model: it hides what is behind it."""
        g, m = self.grid or self.plate, (PLATE_STUDS - 1) / 2
        lift, pictures = self.plate_z + BRICK * max([1, *(o.layer + 1 for o in self.built)]), []
        self.p.gripper.begin(1000)
        found, share = [], 0.0
        for n, (col, row) in enumerate(((m, 2 * m - 4), (m, 4), (m, m), (4, 4), (2 * m - 4, 2 * m - 4), (4, 2 * m - 4), (2 * m - 4, 4))):
            if n > 1 and (found or share >= PLATE_SEEN):  # two are enough, unless the arm can't get far enough to one side
                break
            for d, t in ((d, t) for d in LOOKS[::-1] for t in TURNS):
                ways = [self.shifted(T, z=lift) for T in self.views(g.at(col, row), self.plate.yaw, t, d)]
                if self.p.ws is None or self.reachable(ways):
                    try:
                        self.p.joint_move(ways, "Look over the plate")
                    except LimitError:
                        continue
                    pictures.append(self._picture())
                    break
            if n and pictures:
                found, share = self.see_strays(brick, pictures)
                # One that couldn't be picked up before isn't what is looked for: with it counted, the looking ended before the plate was seen.
                found = [f for f in found if all(np.linalg.norm(f - g.at(*o)) >= 0.020 for o in self.strays)]
        for rough in found:
            try:
                return self.look_on(brick, at=rough, top=self.plate_z)      # raises if it can't be made out: then nothing goes on
            except Missing as e:                          # only a reflection
                self.p.log(f"  {e}")
        if share < PLATE_SEEN:
            raise VisionError(f"only {share:.0%} of the free plate can be seen, so it may lie behind the model")
        return None

    def hunt(self) -> list[Seen]:
        """Bricks on the table that weren't there before, seen from above."""
        return []

    def sweep(self, brick: Brick) -> None:
        """Feel that nothing lies on top of what is built."""
        self.unswept = False
        for o in self.built:
            if o == brick or any(x.layer == o.layer + 1 and x.studs() & o.studs() for x in self.built):
                continue
            try:
                high = self.touch(o)
            except Missing:
                raise BuildError(f"the {o.colour or ''} brick at {o.col}, {o.row} on layer {o.layer + 1} isn't there any more") from None
            if high is not None and not -DEEP <= high <= 2 * LEVEL:
                raise BuildError(f"something lies on the {o.colour or ''} brick at {o.col}, {o.row} on layer {o.layer + 1}, or it came loose")

    def set_down(self, brick: Brick) -> Loose:
        """The held brick back on the table, where it came from, or if that isn't free any more, at a free place near there."""
        first, g, why = self.source, self.grid, "no free place on the table is known for it"
        if first is None:
            raise BuildError(why)
        held = BrickPose(g.at(*brick.middle), g.yaw + brick.turn, 0.032, 0.016, None)
        near = [np.zeros(2)] + [r * np.array([math.cos(a), math.sin(a)]) for r in (0.05, 0.08, 0.11) for a in np.arange(0, 2 * math.pi, math.pi / 4)]
        for step in near:
            spot = replace(first, center=np.asarray(first.center, float) + step)
            if not self.grip_yaws(spot.center, spot.yaw, brick.size, self.seen) or any(np.linalg.norm(o.xy - spot.center) < 0.03 for o in self.seen):
                why = "no place on the table near where it came from is free"
                continue
            if step.any() and (np.linalg.norm(spot.center - g.at(15.5, 15.5)) < PLATE_STUDS / 2 * PITCH * 1.45 + 0.03 or not self.p.on_table(spot.center)):
                continue                                  # on the plate, or off the table
            ways = [self.carry(self.T_held, held, spot.center, spot.yaw - held.yaw + half, 0.001 - self.plate_z - brick.layer * BRICK) for half in (0.0, math.pi)]
            ways = [T for T in ways if self.p.ws is None or self.hover(T) is not None]
            if ways:
                break
            why = "the arm can't put it back on the table from this grip"
        else:
            raise BuildError(why)
        self.restock(replace(spot, studs=brick.size))     # first: if this is cut short, that is where to look
        above = [self.shifted(T, z=HOVER) for T in ways]
        used = self.p.joint_move(above, "Back to the table with the brick")
        T = ways[next(i for i, x in enumerate(above) if x is used)]
        self.go(self.shifted(T, z=0.020), CARRY)
        self.land(T)
        self.p.gripper.open(speed=30)                     # gently: it must not be flicked over
        self.p._holding(None)
        self.go(self.shifted(self.p.flange(), z=0.020), SLOW)
        self.go(used, CARRY)
        self.seen = [*self.seen, Seen(spot.center, spot.colour, spot.yaw, brick.size)]
        return spot

    def land(self, T: np.ndarray) -> None:
        """Down with the held brick until it is felt to stand on the table; T is where that should be. Let go any higher it tips
        over onto its side (brick 16 of the house, 2026-12-25): how high it sits in the fingers isn't known exactly."""
        self.go(self.shifted(T, z=0.008), SLOW, guarded=True)
        _, f = self.push(0.008 + 0.014, TOUCH, self.rest())
        if f < TOUCH:
            self.rise()
            raise BuildError("the table wasn't felt under the brick" if self.has_brick(self.p.gripper.state()) else "the brick fell out of the fingers")

    def afresh(self, brick: Brick) -> Callable[[], Placed]:
        """It is in the hand and won't go on. Another one, the same only if there is no spare: of six that were gripped anew three
        still didn't find their studs (to 2026-12-28), and a search that finds nothing takes most of a minute."""
        spot, T = self.set_down(brick), None
        if self.unswept:
            self.sweep(brick)
        if any(fits(brick, s) for s in self.spares):
            try:
                T = self.fresh(brick)
                self.spares = [*self.spares, Seen(np.asarray(spot.center, float), brick.colour or spot.colour, spot.yaw, brick.size)]
            except GaveUp:
                raise
            except BuildError as e:
                self.p.log(f"  {e}; the same one once more")
        if T is None:
            try:
                at = self.look_at(spot.center)
                self.restock(at)
                T = self.grip(brick, at)
            except (VisionError, LimitError, PickError) as e:         # it tipped over, or was dragged along: it is on the table, not on the model
                if isinstance(e, GaveUp):
                    raise
                self.p.log(f"  {e}; it was just put down there")
        if T is None:
            T = self.lost(brick, over_plate=False)
        return lambda: self._put(brick, T)

    def fresh(self, brick: Brick) -> np.ndarray:
        """Another loose brick of the kind, in the hand. The flange pose for putting it down."""
        why = "there is no spare " + " ".join(filter(None, (brick.colour, "2x2" if brick.size == (2, 2) else "2x4"))) + " brick left"
        while (s := next((s for s in self.spares if fits(brick, s)), None)) is not None:
            s = next((x for x in self.spares if fits(brick, x) and any(self.allowed(p.grip) for p in self.plans(brick, x.xy, x.yaw, x.studs))), s)
            self.spares = [o for o in self.spares if o is not s]
            self.claim(brick, s.xy)
            try:
                at = self.look_at(s.xy, most=2 if any(fits(brick, o) for o in self.spares) else 5)
                if not self.plans(brick, at.center, at.yaw, at.studs):
                    if not brick.finger_turns(self.before(brick)):
                        why = "the fingers don't fit beside its place any more, so it has to be put on by hand"
                    continue
                self.restock(at)
                self.source = at
                T = self.grip(brick, at)
            except (VisionError, LimitError, BuildError) as e:
                self.p.log(f"  that spare is no use: {e}")
                continue
            if T is not None:
                return T
        raise BuildError(why)

    def go_on(self, brick: Brick, hand: tuple[str, np.ndarray], loose: Loose | None = None) -> Placed:
        """Finish a brick a stopped run left in the hand, or put down but not pressed yet. loose: where it was fetched."""
        state, T = hand
        self.laps = {}
        self.lap(None)
        self._pressed = False
        self.source = loose or self.source
        if state != "held":
            self.p.gripper.open(speed=100)
        self.rise()
        if state == "held":
            if self.has_brick(self.p.gripper.state()):
                self.p._holding(0.0)
                if loose is not None:                     # the notes still list it where it lay, but it is in the hand: that place is free
                    self.seen = [s for s in self.seen if np.linalg.norm(s.xy - loose.center) > 0.012]
                return self.put(brick, T)
            if loose is not None:                         # stopped just before the jaws had it
                return self.place(brick, loose)
            if not self.mends:
                raise BuildError("the brick isn't in the hand any more. Put it with the loose ones and start again with --look")
        if state == "let go":
            def step():
                self.p.gripper.move(0, speed=100)
                self.ready([self.shifted(T, z=HOVER)], "Over the brick to press")
                return self._press(brick, T)
            return self.finish(brick, step)
        return self.finish(brick, lambda: self._again(brick))

    def _again(self, brick: Brick) -> Placed:
        """On the plate, nobody knows how: look, and do what it takes."""
        try:
            step = self.take_up(brick)
        except (InHand, Astray, GaveUp):
            raise
        except (VisionError, LimitError, PickError) as e:
            self.give_up(brick, str(e))
        return step()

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
        away, gap, more = self.away, GAP if self.away.any() else 0.0, [0.0015, 0.0015] if self.away.any() else []
        for left in (2, 1, 0):
            try:
                while True:
                    T_down = self.shifted(T_place, *(away * gap))
                    try:
                        first, zero = self.feel(self.shifted(T_down, z=0.004 if left < 2 else 0.012 if self.near else HOVER), expect, slack=0.003, last=FEEL_FAST)
                        break
                    except PickError as e:                # an edge in the way: the arm is back above it
                        if isinstance(e, BuildError) or not str(e).startswith("touched something"):
                            raise
                        if not more:
                            raise InHand(str(e)) from None
                        gap += more.pop()
                        self.p.log(f"  {e}; coming down {gap * 1000:.1f} mm away from the brick beside it")
                self.gap = gap
                if first < expect - 0.0012:               # it went in at the first touch
                    base = inverse(self.p.cal.T_base_table)
                    found = (base @ self.p.flange())[:2, 3] - (base @ T_place)[:2, 3]
                    if found @ away <= gap / 2:
                        return found, 0.0, zero
                    # Still as far from the brick beside it as it came down: caught on a stud's edge, and no press gets it on from
                    # there (brick 22, twice, 2026-12-28). Just clear of the studs, over against that brick, and only then down.
                    self.p.log(f"  it went in {found @ away * 1000:.1f} mm away from the brick beside it: sliding it over first")
                    self.go(self.shifted(self.p.flange(), z=expect + CLEAR - self.height()), SLOW)
                    return *self._slide(T_place, expect, scoot=True), zero
                return *self._slide(T_place, first), zero
            except LinkDropped as e:
                if not left:
                    raise
                self.p.log(f"  {e}. Trying that part again")
                self.p.sleep(0.5)
                self.p.line(self.shifted(self.p.flange(), z=0.003), SLOW)

    def _slide(self, T_place: np.ndarray, first: float, scoot: bool = False) -> tuple[np.ndarray, float]:
        """scoot: it hangs just over the studs; first across to the brick beside it at that height, then down and search."""
        base = inverse(self.p.cal.T_base_table)
        offset, slid, held, last = np.zeros(3), 0.0, 0.0, []
        start = (base @ self.p.flange())[:2, 3]
        lands = scoot                                     # the height it was given is what it should be, not what was felt
        zero, over, wall = self.zero, -self.away, None    # over: towards the brick beside it; wall: how far that lets it go
        with self.nudging() as send:
            back, lowest, since = None, 0.0, 0.0          # back: how far along the spiral it still is from the middle, on the way back
            for n in range(int(90 / TICK)):
                last = (last + [self._force() - zero])[-3:]
                f = np.median(last, axis=0)
                if last[-1][2] > HARD_LIMIT or np.hypot(*f[:2]) > SIDE_LIMIT:
                    raise InHand(f"too much force while sliding ({last[-1][2]:.0f} N down, {np.hypot(*f[:2]):.0f} N sideways)")
                sideways = np.hypot(*f[:2])
                if scoot:
                    if sideways > KEYED:                  # it is against that brick
                        wall = slid - 0.0002
                    slid = min(slid + AGAIN * TICK, self.gap)
                    offset[:2] = over * (slid if wall is None else max(wall, 0.0))
                    send(offset)
                    if wall is not None or slid >= self.gap:
                        scoot, slid = False, self.gap
                    continue
                if lands and f[2] > 0.5 * SEARCH_PUSH:    # a stack can stand up to 1 mm lower than on paper: count from where it touches
                    lands = False
                    if abs(self.height() - first) < 0.001:
                        first = self.height()
                if n * TICK > 0.3 and sideways > KEYED and over.any() and first - self.height() < 0.0004 and -f[:2] @ over > 0.7 * sideways:
                    wall = (offset[:2] @ over) - 0.0002   # not the studs: it leans against the brick beside it
                elif n * TICK > 0.3 and sideways > KEYED:
                    offset[:2] = (base @ self.p.flange())[:2, 3] - start
                    calm = 0
                    for _ in range(int(0.8 / TICK)):      # the studs have it: give way to them
                        side = (self._force() - zero)[:2]
                        calm = calm + 1 if np.hypot(*side) < KEYED / 3 else 0
                        if calm >= 5:
                            break
                        offset[:2] += np.clip(GIVE * side, -0.003, 0.003) * TICK
                        send(offset)
                    break
                sunk = first - self.height()
                if sunk > SUNK + 0.001 * lands:           # nothing felt yet: only what is deeper than any low stack counts
                    break
                searching = n * TICK > 0.3                # before that, just push
                if n == int(0.3 / TICK) and sunk < 0.0004:
                    first -= max(sunk, 0.0)               # only squashed by the push, not dropping in
                    sunk = 0.0
                falling = sunk > 0.0002 or (searching and f[2] < 0.5 * SEARCH_PUSH)
                if falling and held < STUCK_IN:           # an opening: stay where it began, the arm trails a bit, for as long as it sinks
                    if held == 0.0:
                        offset[:2], lowest, since = (base @ self.p.flange())[:2, 3] - start, sunk, 0.0
                    since += TICK
                    if sunk > lowest + 0.00005 and since < 1.0:
                        lowest, held = sunk, 0.0
                    held += TICK
                elif searching:
                    if not falling:
                        held = 0.0
                    if back is None:
                        slid += SLIDE * TICK
                        at = np.zeros(2) if slid < self.gap else spiral(slid - self.gap)       # first over to where it should go
                        if at is None or np.hypot(*at) > self.reach:        # maybe it went by too fast to drop in
                            self.p.log(f"  not found within {self.reach * 1000:.1f} mm: back the same way, slower")
                            back = math.pi * self.reach ** 2 / RING
                    if back is not None:
                        back -= AGAIN * TICK
                        if back <= 0:
                            raise InHand(f"the studs weren't found within {self.reach * 1000:.1f} mm of the aim")
                        at = spiral(back)
                    at = at + over * min(slid, self.gap)
                    offset[:2] = at if wall is None else at - over * max(at @ over - wall, 0.0)
                rate = YIELD * (f[2] - SEARCH_PUSH)
                offset[2] += np.clip(-DROP if falling and f[2] < 0.5 * SEARCH_PUSH else rate, -DROP, 0.003) * TICK
                offset[2] = np.clip(offset[2], -STUD - 0.0015, 0.002)
                send(offset)
            else:
                raise InHand("the brick neither dropped in nor finished its search")
        if not self.has_brick(self.p.gripper.state()):
            raise Astray("the brick slipped out of the fingers while pressing")
        return (base @ self.p.flange())[:2, 3] - (base @ T_place)[:2, 3], n * TICK

    def away_from(self, brick: Brick) -> np.ndarray:
        """Unit vector, table frame, away from the brick that adjoins an end of this one's place; zeros for none, or one at both."""
        b, built = (brick.over(), [o.over() for o in self.built]) if brick.turn else (brick, self.built)
        there = [o for o in built if o.layer == b.layer and o.row < b.row + b.rows and b.row < o.row + o.rows]
        after, before = any(o.col == b.col + b.cols for o in there), any(o.col + o.cols == b.col for o in there)
        if after == before:
            return np.zeros(2)
        a = (self.grid or self.plate).yaw + (math.pi / 2 if brick.turn else 0.0)
        return (-1 if after else 1) * np.array([math.cos(a), math.sin(a)])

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

    def press_top(self, brick: Brick, T_at: np.ndarray, top: float, ends: bool = False) -> tuple[float, float]:
        """Closed fingertips on top, once in the middle. Only if that leaves it off its height: near the neighbour, if there is
        one, and in the middle again. T_at: the flange pose at which the brick was let go. (height error, change by pressing again)
        ends: press both ends of it in any case."""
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
            z, aside = [], np.array([-way[1], way[0]])
            # (along it, across it), always on two studs, never between four. A 2x2 has four ends, if nothing taller stands beside it.
            both = [(0.012, 0), (-0.012, 0)] if brick.size[0] > 2 else [(-0.004, 0)] + [(0, 0.004), (0, -0.004)] * (not self.taller(brick))
            both.append((0.004, 0))
            # Anything to put it right with: all its ends at once if the middle doesn't do it, and again as long as that brings something.
            # Middle, one end and middle left bricks 3, 8, 10, 16 and 26 at 1.4 to 1.6 mm, and each cost a repair (2026-12-28).
            first = [(0.004, 0), *both] if ends or self.mends else [(0.004, 0), *([(far, 0)] if side else []), (0.004, 0)]
            for d in (*first, *both):                     # the second lot only if it is needed, and only once
                if z:
                    self.go(self.shifted(p.flange(), z=0.003), SLOW)                         # clear of the studs before going sideways
                self.go(self.shifted(T_top, *(way * d[0] + aside * d[1]), z=0.003), CARRY if not z else SLOW)
                if not z:
                    p.gripper.move(0, speed=100)          # closed for certain before they touch anything
                z.append(self.press(want))
                if len(z) == 1 and not ends:
                    if is_down(z[0] - want) or self.mends and z[0] - want < -DEEP:
                        break
                    if self.mends:
                        # The studs have it, one end is still up: 16, 21, 27 and 29 of the house stopped 1.0 to 1.1 mm up. Both ends now, while
                        # the hand is here. Looking first cost a repair, and a camera that took it for 4 mm off had it pulled out again.
                        p.log(f"  still {(z[0] - want) * 1000:.1f} mm up: pressing both ends")
                        self._pressed = True
                        # Not where the hand let go of it, 1.6 mm and more off, but over its place by the studs seen: pressed there 21 and 8 went
                        # on at once, 8 after the same presses at the other spot had failed three times (13:35 and 15:22, 2026-12-28). Not proven
                        # that the spot did it: nobody saw what held them up.
                        off = self.grid.at(*brick.middle) - (inverse(p.cal.T_base_table) @ T_top @ np.r_[p.cal.tip, 1])[:2]
                        if np.linalg.norm(off) < OTHER_STUD:
                            T_top = self.shifted(T_top, *off)
                if len(z) == len(first) and (not self.mends or not LEVEL < z[-1] - want <= CAUGHT or z[0] - z[-1] < GAINING):
                    break
        finally:
            self.rise()
        error = z[-1] - want
        tilt = z[-1] - z[0]
        p.log(f"pressed {len(z)}x: top is {error * 1000:+.1f} mm from fully on")
        if not is_down(error):
            raise Astray(f"the brick isn't fully on: its top is {error * 1000:+.1f} mm off", error)
        return error, tilt

    def press(self, want: float) -> float:
        """One press down here. Returns the height at which the fingertips come off again: not squashed by the push."""
        from .geometry import to_pose
        arm, zero = self.p.arm, self.rest()
        end = want - 0.002
        z, f = self.push(self.height() - end, TOUCH, zero, FEEL_FAST)
        if f >= TOUCH:
            z, f = self.push(max(self.height() - end, 0.002), PRESS, zero, PRESS_SPEED)
        if f < TOUCH:
            raise Astray("there is no brick where it was put down")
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
    beside: tuple[float, float] = (0.0, 0.0)              # m, the hand over the target against the brick's middle there


def is_down(error: float) -> bool:
    """error: a pressed brick's top against where it should be, m."""
    return -DEEP <= error <= LEVEL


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
            order, against = sorted(range(len(loose)), key=lambda k: brick.colour is None and b.colour_at(loose[k]) in later), set()
            # First only those the controller lets the hand down to; one it is against, from where the arm is now, if nothing else is left.
            for k, strict in [(k, strict) for strict in (True, False) for k in order]:
                if k in out or not strict and k not in against or not fits(brick, b.spot(loose[k])):
                    continue
                try:
                    b.sight(loose[k])                     # raises if the wrist camera can't get a look at it
                except LimitError as e:
                    why = e
                    continue
                if not b.grip_yaws(loose[k]):
                    why = "another loose brick is too close beside it"
                    continue
                plans = b.plans(brick, loose[k])
                fine = [x for x in plans if b.allowed(x.grip) and b.allowed(x.place)] if strict else plans
                if len(fine) < len(plans):
                    against.add(k)
                good = next((x for x in fine if way(q, x.q_grip) and way(x.q_grip, x.q_place)), None)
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
