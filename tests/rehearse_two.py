"""The whole two-arm build on this computer: the real program, planner, guard and calibrations; only the controllers, grippers
and cameras are stand-ins. Measures the gap between the arms all the way through. Not a pytest file; no arm is contacted.

    python tests/rehearse_two.py [--fast 2] [--speed 0.8] [--error 0.4,-0.3] [--spots right:x,y;... in bench cm]
                                 [--trouble 4:aside,2:miss] [--breaks 30,60]

--trouble N:KIND[*TIMES],... makes brick N of the design go wrong that many times (x for always; left out: what USUAL says, else once).
The kinds, what each needs and how the build must end stand in EXPECT, NEEDS and ABOUT below.

    python tests/rehearse_two.py --list-kinds       prints them as JSON at once: [{"kind", "expect": "finishes"|"asks", "needs", "about"}]

The last line but one is RESULT, for people; the last one RESULT_JSON {...}, for programs.
"""
import argparse
import collections
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

# How a build with that trouble must end. finishes: every brick on, by itself; asks: PLEASE HELP, both arms home.
EXPECT = {
    "miss": "finishes", "slip": "finishes", "aside": "finishes", "high": "finishes", "rock": "finishes", "stiff": "finishes", "again": "finishes",
    "drop": "finishes", "none": "finishes", "fall": "finishes", "tumble": "finishes", "side": "finishes", "long": "finishes",
    "bump": "finishes", "hard": "finishes", "catch": "finishes", "colour": "asks", "misread": "finishes", "shift": "asks",
    "late": "finishes", "lost": "finishes", "borrow": "finishes", "nospare": "asks", "blocked": "finishes", "apart": "finishes",
    "light": "finishes", "break": "finishes", "cut": "finishes", "reach": "finishes",
    "standoff": "finishes",
}
# What brick N has to be like, or the trouble can't happen to it (then RESULT_JSON lists it under not_happened). Several: with commas.
#   neighbour  exactly one end of it adjoins a brick that is on      layer>=2  no brick of the two lowest layers comes after it
#   spare      a loose brick of its kind on its arm's side that no other brick is to get
#   later      its arm places another one of the same colour and size after it
#   turn       the brick just before it is the other arm's, and its own arm has placed one before that in the same run
#   other      the other arm still has a brick to place after it
#   top        nothing lies on it in the finished model              empty     the build starts from an empty plate (no --on)
#   coloured   the design says its colour
#   free       with the whole model standing the fingers still fit beside it (Brick.finger_turns of all others isn't empty), and no
#              taller brick stands within two studs, so that its top can be felt
NEEDS = {
    "none": "spare", "side": "layer>=2,spare", "long": "layer>=2,spare,other", "catch": "neighbour", "colour": "coloured,spare,top",
    "late": "top,free", "lost": "top,spare,free", "borrow": "later", "nospare": "later", "blocked": "turn", "light": "empty", "reach": "spare", "standoff": "turn",
}
ABOUT = {
    "miss": "it sits crooked in the jaws, so its studs are never found",
    "slip": "it slips out of the fingers during the search",
    "aside": "it comes off the studs as the hand opens, and lies beside them",
    "high": "one end stays 1 mm up until both ends are pressed",
    "rock": "it sits 1.4 mm high until both its ends are pressed, a 2x2 on the two sides the jaws held",
    "stiff": "it sits 1.4 mm high through three repairs, and goes down when it is pressed after the automatic second start",
    "again": "its studs aren't found four times running: the build gives up and starts afresh by itself, once",
    "drop": "it falls while being lifted off the table",
    "none": "the loose brick is gone when the hand gets there",
    "fall": "it slips out on the way and lands on the table",
    "tumble": "it slips out on the way and lands flat on the plate",
    "side": "it slips out on the way and lies on its side on the plate, where no hand can take it",
    "long": "the same, and the program breaks; after the restart the search takes longer than the other arm's patience",
    "bump": "it meets an edge on the way down",
    "hard": "the push that seats it gets too strong",
    "catch": "a stud's edge catches it before it has slid over to the brick beside it",
    "colour": "the wrong colour was fetched and pressed on: nobody pulls at it, a person is asked",
    "misread": "it is right, but the camera says every time that it is 10 mm off: it has to stay where it is",
    "shift": "it went all the way down on the wrong studs and holds on: a person is asked, and nobody pulls at it",
    "late": "it is knocked off its place once the whole model stands",
    "lost": "it is gone from the plate once the whole model stands",
    "borrow": "it is gone and so are the spares: takes one meant for later; before that one is needed, somebody lays another on the table",
    "nospare": "the same, but nobody lays another: a person is asked, and only once that kind has run out",
    "blocked": "its arm, brick in hand, is in the other one's way, and the straight way home passes the other arm at 42 mm",
    "apart": "the two arms see the plate 1.6 mm apart",
    "light": "in the first round of pictures the overhead camera can't make out the plate",
    "break": "the link breaks while the brick is carried to its place, and the program starts again",
    "cut": "it comes off the studs, and the program breaks while that is being put right",
    "reach": "the arm's controller refuses to go down to the loose brick, though it was in reach on paper",
    "standoff": "both arms are about to start a move that the other one is in the way of, and neither is waiting for its turn",
}
ALWAYS = 10 ** 6
USUAL = {"stiff": 4, "again": 4, "misread": ALWAYS}         # as often as it takes, or as it was with the real arms

if "--list-kinds" in sys.argv:                            # before the slow imports: other programs ask this
    print(json.dumps([{"kind": k, "expect": e, "needs": NEEDS.get(k), "about": ABOUT[k]} for k, e in EXPECT.items()], indent=1))
    sys.exit()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.pop("URCELL_WORKER", None)
import numpy as np

from urcell import arm as A, build as U, build_two as W, gripper as G, manip_cli, studs, vision
from urcell.autocal import inverse_kinematics as nominal_ik
from urcell.calibration import Calibration, jaw_axis
from urcell.collision import Scene
from urcell.config import load_config
from urcell.geometry import from_pose, inverse, to_pose, transform
from urcell.kinematics import flange_pose as nominal_fk
from urcell.poses import REAL_FILE, PoseStore
from urcell.studs import BRICK, PITCH, STUD, Loose

ap = argparse.ArgumentParser()
ap.add_argument("--fast", type=float, default=2.0, help="the arms move this many times faster than told")
ap.add_argument("--speed", default="0.8")
ap.add_argument("--error", default="0.4,-0.3", help="mm the camera is off")
ap.add_argument("--spots", default="right:-5,-23;right:-9,-11;right:-14,-4;left:60,-14;left:64,-7;left:54,3")
ap.add_argument("--colours", default="", help="one per spot, for a design that asks for colours")
ap.add_argument("--design", default=str(W.REPO_ROOT / "designs" / "pyramid_two.yaml"))
ap.add_argument("--photo", help="a picture from the overhead camera: rehearse with the bricks that really lie there")
ap.add_argument("--stock", help="these loose bricks instead of those in the photo: a list urcell.stock wrote")
ap.add_argument("--plate-file", default="", metavar="FILE", help="keep what the arms saw of the plate there, as a real build does in calibration/plate.json: "
                "a second rehearsal with the same file knows the plate from the first")
ap.add_argument("--breaks", default="", metavar="S,S", help="the program breaks this many seconds in, and is started again")
ap.add_argument("--cut", default="", metavar="N:S,...", help="the program breaks S seconds into the Nth time something is put right")
ap.add_argument("--bricks", default="99", help="stop after this many")
ap.add_argument("--sag", type=float, default=0.004, help="rad, how the right arm differs from the nominal one")
ap.add_argument("--alone", action="store_true", help="first the right arm presses one brick by itself")
ap.add_argument("--trouble", default="", help="see above")
ap.add_argument("--list-kinds", action="store_true", help="print every kind of trouble as JSON, and nothing else")
ap.add_argument("--on", default="", metavar="N,N", help="these bricks of the design are on the plate already")
ap.add_argument("--checker", default="on", choices=["on", "off"], help="as for the real program")
ap.add_argument("--late", type=float, default=0.15, help="s the overhead picture is older than the joints the checker is told")
ap.add_argument("--cable", type=float, default=27, help="pixels (2.2 mm each) that a loose cable hangs beside the arms in the overhead picture")
ap.add_argument("--tint", type=float, default=0.125, help="how much bluer the overhead camera shows everything while an arm is in view: its white balance")
ap.add_argument("--blind", action="store_true", help="the camera can't tell bricks on the plate apart, as with one colour side by side")
ap.add_argument("--pictures", default=tempfile.mkdtemp(), help="where the pictures of each check go")
opt = ap.parse_args()
os.environ["URCELL_REHEARSAL"] = "1"                      # its pictures are no evidence
TROUBLE = {}
for x in filter(None, opt.trouble.split(",")):
    n, kind = x.split(":")
    kind, _, times = kind.partition("*")
    if kind not in EXPECT:
        sys.exit(f"--trouble: there is no kind '{kind}'; see --list-kinds")
    TROUBLE.setdefault(int(n) - 1, {})[kind] = ALWAYS if times == "x" else int(times or USUAL.get(kind, 1))


ASKED = {(n, k) for n, t in TROUBLE.items() for k in t}   # what is to go wrong, and what did
HAPPENED = set()


def due(brick, *kinds):
    """Is it time for one of these? Counts it."""
    t = TROUBLE.get(DESIGN.index(brick), {}) if brick is not None else {}
    for k in kinds:
        if t.get(k, 0) > 0:
            t[k] -= 1
            return k
    return None


def happened(brick, kind):
    HAPPENED.add((DESIGN.index(brick), kind))
    print(f"*** brick {DESIGN.index(brick) + 1}: {kind}", flush=True)
    return kind


def goes_wrong(brick, *kinds):
    k = due(brick, *kinds)
    return k and happened(brick, k)


def whole_build(kind):
    """For trouble that belongs to no brick."""
    n = next((n for n, t in TROUBLE.items() if t.get(kind)), None)
    if n is not None:
        happened(DESIGN[n], kind)
    return n is not None


ERROR = np.array([float(x) for x in opt.error.split(",")]) / 1000
SPOTS = [(s.split(":")[0], np.array([float(x) for x in s.split(":")[1].split(",")]) / 100) for s in opt.spots.split(";")]
COLOURS = opt.colours.split(",") if opt.colours else ["blue"] * len(SPOTS)
T_FT, STIFF = transform(np.eye(3), [0, 0, 0.1514]), 40e3
CLUTCH = 18.0                                             # N a brick holds on with; a guess, real ones took 10 to 30
# Every real arm differs a little from the nominal UR5e: joint offsets that put its flange some mm from the model's
# (measured 2026-12-23: right 4.1, 1.2, 1.9 mm; left 0.1, 0.4, 0.2 mm).
OFF = {"left": np.array([0.0005, 0.0002, 0, 0, 0, 0]), "right": np.array([0.004, opt.sag, 0, 0, 0, 0])}
cfg, placed, sims, wrong = load_config(), [], {}, []
BUILDERS, EMPTY, REPEATS = {}, set(), []                  # name -> its builder; places felt to be empty; what was measured again for nothing
DESIGN = U.load_design(opt.design)
PHOTO = np.zeros((720, 1280, 3), np.uint8)
if opt.photo:
    import cv2
    PHOTO = cv2.imread(opt.photo)
    over = Calibration.load("left").overhead
    TABLE = [s for s in studs.coloured_bricks(cv2.imread(opt.photo), over["optics"], Scene.load(cfg).bases["left"] @ over["T_base_cam"], sizes=U.SIZES)
             if -0.40 < s.xy[0] < 0.88 and -0.50 < s.xy[1] < 0.08]
else:
    T = np.array(__import__("json").loads(U.PLATE_FILE.read_text())["T_bench_plate"])
    TABLE = [studs.Seen(s, c, float(np.arctan2(T[1, 0], T[0, 0]))) for (_, s), c in zip(SPOTS, COLOURS)]


if opt.stock:
    TABLE = [studs.Seen(np.array(s["xy"]), s["colour"], s["yaw"], tuple(s["studs"])) for s in json.loads(Path(opt.stock).read_text(encoding="utf-8")) if s["arms"]]
for k in (int(x) - 1 for x in opt.on.split(",") if x):
    b = DESIGN[k]
    placed.append(dict(mid=np.array(b.middle), layer=b.layer, sunk=STUD, half=np.array([b.cols, b.rows]) / 2 + 0.2, yaw=0.0, b=b,
                       was=studs.Seen(np.zeros(2), b.colour, 0.0, b.size)))


def turned(T, s):                                         # into an arm's table frame
    return s._replace(xy=(T @ np.r_[s.xy, 0, 1])[:2], yaw=s.yaw + float(np.arctan2(T[1, 0], T[0, 0])))


def off(a, b, square):                                    # rad between two brick directions
    m = np.pi / 2 if square else np.pi
    return abs((a - b + m / 2) % m - m / 2)


class Robot:
    """One controller: joint positions follow from the time since a move began."""

    def __init__(self, name):
        self.name, self.cal = name, Calibration.load(name)
        self.plate, self.top = U.plate_grid(self.cal)
        self.q, self.move, self.lock = PoseStore(REAL_FILE).get(name, "home").copy(), None, threading.RLock()
        self.closed = self.holding = False
        self.lay = None
        self.layer, self.target, self.sunk, self.worst = 0, np.zeros(2), 0.0, 0.0
        T = W.T_table_bench(self.cal)
        self.loose = [turned(T, s) for s in TABLE if (s.xy[0] > 0.257) == (name == "left")]
        self.brick, self.hand, self.held, self.beside = None, 0.0, None, 0.0
        self.crooked, self.slips = np.zeros(2), False
        self.known = list(self.loose)
        self.refused = None                               # table xy where the controller won't let it go down

    def fk(self, q): return nominal_fk(np.asarray(q) + OFF[self.name])

    def ik(self, T, near):
        q = nominal_ik(T, np.asarray(near) + OFF[self.name])
        return None if q is None else q - OFF[self.name]

    def held_at(self):
        """The middle of the held brick, table xy: the hand may have it one stud off."""
        a = self.across()
        return self.tip()[:2] - self.beside * np.array([np.cos(a), np.sin(a)])

    def half(self): return np.array([self.brick.cols, self.brick.rows]) / 2 + 0.2

    # motion

    def now(self):
        with self.lock:
            if self.move is None:
                return self.q, np.zeros(6)
            way, at, length, v, a, t0 = self.move
            # Pushing until something is felt: no more than twice as fast, or on a busy computer it stops up to 1 mm late (2026-12-28).
            t = (time.perf_counter() - t0) * (min(opt.fast, 2.0) if v <= U.FEEL_SPEED else opt.fast)
            up = min(v / a, np.sqrt(length / a))
            top, whole = a * up, 2 * up + max(0.0, length - a * up * up) / (a * up)
            if t >= whole:
                self.q, self.move = way[-1], None
                return self.q, np.zeros(6)
            d = 0.5 * a * t * t if t < up else length - 0.5 * a * (whole - t) ** 2 if t > whole - up else 0.5 * a * up * up + top * (t - up)
            rate = a * t if t < up else a * (whole - t) if t > whole - up else top
            q = np.array([np.interp(d, at, way[:, j]) for j in range(6)])
            q2 = np.array([np.interp(d + 1e-5, at, way[:, j]) for j in range(6)])
            return q, (q2 - q) / 1e-5 * rate

    def go(self, way, at, v, a):
        with self.lock:
            if at[-1] > 1e-9:
                self.move = (np.array(way), np.array(at), at[-1], v, a, time.perf_counter())

    def halt(self, *_):
        with self.lock:
            self.q, self.move = self.now()[0], None
    stopJ = stopL = servoStop = halt

    def moveJ(self, q, v, a, _):
        self.go([self.q, np.array(q)], [0, float(np.abs(np.array(q) - self.q).max())], v, a)
        return True

    def moveL(self, pose, v, a, _):
        F, goal = self.fk(self.q), from_pose(pose) @ inverse(T_FT)
        far = float(np.linalg.norm(goal[:3, 3] - F[:3, 3]))
        way = [self.q]
        n = max(1, int(np.ceil(far / 0.01)))
        for s in np.linspace(0, 1, n + 1)[1:]:
            T = goal.copy()
            T[:3, 3] = F[:3, 3] + s * (goal[:3, 3] - F[:3, 3])
            k = self.ik(T, way[-1])
            assert k is not None, "a straight line out of reach"
            way.append(k)
        self.go(way, np.linspace(0, far, n + 1), v, a)
        return True

    def servoJ(self, q, v, a, dt, look, gain):
        self.q = self.q + (np.array(q) - self.q) * min(1.0, dt / 0.08)
        return True

    # reading

    def isConnected(self): return True
    def isProgramRunning(self): return True
    def getRobotMode(self): return 7
    def getSafetyMode(self): return 1
    def getTargetSpeedFraction(self): return 1.0
    def getTimestamp(self): return int(time.perf_counter() * 125)
    def getActualQ(self): return self.now()[0]
    def getActualQd(self): return self.now()[1]
    def getActualTCPPose(self): return to_pose(self.fk(self.now()[0]) @ T_FT)
    def isJointsWithinSafetyLimits(self, q): return True
    def isPoseWithinSafetyLimits(self, p):
        x, y, z = (inverse(self.cal.T_base_table) @ np.r_[p[:3], 1])[:3]
        return self.refused is None or z > 0.10 or float(np.hypot(x - self.refused[0], y - self.refused[1])) > 0.03
    def getAsyncOperationProgressEx(self):
        self.now()
        return SimpleNamespace(isAsyncOperationRunning=lambda: self.move is not None)

    def getInverseKinematics(self, pose, near):
        k = self.ik(from_pose(pose) @ inverse(T_FT), near)
        return [] if k is None else k

    def __getattr__(self, name):
        if name in ("setTcp", "setPayload", "disconnect", "stopScript", "reuploadScript"):
            return lambda *a: True
        raise AttributeError(name)

    # touch

    def across(self):
        """The direction, in the table frame, along which a brick in the jaws lies."""
        j = (self.cal.T_base_table[:3, :3].T @ self.fk(self.now()[0])[:3, :3] @ np.r_[jaw_axis(self.cal.T_flange_cam)[:2], 0])
        return float(np.arctan2(j[1], j[0]) + np.pi / 2)

    def tip(self): return (inverse(self.cal.T_base_table) @ self.fk(self.now()[0]) @ np.r_[self.cal.tip, 1])[:3]

    def flat(self, cell):
        """Table frame, from the plate's columns and rows."""
        return self.plate.at(*cell)

    def cell(self, xy):
        c, s = np.cos(self.plate.yaw), np.sin(self.plate.yaw)
        d = xy - self.plate.origin
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) / PITCH

    def getActualTCPForce(self):
        if breaks and time.perf_counter() - began > breaks[0]:
            breaks.pop(0)
            raise RuntimeError("the link broke, as asked")
        x, y, z = self.tip()
        f, side = 0.0, np.zeros(3)
        if self.holding:
            off = self.cell(self.held_at() + ERROR) - self.target + self.crooked
            if z - W.TIP_CLEARANCE > self.top + BRICK * self.layer + 0.001:
                self.sunk = 0.0                               # lifted off the studs again
            deep = self.top + BRICK * self.layer - self.sunk - (z - W.TIP_CLEARANCE)
            if self.lay is not None:                      # just gripped where it lay on the plate or the model
                spot, under, on = self.lay
                up = z - W.TIP_CLEARANCE - under
                if up > 0.004:
                    if on:
                        wrong.append(f"{self.name} pulled off a brick that held on")
                    on = False                            # it has come off
                    self.lay = (spot, under, on) if z - W.TIP_CLEARANCE < self.top + BRICK * self.layer + 0.004 else None
                if self.lay is not None:                  # one that is really on pulls back until it comes off
                    deep, f = 0.0, max(-up, 0.0) * STIFF - (min(CLUTCH, max(up, 0.0) * 20e3) if on and up < 0.0025 else 0.0)
            if np.abs(self.cell(np.array([x, y])) - 15.5).max() >= 17:
                f = max(0.0, W.TIP_CLEARANCE - z) * STIFF                         # the brick stands on the table
            if deep > 0 and np.abs(self.cell(np.array([x, y])) - 15.5).max() < 17:
                f = deep * STIFF
                if np.linalg.norm(off) * PITCH < (0.0008 if self.sunk > 0.0001 else 0.0003) and f > 8 and self.sunk < 0.0017:
                    self.sunk, f = min(STUD, self.sunk + deep), 8.0
            if f > 12 and self.slips:
                self.slips = self.holding = self.closed = False                   # the fingers are still round it, but loose
                placed.append(dict(mid=self.target + [0.4, 0.5], layer=self.layer, sunk=0.0, half=self.half(), yaw=np.radians(7), b=self.brick, was=self.held))
        elif self.closed:
            h, b, c = self.top, None, self.cell(np.array([x, y]))
            for p in reversed(placed):
                if np.all(np.abs(c - p["mid"]) <= p["half"]) and z < self.top + p["layer"] * BRICK + 0.02:
                    h, b = self.top + p["layer"] * BRICK + BRICK + STUD - p["sunk"], p
                    break
            f = max(0.0, (h - z) * STIFF)
            if b and f > 25 and b["sunk"] < STUD and not b.get("stiff"):
                if b.get("stuck"):                        # each end has to be pressed by itself
                    k = 0 if b["b"].cols >= b["b"].rows else 1
                    b["stuck"].discard(int(np.sign(np.round((c[k] - b["mid"][k]) * 2))))
                    if "way" in b:
                        k = b["way"]
                        b["stuck"] = b.get("still", {1, -1}) - {int(np.sign(np.round((c[k] - b["mid"][k]) * 2)))}
                        b["still"] = set(b["stuck"])
                    elif b["b"].size == (2, 2):           # either way across it
                        b["stuck"].discard(int(np.sign(np.round((c[1] - b["mid"][1]) * 2))))
                if not b.get("stuck") and off_by(b) < 0.1:
                    b["sunk"], f = min(STUD, b["sunk"] + h - z), 25.0
        self.worst = max(self.worst, f)
        zero = np.array([-4, -9, 20]) if self.name == 'left' else np.array([1, -2, 9])       # the sensor's own error
        return [*(self.cal.T_base_table[:3, 2] * f + side + self.fk(self.now()[0])[:3, :3] @ zero), 0, 0, 0]


def off_by(p):                                            # studs beside its place
    return float(np.linalg.norm(p["mid"] - np.array(p["b"].middle)))


class Jaws:
    def __init__(self, port): self.r = next(r for n, r in sims.items() if cfg.arm(n).gripper == port)
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def state(self):
        r = self.r
        if r.holding and getattr(r, "falls", False) and r.tip()[2] > 0.05:
            r.falls = r.holding = False
            r.loose.append(r.held._replace(xy=r.tip()[:2] + [0.006, -0.004], yaw=r.across() + r.hand + 0.2))
            r.known = list(r.loose)
        if r.holding and getattr(r, "loses", None) and r.tip()[2] > 0.05 and np.abs(r.cell(r.tip()[:2]) - 15.5).max() < 17:
            if r.loses in ("tumble", "side", "long"):
                placed.append(dict(mid=np.array([15.5, 23.0]), layer=0, sunk=0.0, half=r.half(), yaw=0.5, b=r.brick, was=r.held, fallen=True, side=r.loses != "tumble"))
                if r.loses == "long":
                    BREAK_AT.add(r.brick)
                    LONG.add(r.brick)
            else:
                self.lay_one()
            r.loses, r.holding = None, False
        return self.s()

    def lay_one(self):
        """One like the brick in the hand comes to lie on a free place on the table."""
        r = self.r
        home = turned(W.T_table_bench(r.cal), studs.Seen(np.array([0.60, -0.20] if r.name == "left" else [-0.09, -0.25]), yaw=0.0)).xy
        spots = [home + np.array([i, j]) * 0.02 for i in range(-4, 5) for j in range(-4, 5)]
        spot = max(spots, key=lambda s: min(min((np.linalg.norm(o.xy - s) for o in r.loose), default=1.0), 0.06) - 0.1 * np.linalg.norm(s - home))
        r.loose.append(r.held._replace(xy=spot, yaw=0.8))
        r.known = list(r.loose)

    def s(self):
        if getattr(self.r, "on_side", False):             # as measured on 2026-12-28
            return G.GripperState(True, G.HOLDING, 464, 0)
        return G.GripperState(True, G.HOLDING, 612 if self.r.holding else 20, 0)

    def open(self, **_):
        r = self.r
        r.on_side = False
        if r.holding and r.lay is not None:               # let go again before it came off: it is still there
            placed.append(r.was_on)
            r.lay, r.closed, r.holding = None, False, False
        if r.holding and r.tip()[2] - W.TIP_CLEARANCE < 0.0025 and np.abs(r.cell(r.tip()[:2]) - 15.5).max() > 17:         # back on the table
            r.loose.append(r.held._replace(xy=r.held_at(), yaw=r.across() + r.hand))
            r.known = list(r.loose)
        elif r.holding:
            assert np.linalg.norm(r.cell(r.held_at()) - r.target) < 0.5, f"{r.name} let go in the wrong place"
            b, lies = r.brick, r.across() + r.hand
            if off(lies, r.plate.yaw + b.turn, b.size == (2, 2)) > np.radians(2):
                wrong.append(f"{r.name} turned {b} wrongly")
            p = dict(mid=np.array(r.target), layer=r.layer, sunk=r.sunk, half=r.half(), yaw=0.0, b=b, was=r.held)
            kind = goes_wrong(b, "aside", "cut", "high", "rock", "stiff", "shift")
            if kind == "cut":
                BREAK_AT.add(b)
            if kind in ("aside", "cut"):
                beside = [o["mid"] - p["mid"] for o in placed if o["layer"] == p["layer"]]       # not into a neighbour
                away = -np.sign(sum((d for d in beside if np.abs(d).max() < 4.5), np.zeros(2))[0]) or 1
                p.update(mid=p["mid"] + [0.4 * away, 0.6], sunk=0.0, yaw=np.radians(6))
            if kind == "high":
                p.update(sunk=STUD - 0.001, stuck={1, -1} if b.size[0] > 2 else {1})
            if kind == "rock":
                p.update(sunk=STUD - 0.0014, stuck={1, -1})
                if b.size == (2, 2):                      # not the way the plain presses go, along it as it was held
                    p["way"] = 1 if abs(np.cos(r.across() - r.plate.yaw)) > 0.7 else 0
            if kind == "stiff":                           # brick 8, 2026-12-28; nobody knows what held it up
                p.update(sunk=STUD - 0.0014, stiff=True)
            if kind == "shift":
                p.update(mid=p["mid"] + ([0, 1] if b.cols >= b.rows else [1, 0]))
            placed.append(p)
        r.closed = r.holding = False
        time.sleep(0.2)

    def move(self, p, **_):
        self.r.closed = True
        time.sleep(0.3)
        return self.state()

    def begin(self, p, **_): self.r.closed = p == 0

    def grasp(self, **_):
        r, (x, y, z) = self.r, self.r.tip()
        r.crooked, r.slips, r.lay = np.zeros(2), False, None
        near = [k for k, s in enumerate(r.loose) if np.linalg.norm(s.xy - [x, y]) < 0.004]
        r.closed, r.sunk = True, 0.0
        r.holding = bool(near) and abs(z - W.TIP_CLEARANCE) < 0.002
        if r.holding and (gone := goes_wrong(r.brick, "none", "borrow", "nospare")):
            r.loose.pop(near[0])
            if gone != "none":                            # and every spare the program knows of
                b = BUILDERS[r.name]
                if gone == "nospare":                     # and those it doesn't know of: only what later bricks are to get is left
                    later = [x.center for x in b.meant_for_later(r.brick)]
                    r.loose = [s for s in r.loose if not U.fits(r.brick, s) or any(np.linalg.norm(x - s.xy) < 0.012 for x in later)]
                r.loose = [s for s in r.loose if not any(U.fits(r.brick, x) and np.linalg.norm(x.xy - s.xy) < 0.012 for x in b.spares)]
                r.lay_another = gone == "borrow"
            r.known, r.holding = list(r.loose), False
        r.beside, a = 0.0, r.across()
        beside = lambda p: np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ ([x, y] - r.flat(p["mid"]))
        on = [p for p in placed if np.all(np.abs(beside(p)) < [0.0055, 0.004]) and abs(z - W.TIP_CLEARANCE - r.top - p["layer"] * BRICK) < 0.003]
        if on and on[0].get("side"):
            on[0]["tried"] = on[0].get("tried", 0) + 1
            if on[0]["tried"] > 1:
                REPEATS.append(f"{r.name} gripped the same brick on its side again")
            r.on_side, on = True, []
            print("*** the jaws close on a brick on its side", flush=True)
        if on and not near:                               # off the plate again
            p, way = on[0], r.across()
            lies = r.plate.yaw + p["b"].turn + p["yaw"]
            if off(way, lies, p["b"].size == (2, 2)) > np.radians(2):
                wrong.append(f"{r.name} gripped a brick on the plate askew")
            for o in placed:                              # the open fingers came down beside it
                if o is not p and o["layer"] >= p["layer"]:
                    u, d = np.array([np.cos(way - r.plate.yaw), np.sin(way - r.plate.yaw)]), o["mid"] - r.cell(np.array([x, y]))
                    grid = [d + np.array([i, j]) * (o["half"] - 0.2) for i in np.linspace(-1, 1, 9) for j in np.linspace(-1, 1, 9)]
                    if any(abs(v @ u) * PITCH < 0.010 and U.BETWEEN < abs(v @ [-u[1], u[0]]) * PITCH < 0.029 for v in grid):     # between them is no finger
                        wrong.append(f"{r.name}'s fingers hit a brick on the plate")
            if any(o["layer"] == p["layer"] + 1 and np.all(np.abs(o["mid"] - p["mid"]) < o["half"] + p["half"] - 0.45) for o in placed):
                wrong.append(f"{r.name} pulled a brick out from under another")
            r.lay = (np.array([x, y]), z - W.TIP_CLEARANCE, p["sunk"] > 0.0012 and not p.get("stuck"))
            r.was_on = p
            placed[:] = [o for o in placed if o is not p]
            r.held, r.holding, r.hand, r.beside = p["was"], True, lies - way, float(beside(p)[0])
        elif r.holding:
            r.held, way = r.loose.pop(near[0]), r.across()
            r.known = list(r.loose)
            r.hand = r.held.yaw - way
            if off(way, r.held.yaw, r.held.studs == (2, 2)) > np.radians(2):
                wrong.append(f"{r.name} gripped a brick askew")
            u = np.array([np.cos(way), np.sin(way)])
            for o in r.loose:                             # 29 mm to the outside of the open fingers, 10 mm along the brick
                d = [o.xy + np.array([np.cos(o.yaw), np.sin(o.yaw)]) * p * PITCH + np.array([-np.sin(o.yaw), np.cos(o.yaw)]) * w * PITCH - [x, y]
                     for p in np.linspace(-0.5, 0.5, 9) * o.studs[0] for w in np.linspace(-0.5, 0.5, 5) * o.studs[1]]
                if any(abs(v @ u) < 0.010 and abs(v @ [-u[1], u[0]]) < 0.029 for v in d):
                    wrong.append(f"{r.name}'s fingers hit the {o.colour} brick next to a {r.held.colour} one")
            if getattr(r, "lay_another", False):
                r.lay_another = False
                self.lay_one()
                print("*** somebody lays another one on the table", flush=True)
            if goes_wrong(r.brick, "colour"):
                r.held = r.held._replace(colour="green")
        if r.holding:
            r.crooked = np.array([0.45, 0.0]) if goes_wrong(r.brick, "miss", "again") else np.zeros(2)       # 3.6 mm: past the search
            r.slips = bool(goes_wrong(r.brick, "slip"))
            r.loses = goes_wrong(r.brick, "fall", "tumble", "side", "long")
            r.falls = not (on and not near) and bool(goes_wrong(r.brick, "drop"))
        time.sleep(0.3)
        return self.state()


class Lens:
    def __init__(self, serial): pass
    def frame(self): return PHOTO.copy()
    def close(self): pass
    def __enter__(self): return self
    def __exit__(self, *_): pass


for n in ("left", "right"):
    sims[n] = Robot(n)
by_host = {cfg.arm(n).host(False): r for n, r in sims.items()}


class Dash:
    def __init__(self, host, *_, **__): self.r = by_host[host]
    def serial(self): return cfg.arm(self.r.name).serial
    def is_remote_control(self): return True
    def close(self): pass


class Control:
    FLAG_UPLOAD_SCRIPT = FLAG_DISABLE_REMOTE_CONTROL_CHECK = 0
    def __new__(cls, host, *_): return by_host[host]


sys.modules["rtde_receive"] = types.SimpleNamespace(RTDEReceiveInterface=lambda host, *_: by_host[host])
sys.modules["rtde_control"] = types.SimpleNamespace(RTDEControlInterface=Control)
A.Dashboard, G.Gripper, vision.Camera = Dash, Jaws, Lens
W.PICTURES = Path(opt.pictures)
if not opt.photo:
    from urcell import stock
    stock.Cell.plate_shift, stock.Cell.left_over = lambda c, image: None if image.min() == 255 else (0.0, 0.0), lambda *a: []
if not opt.on and whole_build("light"):
    from urcell import stock
    blinded, look_at_plate = [5], stock.Cell.plate_shift   # a round is five pictures (build_two.plate_place)

    def glaring(cell, image):
        """All white where it should tell the plate from the wood."""
        blinded[0] -= 1
        return look_at_plate(cell, np.full_like(image, 255) if blinded[0] >= 0 else image)
    stock.Cell.plate_shift = glaring
manip_cli._tcp_offset, W.save_plate = lambda arm: T_FT, lambda **_: None
if opt.plate_file:
    import shutil
    if not Path(opt.plate_file).exists():
        shutil.copy(U.PLATE_FILE, opt.plate_file)
    U.PLATE_FILE = W.PLATE_FILE = Path(opt.plate_file)
    W.save_plate = lambda **what: U.save_plate(Path(opt.plate_file), **what)      # its own default path is the real file
W.learned_offset = lambda name: (0.0, 0.0)             # what the real camera gets wrong, the stand-in does not
W.look_fix = lambda cal: None
studs.coloured_bricks = lambda *a: [s for r in sims.values() for x in list(r.loose) if x.studs in a[4]             # those lying there now
                                    for s in [turned(inverse(W.T_table_bench(r.cal)), x)]]
W.TwoNotes.__init__.__defaults__ = (Path(tempfile.mkdtemp()) / "two.json",)
APART = whole_build("apart")


def seen_off(b):                                          # m, table frame: how far off this arm sees everything on the plate
    way = np.array([np.cos(b.plate.yaw), np.sin(b.plate.yaw)])
    return way * (0.0008 if b.p.arm.name == "left" else -0.0008) * APART


W.TurnBuilder._see_studs = lambda b, near: b.p.sleep(0.4) or U.Grid(b.plate.origin + seen_off(b), b.plate.yaw, 90, 0.0002, 1.0)
glare = {"left": 1, "right": 1}                       # one bad picture each


def see_brick(b, rough):
    if glare[b.p.arm.name]:
        glare[b.p.arm.name] -= 1
        raise vision.VisionError("that isn't a 2x4 brick: 23 x 16 mm")
    return clear(b, rough)


W.TurnBuilder._see_brick = see_brick
W.TurnBuilder._glimpse = lambda b, rough, image, T: known_at(b, rough)               # what the picture shows is worked out for real


def clear(b, rough):
    b.p.sleep(0.4)
    b.looked = None, inverse(b.p.cal.T_base_table) @ b.p.flange() @ b.p.cal.T_flange_cam
    return known_at(b, rough)


def known_at(b, rough):
    s = min(sims[b.p.arm.name].known, key=lambda s: np.linalg.norm(s.xy - rough))
    return Loose(s.xy, s.yaw, 0.9, s.colour, s.studs)


def see_on(b, brick, want, top):                          # the wrist camera over the plate, half a millimetre off
    b.p.sleep(0.4)
    return judge_on(b, brick, want, top)


def judge_on(b, brick, want, top):
    r = sims[b.p.arm.name]
    if opt.blind:
        raise vision.VisionError("that isn't a 2x4 brick: 64 x 16 mm")
    near = [p for p in placed if abs(r.top + p["layer"] * BRICK - top) < 0.004 and p["b"].size == brick.size and np.linalg.norm(r.flat(p["mid"]) - want) < 0.030]
    same = [p for p in near if p["was"].colour == brick.colour or brick.colour is None or np.linalg.norm(p["mid"] - brick.middle) < 0.5]
    if not same:
        raise U.Missing(f"there is no {brick.colour or 'blue'} brick there")
    p = min(same, key=lambda p: np.linalg.norm(p["mid"] - brick.middle))
    if p["b"] == brick and off_by(p) < 0.05 and goes_wrong(brick, "misread"):          # brick 13, 2026-12-28: 10.0 mm along it, 1.5 across
        a = r.plate.yaw + brick.turn
        return Loose(r.flat(p["mid"]) + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ [-0.010, 0.0015], a, 0.9, p["was"].colour, brick.size)
    return Loose(r.flat(p["mid"]) + seen_off(b) + [0.0005, 0.0], r.plate.yaw + p["b"].turn + p["yaw"], 0.9, p["was"].colour, p["b"].size)


W.TurnBuilder._see_on, W.TurnBuilder.judge_on = see_on, judge_on


LATE = opt.late


class Above:
    """What the overhead camera shows the checker: the plate with what is on it now, and the arms, much coloured, as the worst case."""
    eye = None

    def __init__(self, serial): pass
    def __enter__(self): return self
    def __exit__(self, *_): pass

    def frame(self):
        import cv2
        was = tuple(Above.was) or [(0.0, {n: x.now()[0] for n, x in sims.items()})]           # as it stood LATE before it was asked
        joints = min(was, key=lambda w: abs(w[0] - (time.monotonic() - LATE)))[1]
        time.sleep(0.17)
        e, im = Above.eye, PHOTO.astype(np.float32) * 0.8           # its short exposure
        part = im[e.y:e.y + e.shape[0], e.x:e.x + e.shape[1]]
        ink = dict(brown=(66, 75, 121), red=(55, 33, 137), blue=(112, 72, 45), yellow=(65, 115, 178), green=(60, 120, 40))
        for p in sorted(placed, key=lambda p: p["layer"]):
            m = e.cover(*(p["mid"] - (np.array([p["b"].cols, p["b"].rows]) - 1) / 2), p["layer"], p["b"].cols, p["b"].rows)[..., None]
            part[:] = part * (1 - m) + m * np.float32(ink.get(p["was"].colour, (112, 72, 45)))
        arms, C.ARM = C.ARM, 0
        arm, (v, u) = e.arms([joints]), np.mgrid[:e.shape[0], :e.shape[1]]
        part[arm] = (70, 72, 70)                          # grey, with small coloured things on it, as the real ones: a plug, a cable, a lid
        part[arm & (u % 12 < 5) & (v % 12 < 5)] = (150, 95, 60)
        away = cv2.distanceTransform((~arm).astype(np.uint8), cv2.DIST_L2, 5)
        part[(away > opt.cable) & (away < opt.cable + 5) & (u % 24 < 11)] = (150, 95, 60)           # a loose blue cable, seen in bits
        C.ARM = arms
        blue = opt.tint * float(np.clip(arm.mean() / 0.05, 0, 1)) + np.random.default_rng(int(time.monotonic() * 5)).normal(0, 0.01)
        im *= np.float32([1 + blue, 1, 1 - blue])
        im += cv2.resize(np.random.default_rng().normal(0, 14, (90, 160, 3)).astype(np.float32), im.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        return np.clip(im, 0, 255).astype(np.uint8)


Above.was = collections.deque(maxlen=60)


def remember():                                           # the real picture and the joints are never of the same moment; here they were, and so
    while True:                                           # nobody saw that bits of a moving arm pass for bricks (2026-12-30)
        Above.was.append((time.monotonic(), {n: x.now()[0] for n, x in list(sims.items())}))
        time.sleep(0.02)


threading.Thread(target=remember, daemon=True).start()


def watch_over(paper, design, serial, state, log, camera, real=W.watch_over):
    return real(paper, design, serial, state, log, Above)


def near_look(image, optics, T, items):                   # the wrist camera in passing
    time.sleep(0.3)
    out = []
    for i in items:
        b = DESIGN[i["number"]]
        p = min((p for p in list(placed) if p["b"] == b), key=off_by, default=None)
        wrong_by = 0 if p is None else off_by(p)
        said = "unclear" if p is None else "off" if wrong_by > 0.5 or goes_wrong(b, "misread") else "fine"
        out.append((i["number"], said, list(i["want"]) if said == "off" else None))
        print(f"in passing: brick {i['number'] + 1} {said}", flush=True)
    return out


from urcell import checker as C
new_eye = C.Eye.__init__


def keep_eye(e, *a, **kw):
    new_eye(e, *a, **kw)
    Above.eye = e


C.Eye.__init__, C.near_look, W.watch_over = keep_eye, near_look, watch_over
seen_of_plate = W.TurnBuilder._see_strays


def see_strays(b, brick, pictures):                       # how much of the plate is in view is worked out for real
    share = seen_of_plate(b, brick, [(np.full((720, 1280, 3), 200, np.uint8), T) for _, T in pictures])[1]
    print(f"{b.p.arm.name}: {len(pictures)} views show {share:.0%} of the free plate", flush=True)
    return [sims[b.p.arm.name].flat(p["mid"]) for p in placed if p.get("fallen")], share


W.TurnBuilder._see_strays = see_strays
for how in ("_put", "place"):
    def aimed(b, brick, x, real=getattr(W.TurnBuilder, how)):
        r = sims[b.p.arm.name]
        r.layer, r.target, r.brick = brick.layer, np.array(brick.middle), brick
        BUILDERS[b.p.arm.name] = b
        if real.__name__ == "place" and goes_wrong(brick, "reach"):
            r.refused = np.array(x.center)
        if real.__name__ == "_put":
            EMPTY.discard(brick)
            if goes_wrong(brick, "break"):
                breaks.insert(0, time.perf_counter() - began + 1.0 / opt.fast)
        return real(b, brick, x)
    setattr(W.TurnBuilder, how, aimed)
feel_for = W.TurnBuilder.touch


def touching(b, brick):
    try:
        return feel_for(b, brick)
    except U.Missing:
        if brick in EMPTY:
            REPEATS.append(f"the empty place of brick {DESIGN.index(brick) + 1} was felt again")
        EMPTY.add(brick)
        raise


W.TurnBuilder.touch = touching
BREAK_AT, LONG, WAITING = set(), set(), {}               # bricks: the program breaks once one is put right; its search takes long; name -> waits for its turn
in_turn, look_over = W.Turns.enter, W.TurnBuilder.fallen


def waiting(turns, name, *a, **kw):
    WAITING[name] = time.monotonic()
    try:
        return in_turn(turns, name, *a, **kw)
    finally:
        WAITING.pop(name, None)


def fallen(b, brick):
    """The other arm's patience runs out while this one looks over the plate; shortened, not to rehearse 90 s."""
    if brick in LONG and K.started_again():
        LONG.discard(brick)
        other, t0 = next(n for n in sims if n != b.p.arm.name), time.monotonic()
        while other not in WAITING and time.monotonic() - t0 < 60:
            b.p.sleep(0.05)
        if other in WAITING:
            W.PATIENCE, usual = 2.0, W.PATIENCE
            b.p.sleep(4.0)
            W.PATIENCE = usual
            print(f"*** {b.p.arm.name} searched twice as long as {other} is patient", flush=True)
        else:
            HAPPENED.discard((DESIGN.index(brick), "long"))
    return look_over(b, brick)


W.Turns.enter, W.TurnBuilder.fallen = waiting, fallen
HOLDUP = {}                                               # name -> [the brick in its hand, is the first move still to be refused, where it stands], while it is in the way
wait_at_plate, way_of, cross, start_path = W.TurnBuilder._at_plate, W.travel, W.TwoGuard.crossing, W.TwoGuard.check_paths
in_the_way = W.TwoGuard.blocks


def straight_home(name, path):
    path = np.atleast_2d(path)
    return np.abs(path[0] - HOLDUP[name][2]).max() < 0.02 and np.abs(path[-1] - PoseStore(REAL_FILE).get(name, "home")).max() < 0.02


def at_plate(b, brick):
    if sims[b.p.arm.name].holding and due(brick, "blocked"):
        HOLDUP[b.p.arm.name] = [brick, True, sims[b.p.arm.name].now()[0]]
    try:
        return wait_at_plate(b, brick)
    finally:
        HOLDUP.pop(b.p.arm.name, None)


def crossing(g, name, path):
    return "left gripper and right wrist 2 42 mm apart" if name in HOLDUP and straight_home(name, path) else cross(g, name, path)


def check_paths(g, paths):
    name = next(iter(paths))
    if name in HOLDUP and (HOLDUP[name][1] or straight_home(name, paths[name])):         # the first way is refused in any case
        HOLDUP[name][1] = False
        raise A.LimitError("the arms block each other: this move would bring left gripper and right wrist 2 42 mm apart")
    return start_path(g, paths)


def once_more_later():
    if STANDOFF:
        TROUBLE[DESIGN.index(STANDOFF.pop())]["standoff"] = 1       # one steps aside or goes home for another reason, waiting for its turn, say: not this trouble


def travel(cfg, b, goal, speed):
    if np.abs(goal - PoseStore(REAL_FILE).get(b.p.arm.name, "home")).max() < 1e-6:
        once_more_later()
    way_of(cfg, b, goal, speed)


def aside(b):
    once_more_later()
    t0 = time.perf_counter()
    step_aside(b)
    YIELDS.append(time.perf_counter() - t0)
    print(f"*** {b.p.arm.name} {'went home' if b._away else 'stepped aside'} in {YIELDS[-1] * opt.fast:.1f} s", flush=True)
    if b.p.arm.name in HOLDUP:
        happened(HOLDUP.pop(b.p.arm.name)[0], "blocked")
        print(f"*** {b.p.arm.name} made way, brick in hand", flush=True)


def leave(turns, name, brick=None):
    """The hand at the plate can't get away past the arm in its way, so that arm's turn doesn't come before it made way."""
    t0 = time.monotonic()
    while set(HOLDUP) - {name} and time.monotonic() - t0 < 15:
        turns.guard.check_halt()
        turns.guard.sleep(0.05)
    give_back(turns, name, brick)


give_back, W.Turns.leave = W.Turns.leave, leave
YIELDS, step_aside, W.TurnBuilder.aside = [], W.TurnBuilder.aside, aside
W.TurnBuilder._at_plate, W.travel, W.TwoGuard.crossing, W.TwoGuard.check_paths = at_plate, travel, crossing, check_paths
STANDOFF = []                                             # the brick, while no arm may start because of the other; ends when one is sent away
too_near, set_off, leave_it = Scene.trouble, W.TurnPicker.joint_move, W.TurnBuilder.make_way


def trouble(scene, paths, gap, *a, **kw):                 # only TwoGuard.check_paths asks with every
    if STANDOFF and kw.get("every") and len(paths) > 1:
        return "left gripper and right wrist 2 42 mm apart"
    return too_near(scene, paths, gap, *a, **kw)


def joint_move(p, options, what):
    b = BUILDERS.get(p.arm.name)
    if b is not None and b.p is p and b._for is not None and not p.at_plate() and due(b._for, "standoff"):
        if set(WAITING) - {p.arm.name}:                   # it waits for this hand to be off the plate, and sets off as soon as it is
            set_off(p, [b.shifted(T, z=0.04) for T in options], what)
            t0 = time.monotonic()
            while set(WAITING) - {p.arm.name} and time.monotonic() - t0 < 20:
                p.sleep(0.02)
        STANDOFF.append(b._for)
    return set_off(p, options, what)


def make_way(b):
    brick = STANDOFF.pop() if STANDOFF else None
    leave_it(b)
    if brick is not None:
        happened(brick, "standoff")
        print(f"*** {b.p.arm.name} went out of the way, waited and went on", flush=True)


Scene.trouble, W.TurnPicker.joint_move, W.TurnBuilder.make_way = trouble, joint_move, make_way
W.TwoGuard.blocks = lambda g, name: name in HOLDUP or in_the_way(g, name)
CUTS = {int(x.split(":")[0]): float(x.split(":")[1]) for x in opt.cut.split(",") if x}
counts, count = [], W.TurnBuilder.count


def counted(b, brick, why):
    count(b, brick, why)
    counts.append(why)
    if brick in BREAK_AT:
        BREAK_AT.discard(brick)
        breaks.insert(0, time.perf_counter() - began + 3.0 / opt.fast)
    if len(counts) in CUTS:
        breaks.insert(0, time.perf_counter() - began + CUTS[len(counts)] / opt.fast)


W.TurnBuilder.count = counted
over_it = W.go_over


look_at_all = W.TurnBuilder.overlook


def disturb(mine):                                        # the whole model stands: some trouble only comes now
    for p in list(placed):
        kind = goes_wrong(p["b"], "late", "lost") if DESIGN.index(p["b"]) in mine else None
        if kind == "late":
            p.update(mid=p["mid"] + [0.4, 0.6], sunk=0.0, yaw=np.radians(8))
        if kind == "lost":
            placed[:] = [o for o in placed if o is not p]


def go_over(b, mine):
    disturb(mine)
    return over_it(b, mine)


def overlook(b, ks):
    disturb(ks)
    return look_at_all(b, ks)


W.go_over, W.TurnBuilder.overlook = go_over, overlook
feel, push = W.TurnBuilder.feel, W.TurnBuilder.push


def bumping(b, T, expect, **kw):
    r = sims[b.p.arm.name]
    if r.holding and goes_wrong(r.brick, "bump"):
        from urcell.pick import PickError
        b.go(T, U.CARRY)
        raise PickError("touched something on the way down (16 N); stopped and backed off")
    if r.holding and getattr(b, "away", np.zeros(2)).any() and goes_wrong(r.brick, "catch"):
        return expect - 0.0017, feel(b, T, expect, **kw)[1]
    return feel(b, T, expect, **kw)


def hard(b, down, force, zero, *a, **kw):
    r = sims[b.p.arm.name]
    if r.holding and force == U.SEAT_PUSH and goes_wrong(r.brick, "hard"):
        raise U.BuildError("too much force (62 N down, 3 N sideways); backed off")
    return push(b, down, force, zero, *a, **kw)


W.TurnBuilder.feel, W.TurnBuilder.push = bumping, hard
from urcell import keep_going as K
SAID, whole_run = [""], W.run                             # the last error


def run(a):
    SAID[0] = ""
    try:
        return whole_run(a)
    except Exception as e:
        SAID[0] = str(e)
        raise


W.run = run
K.is_worker, K.watch_links, K.finish = lambda: True, lambda: None, lambda code: None      # in this process, unsupervised

breaks, began = [float(x) for x in opt.breaks.split(",") if x], time.perf_counter()
trace, over = [], threading.Event()


def record():
    while not over.is_set():
        trace.append((time.perf_counter(), *(sims[n].now()[0] for n in ("left", "right"))))
        time.sleep(0.01)


t = threading.Thread(target=record, daemon=True)
t.start()
if opt.alone:
    print("right alone:", W.main(["--speed", "0.5", "--only", "right", "--bricks", "1", "-y"]), flush=True)
afresh = 0
while True:
    try:
        code = W.main([opt.design, "--speed", opt.speed, "--bricks", opt.bricks, "--checker", opt.checker, "-y", *(["--on", opt.on] if opt.on and not K.started_again() else [])])
        if code == K.GAVE_UP and not afresh:              # what the keeper does (urcell.keep_going)
            afresh = 1
            print("=== gave up on a brick; starting afresh, once", flush=True)
            K.started_again = K.tries_anew = lambda: True
            for p in placed:
                if p.pop("stiff", False):                 # felt lightly it read 1.2 mm; here everything reads 0.3 to 0.4 too high
                    p.update(sunk=STUD - 0.0008)
            continue
        break
    except RuntimeError as e:
        for x in sims.values():
            x.halt()
        print(f"=== {e}; heights " + ", ".join(f"{n} {x.tip()[2] * 1000:.0f} mm{' holding' if x.holding else ''}" for n, x in sims.items()), flush=True)
        K.started_again, K.tries_anew = lambda: True, lambda: False
over.set()
t.join()
scene = Scene.load(cfg)
L, R = (np.array([x[k] for x in trace]) for k in (1, 2))
gap, label = [], []
for i in range(0, len(L), 500):
    g, names, own = scene.gaps({"left": L[i:i + 500], "right": R[i:i + 500]})
    g = np.where(own, np.inf, g)
    gap += g.min(1).tolist()
    label += [names[k] for k in g.argmin(1)]
both = np.mean([(np.abs(np.diff(X[::10], axis=0)).max(1) > 1e-4) for X in (L, R)], axis=0) == 1
i = int(np.argmin(gap))
placed[:] = [p for p in placed if not p.get("side")]      # left lying there on purpose
good = sum(abs(p["sunk"] - STUD) < 1e-4 and off_by(p) < 0.05 and abs(p["yaw"]) < 0.01 and p["b"].colour in (None, p["was"].colour) for p in placed)
hands = " ".join(f"{n} hand {x.tip()[2] * 1000:.0f} mm up{' holding' if x.holding else ''}{' at home' if np.abs(x.q - PoseStore(REAL_FILE).get(n, 'home')).max() < 0.02 else ''}," for n, x in sims.items())
print(f"RESULT exit {code}; bricks on {len(placed)} of {len(DESIGN)}, right {good}, all in {all(abs(p['sunk'] - STUD) < 1e-4 for p in placed)}; {hands} {'WRONG: ' + '; '.join(wrong) if wrong else 'all turned and coloured right'}; smallest gap anywhere "
      f"{min(gap) * 1000:.0f} mm ({label[i]}, at {trace[i][0] - trace[0][0]:.0f} s of {trace[-1][0] - trace[0][0]:.0f}); both moving "
      f"{both.mean():.0%} of the time; most force {max(r.worst for r in sims.values()):.0f} N")
print("RESULT_JSON " + json.dumps(dict(
    exit=int(code), on=len(placed), of=len(DESIGN), right=int(good), all_in=all(abs(p["sunk"] - STUD) < 1e-4 for p in placed), wrong=wrong,
    smallest_gap_mm=round(min(gap) * 1000, 1), most_force_N=round(float(max(r.worst for r in sims.values())), 1), asked=U.ASK in SAID[0],
    repeats_measuring=len(REPEATS), repeats=REPEATS, error=SAID[0], repairs=len(counts), started_again=bool(K.started_again()),
    happened=sorted(f"{n + 1}:{k}" for n, k in HAPPENED), not_happened=sorted(f"{n + 1}:{k}" for n, k in ASKED - HAPPENED))), flush=True)
