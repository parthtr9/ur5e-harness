"""The whole two-arm build on this computer: the real program, planner, guard and calibrations; only the controllers, grippers
and cameras are stand-ins. Measures the gap between the arms all the way through. Not a pytest file; no arm is contacted.

    python tests/rehearse_two.py [--fast 2] [--speed 0.8] [--error 0.4,-0.3] [--spots right:x,y;... in bench cm]
"""
import argparse
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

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
ap.add_argument("--spots", default="right:-3.3,-22.3;right:-3.7,-14.4;right:-3.6,-8.6;left:57.0,-5.3;left:55.6,1.4;left:50.8,6.8")
ap.add_argument("--colours", default="", help="one per spot, for a design that asks for colours")
ap.add_argument("--design", default=str(W.REPO_ROOT / "designs" / "pyramid_two.yaml"))
ap.add_argument("--photo", help="a picture from the overhead camera: rehearse with the bricks that really lie there")
ap.add_argument("--breaks", default="", metavar="S,S", help="the program breaks this many seconds in, and is started again")
ap.add_argument("--sag", type=float, default=0.004, help="rad, how the right arm differs from the nominal one")
ap.add_argument("--alone", action="store_true", help="first the right arm presses one brick by itself")
opt = ap.parse_args()
ERROR = np.array([float(x) for x in opt.error.split(",")]) / 1000
SPOTS = [(s.split(":")[0], np.array([float(x) for x in s.split(":")[1].split(",")]) / 100) for s in opt.spots.split(";")]
COLOURS = opt.colours.split(",") if opt.colours else ["blue"] * len(SPOTS)
T_FT, STIFF = transform(np.eye(3), [0, 0, 0.1514]), 40e3
# Every real arm differs a little from the nominal UR5e: joint offsets that put its flange some mm from the model's
# (measured 2026-12-23: right 4.1, 1.2, 1.9 mm; left 0.1, 0.4, 0.2 mm).
OFF = {"left": np.array([0.0005, 0.0002, 0, 0, 0, 0]), "right": np.array([0.004, opt.sag, 0, 0, 0, 0])}
cfg, placed, sims, wrong = load_config(), [], {}, []
if opt.photo:
    import cv2
    over = Calibration.load("left").overhead
    TABLE = [s for s in studs.coloured_bricks(cv2.imread(opt.photo), over["optics"], Scene.load(cfg).bases["left"] @ over["T_base_cam"], sizes=U.SIZES)
             if -0.40 < s.xy[0] < 0.88 and -0.50 < s.xy[1] < 0.08]
else:
    T = np.array(__import__("json").loads(U.PLATE_FILE.read_text())["T_bench_plate"])
    TABLE = [studs.Seen(s, c, float(np.arctan2(T[1, 0], T[0, 0]))) for (_, s), c in zip(SPOTS, COLOURS)]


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
        self.layer, self.target, self.sunk, self.worst = 0, np.zeros(2), 0.0, 0.0
        T = W.T_table_bench(self.cal)
        self.loose = [turned(T, s) for s in TABLE if (s.xy[0] > 0.257) == (name == "left")]
        self.brick, self.hand, self.held = None, 0.0, None
        self.known = list(self.loose)

    def fk(self, q): return nominal_fk(np.asarray(q) + OFF[self.name])

    def ik(self, T, near):
        q = nominal_ik(T, np.asarray(near) + OFF[self.name])
        return None if q is None else q - OFF[self.name]

    # motion

    def now(self):
        with self.lock:
            if self.move is None:
                return self.q, np.zeros(6)
            way, at, length, v, a, t0 = self.move
            t = (time.perf_counter() - t0) * opt.fast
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
    def isPoseWithinSafetyLimits(self, p): return True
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
            off = self.cell(np.array([x, y]) + ERROR) - self.target
            if z - W.TIP_CLEARANCE > self.top + BRICK * self.layer + 0.001:
                self.sunk = 0.0                               # lifted off the studs again
            deep = self.top + BRICK * self.layer - self.sunk - (z - W.TIP_CLEARANCE)
            if deep > 0 and np.abs(self.cell(np.array([x, y])) - 15.5).max() < 17:
                f = deep * STIFF
                if np.linalg.norm(off) * PITCH < (0.0008 if self.sunk > 0.0001 else 0.0003) and f > 8 and self.sunk < 0.0017:
                    self.sunk, f = min(STUD, self.sunk + deep), 8.0
        elif self.closed:
            h, b, c = self.top, None, self.cell(np.array([x, y]))
            for p in reversed(placed):
                if np.all(np.abs(c - p["mid"]) <= p["half"]):
                    h, b = self.top + p["layer"] * BRICK + BRICK + STUD - p["sunk"], p
                    break
            f = max(0.0, (h - z) * STIFF)
            if b and f > 25 and b["sunk"] < STUD:
                b["sunk"], f = min(STUD, b["sunk"] + h - z), 25.0
        self.worst = max(self.worst, f)
        zero = np.array([-4, -9, 20]) if self.name == 'left' else np.array([1, -2, 9])       # the sensor's own error
        return [*(self.cal.T_base_table[:3, 2] * f + side + self.fk(self.now()[0])[:3, :3] @ zero), 0, 0, 0]


class Jaws:
    def __init__(self, port): self.r = next(r for n, r in sims.items() if cfg.arm(n).gripper == port)
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def state(self): return G.GripperState(True, G.HOLDING, 612 if self.r.holding else 20, 0)

    def open(self, **_):
        r = self.r
        if r.holding:
            assert np.linalg.norm(r.cell(r.tip()[:2]) - r.target) < 0.5, f"{r.name} let go in the wrong place"
            b, lies = r.brick, r.across() + r.hand
            if off(lies, r.plate.yaw + b.turn, b.size == (2, 2)) > np.radians(2):
                wrong.append(f"{r.name} turned {b} wrongly")
            if r.held.studs != b.size or b.colour not in (None, r.held.colour):
                wrong.append(f"{r.name} used {r.held.colour} {r.held.studs} for {b}")
            placed.append(dict(mid=np.array(r.target), layer=r.layer, sunk=r.sunk, half=np.array([b.cols, b.rows]) / 2 + 0.2))
        r.closed = r.holding = False
        time.sleep(0.2)

    def move(self, p, **_):
        self.r.closed = True
        time.sleep(0.3)
        return self.state()

    def begin(self, p, **_): self.r.closed = p == 0

    def grasp(self, **_):
        r, (x, y, z) = self.r, self.r.tip()
        near = [k for k, s in enumerate(r.loose) if np.linalg.norm(s.xy - [x, y]) < 0.004]
        r.closed, r.sunk = True, 0.0
        r.holding = bool(near) and abs(z - W.TIP_CLEARANCE) < 0.002
        if r.holding:
            r.held, way = r.loose.pop(near[0]), r.across()
            r.hand = r.held.yaw - way
            if off(way, r.held.yaw, r.held.studs == (2, 2)) > np.radians(2):
                wrong.append(f"{r.name} gripped a brick askew")
            u = np.array([np.cos(way), np.sin(way)])
            for o in r.loose:                             # 29 mm to the outside of the open fingers, 10 mm along the brick
                d = [o.xy + np.array([np.cos(o.yaw), np.sin(o.yaw)]) * p * PITCH + np.array([-np.sin(o.yaw), np.cos(o.yaw)]) * w * PITCH - [x, y]
                     for p in np.linspace(-0.5, 0.5, 9) * o.studs[0] for w in np.linspace(-0.5, 0.5, 5) * o.studs[1]]
                if any(abs(v @ u) < 0.010 and abs(v @ [-u[1], u[0]]) < 0.029 for v in d):
                    wrong.append(f"{r.name}'s fingers hit the {o.colour} brick next to a {r.held.colour} one")
        time.sleep(0.3)
        return self.state()


class Lens:
    def __init__(self, serial): pass
    def frame(self): return None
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
manip_cli._tcp_offset, W.save_plate = lambda arm: T_FT, lambda **_: None
W.learned_offset = lambda name: (0.0, 0.0)             # what the real camera gets wrong, the stand-in does not
studs.coloured_bricks = lambda *a: [s for s in TABLE if s.studs in a[4] and any(       # those still lying there
    np.linalg.norm(turned(W.T_table_bench(r.cal), s).xy - x.xy) < 1e-6 for r in sims.values() for x in r.loose)]
W.TwoNotes.__init__.__defaults__ = (Path(tempfile.mkdtemp()) / "two.json",)
W.TurnBuilder._see_studs = lambda b, near: b.p.sleep(0.4) or U.Grid(b.plate.origin, b.plate.yaw, 90, 0.0002, 1.0)
glare = {"left": 1, "right": 1}                       # one bad picture each


def see_brick(b, rough):
    if glare[b.p.arm.name]:
        glare[b.p.arm.name] -= 1
        raise vision.VisionError("that isn't a 2x4 brick: 23 x 16 mm")
    return clear(b, rough)


W.TurnBuilder._see_brick = see_brick


def clear(b, rough):
    b.p.sleep(0.4)
    s = min(sims[b.p.arm.name].known, key=lambda s: np.linalg.norm(s.xy - rough))
    return Loose(s.xy, s.yaw, 0.9, s.colour, s.studs)


put = W.TurnBuilder.put


def aimed(b, brick, T):
    r = sims[b.p.arm.name]
    r.layer, r.target, r.brick = brick.layer, np.array(brick.middle), brick
    return put(b, brick, T)


W.TurnBuilder.put = aimed
from urcell import keep_going as K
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
while True:
    try:
        code = W.main([opt.design, "--speed", opt.speed, "-y"])
        break
    except RuntimeError as e:
        for x in sims.values():
            x.halt()
        print(f"=== {e}; heights " + ", ".join(f"{n} {x.tip()[2] * 1000:.0f} mm{' holding' if x.holding else ''}" for n, x in sims.items()), flush=True)
        K.started_again = lambda: True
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
print(f"RESULT exit {code}; bricks on {len(placed)}, all in {all(abs(p['sunk'] - STUD) < 1e-4 for p in placed)}; {'WRONG: ' + '; '.join(wrong) if wrong else 'all turned and coloured right'}; smallest gap anywhere "
      f"{min(gap) * 1000:.0f} mm ({label[i]}, at {trace[i][0] - trace[0][0]:.0f} s of {trace[-1][0] - trace[0][0]:.0f}); both moving "
      f"{both.mean():.0%} of the time; most force {max(r.worst for r in sims.values()):.0f} N")
