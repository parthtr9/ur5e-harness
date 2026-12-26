"""Both arms build one design together: `python -m urcell.build_two designs/pyramid_two.yaml`.

Each arm has its own loose bricks on its own side, looks at them and at the plate once at the start, and does its part of
every brick exactly as one arm alone would (urcell.build). They overlap like this:

  the arm whose turn it is carries its brick in, finds the studs, presses, and leaves
  meanwhile the other one fetches its next brick and waits with it over its own side
  the next one starts in as soon as the first one's hand has left the plate and its way out no longer crosses the way in

One thread per arm. What keeps them apart, on top of the turns:

  TwoGuard.check_paths   a path is only started if it stays PLAN_GAP clear of the whole path the other arm is on, or of
                         where that arm stands. If it doesn't, the arm waits until it does.
  TwoGuard.watch         while anything moves, both arms' live positions and speeds, as with any other move
  Workspace zones        still limit each arm to its side; they are not what keeps two moving arms apart

If anything goes wrong with one arm, both stop. What each hand holds and what is built is written down after every step, so
the same command goes on from there.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from .arm import CAN_MOVE, ArmError, LimitError, LinkDropped, MotionError
from .build import (BRICK, HOVER, PLATE_FILE, PLATE_STUDS, TIP_CLEARANCE, Brick, Builder, BuildError, Placed, build_start, check_design,
                    fits, learned_offset, load_design, plate_grid, rehearse, save_plate)
from .collision import PLAN_GAP, Guard, Scene, line
from .config import REPO_ROOT
from .geometry import inverse
from .kinematics import flange_pose
from .pick import Picker, grasp_flange
from .studs import PITCH, Grid, Loose, Seen
from .vision import BrickPose, VisionError

NOTES_FILE = REPO_ROOT / "calibration" / "build_two.json"
NOTES_LAST = 2 * 3600        # s
OVER = 0.03                  # m past the plate's edge that still counts as over it
STALE = 0.25                 # s without news from the other arm
PATIENCE = 90.0              # s an arm waits for the other to get out of the way, or for its turn
YIELD_AFTER = 0.5            # s an arm waiting for its turn stands in the other one's way before it goes home meanwhile
STUCK = 3.0                  # s both wait for each other before that is an error
ROOM = 0.01                  # m more than PLAN_GAP asked of the plan on paper: the real joints differ a little
BRICK_SPOTS = {"right": ((-0.03, -0.10), (-0.10, -0.10), (-0.17, -0.10)),       # good places for loose bricks, bench frame, m
               "left": ((0.57, -0.01), (0.62, -0.04), (0.64, -0.12))}


def say(text: str) -> None:
    """One write per line: two threads talk."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


class Halted(MotionError):
    """The other arm had a problem, so this one stopped too."""


# ----------------------------------------------------------------------------------------- keeping apart


class TwoGuard(Guard):
    """The collision guard for arms driven by one thread each. An arm's own thread is the only one that ever talks to its
    controller; the other thread only copies its latest readings."""

    def __init__(self, scene: Scene, driven, others=None, sleep: Callable[[float], None] = time.sleep):
        super().__init__(scene, driven, others)
        self.sleep = sleep
        self.halt = threading.Event()
        self.why = ""
        self._lock = threading.RLock()
        self._mine = threading.local()
        self._way: dict[str, np.ndarray] = {}             # the path an arm is on, or about to start
        self._blocked: dict[str, bool] = {}
        self._news: dict[tuple, tuple] = {}
        for arm in driven:
            self._hook(arm)

    def _hook(self, arm) -> None:
        """An arm's path is free again the moment its move ends, however it ends."""
        ended = arm._finish

        def finish():
            ended()
            with self._lock:
                self._way.pop(arm.name, None)
        arm._finish = finish

    def drive(self, name: str | None) -> None:
        """This thread drives that arm from here on."""
        self._mine.name = name

    @property
    def me(self) -> str | None:
        return getattr(self._mine, "name", None)

    def fault(self, why: str) -> None:
        if not self.halt.is_set():
            self.why = why
            self.halt.set()

    def check_halt(self) -> None:
        if self.halt.is_set():
            raise Halted(f"stopped because of the other arm ({self.why})")

    def look(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """An arm's joints and speeds. Only its own thread may repair its connection."""
        arm = self.driven[name]
        if name == self.me:
            return arm.joints(), np.asarray(arm.rx.getActualQd(), float)
        rx, now, key = arm.rx, time.monotonic(), (self.me, name)
        if rx is None or not rx.isConnected():
            raise LinkDropped(f"lost sight of {name} for a moment, so the move was stopped")
        stamp = rx.getTimestamp()
        old, since, asked = self._news.get(key, (None, now, now))
        if stamp != old or now - asked > STALE / 2:       # news, or this thread wasn't looking for a while
            since = now
        self._news[key] = (stamp, since, now)
        if now - since > STALE:
            raise LinkDropped(f"{name}'s readings stand still, so the move was stopped")
        return np.asarray(rx.getActualQ(), float), np.asarray(rx.getActualQd(), float)

    def state(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {} if self.others is None else self.others.state()
        return {**out, **{n: self.look(n) for n in self.driven}}

    def watch(self, commanded=None) -> None:
        self.check_halt()
        super().watch(commanded)

    def _taken(self, now: Mapping[str, np.ndarray], but: str) -> dict[str, np.ndarray]:
        """Where every other arm is, or will be on the path it is on."""
        return {n: np.vstack([q, self._way[n]]) if n in self._way else np.atleast_2d(q) for n, q in now.items() if n != but}

    def check_paths(self, paths: Mapping[str, np.ndarray]) -> None:
        """Before a move. Waits while the other arm is in the way; then the path is this arm's until the move ends."""
        self.check_halt()
        if len(paths) != 1:
            raise MotionError("one arm at a time here: each has its own thread")
        (name, path), = paths.items()
        path, t0, stuck, said = np.atleast_2d(path), time.monotonic(), None, False
        alone = self.scene.trouble({name: path}, self.plan_gap)
        if alone:
            raise LimitError(f"refused: this move would bring {alone} (needs {self.plan_gap * 1000:.0f} mm)")
        try:
            while True:
                self.check_halt()
                now = {n: q for n, (q, _) in self._patient_state().items()}
                with self._lock:
                    self._way.pop(name, None)             # a path that was checked but never driven
                    near = self.scene.trouble({name: path, **self._taken(now, name)}, self.plan_gap, every=True)
                    if near is None:
                        self._way[name] = path
                        return
                    self._blocked[name] = True
                    both = all(self._blocked.get(n) for n in self.driven) and not self._way
                stuck = (stuck or time.monotonic()) if both else None
                if stuck and time.monotonic() - stuck > STUCK:
                    raise LimitError(f"the arms block each other: this move would bring {near}")
                if time.monotonic() - t0 > PATIENCE:
                    raise LimitError(f"the other arm stayed in the way for {PATIENCE:.0f} s: this move would bring {near}")
                if not said and time.monotonic() - t0 > 1.0:
                    said = True
                    say(f"  {name} waits: {near}")
                self.sleep(0.05)
        finally:
            self._blocked[name] = False

    def blocks(self, name: str) -> bool:
        """Is another arm waiting to start a move because something is in its way?"""
        return any(b for n, b in list(self._blocked.items()) if n != name)

    def _patient_state(self):
        for left in (5, 4, 3, 2, 1, 0):                   # nothing of this arm moves yet: just look again
            try:
                return self.state()
            except LinkDropped:
                if not left:
                    raise
                self.sleep(0.1)


# ----------------------------------------------------------------------------------------- whose turn


class Turns:
    """Bricks go on in the design's order, one hand over the plate at a time."""

    def __init__(self, design: list[Brick], done: set[int], doing: list[int], guard: TwoGuard,
                 over: Callable[[str], bool], names: list[str]):
        """doing: the bricks this run will place, in order. over(name): is that arm's hand over the plate?"""
        self.design, self.done, self.doing, self.guard, self.over, self.names = design, done, doing, guard, over, names
        self.cond = threading.Condition()
        self.plate: str | None = None                     # whose hand may be over the plate

    def _others_off(self, name: str) -> bool:
        try:
            return not any(self.over(n) for n in self.names if n != name)
        except LinkDropped:
            return False                                  # can't see it: assume it is still there

    def enter(self, name: str, brick: int | None = None, alive: Callable[[], None] = lambda: None) -> None:
        """Wait until this arm may go over the plate; with brick, until everything before it is on."""
        t0 = time.monotonic()
        while True:
            self.guard.check_halt()
            alive()
            with self.cond:
                before = [k for k in self.doing if brick is not None and k < brick and k not in self.done]
                if not before and self.plate in (None, name) and self._others_off(name):
                    self.plate = name
                    return
                self.cond.wait(0.03)
            if time.monotonic() - t0 > PATIENCE:
                raise BuildError(f"{name} waited {PATIENCE:.0f} s for its turn at the plate")

    def leave(self, name: str, brick: int | None = None) -> None:
        """Done there. The other arm still waits until this one's hand really is off the plate."""
        with self.cond:
            if brick is not None:
                self.done.add(brick)
            if self.plate == name:
                self.plate = None
            self.cond.notify_all()


class TurnBuilder(Builder):
    """One of the two arms. turns and order (each brick's number in the design) are set right after making it."""

    turns: Turns
    order: dict[Brick, int]
    tight: list[np.ndarray] = ()                          # loose bricks (table xy) it can't fetch while the other arm is at the plate
    aside: Callable[[], None] = staticmethod(lambda: None)          # out of the other arm's way
    back: Callable[[], None] = staticmethod(lambda: None)           # to where its paths are planned from
    _since: float | None = None                           # when it began to stand in the other arm's way
    _away: bool = False

    def before(self, brick: Brick) -> list[Brick]:
        return self.turns.design[:self.order[brick]]

    def place(self, brick: Brick, loose: Loose) -> Placed:
        if not any(np.linalg.norm(t - loose.center) < 0.02 for t in self.tight):
            return super().place(brick, loose)
        self.p.log("  the next brick is close to the plate: fetching it once the other arm is away")
        self.aside()                                      # waiting over it, or over the plate, would block the other arm
        self._at_plate(brick)
        self.back()
        return super().place(brick, loose)                # by way of put, which finds that it is its turn already

    def alive(self) -> None:
        """A waiting arm that was stopped at the pendant must stop the other one too."""
        mode = self.p.arm.safety_mode()
        if mode not in CAN_MOVE:
            raise MotionError(f"{self.p.arm.name} was stopped while it waited: {mode}")
        if self._away or not self.turns.guard.blocks(self.p.arm.name):
            self._since = None
            return
        self._since = self._since or time.monotonic()
        if time.monotonic() - self._since > YIELD_AFTER:  # the other one can't get off the plate past this one
            self.p.log("  making way for the other arm")
            self._away = True
            self.aside()

    def _at_plate(self, brick: Brick) -> tuple[str, int]:
        name, k = self.p.arm.name, self.order[brick]
        t = time.perf_counter()
        self._since, self._away = None, False
        self.turns.enter(name, k, self.alive)
        if self._away:
            self._away = False
            self.back()
        self.built = [self.turns.design[i] for i in sorted(self.turns.done) if i != k]        # the other arm's too
        self.lap(None)
        self.laps["wait"] = time.perf_counter() - t
        return name, k

    def put(self, brick: Brick, T_place: np.ndarray) -> Placed:
        at = self._at_plate(brick)
        out = super().put(brick, T_place)
        self.turns.leave(*at)
        return out

    def go_on(self, brick: Brick, hand, loose: Loose | None = None) -> Placed:
        if hand[0] == "held":
            return super().go_on(brick, hand, loose)      # by way of put
        at = self._at_plate(brick)
        out = super().go_on(brick, hand)
        self.turns.leave(*at)
        return out

    def survey(self, *a, **kw) -> None:
        self.turns.enter(self.p.arm.name, None, self.alive)
        super().survey(*a, **kw)
        self.turns.leave(self.p.arm.name)

    def look_round(self, first: Brick, roughs: list[np.ndarray], spare: list[np.ndarray] = ()) -> list[Loose]:
        """The arm that places the first brick looks at the plate first, the other one at its bricks: at the same time."""
        if not self.turns.doing or self.order[first] == self.turns.doing[0]:
            return super().look_round(first, roughs, spare)
        self.turn, dist, same = self.one_view(first, roughs)
        turn, loose = self.turn, self.look_all(roughs, spare, dist if same else None)
        if first.layer:                                   # it will feel the bricks below: they have to be on first
            self._at_plate(first)
        self.survey(first.middle, turn, dist, first.touch(self.built), first.layer, first.turn)
        return loose


# ----------------------------------------------------------------------------------------- memory


class TwoNotes:
    """What both arms saw and did, on disk after every step. Positions are in each arm's own table frame."""

    def __init__(self, cals: Mapping, design: list[Brick], path: Path = NOTES_FILE):
        self.path, self.lock = path, threading.Lock()
        self.key = json.loads(json.dumps(dict(
            design=[[b.col, b.row, b.layer, b.cols, b.rows, b.colour] for b in design],
            calibration={n: [np.asarray(m).tolist() for m in (c.T_base_table, c.T_flange_cam, c.tip)] for n, c in sorted(cals.items())})))
        self.done: set[int] = set()
        self.goal: list[int] | None = None                # the bricks this run is to place; a restart does no others
        self.arms: dict[str, dict] = {}                   # name -> grid, plate_z, loose, hand: (state, flange pose, brick) or None

    def load(self) -> bool:
        """True if there are notes of this very design and these calibrations, not too old."""
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if d["key"] != self.key or not 0 <= time.time() - d["time"] < NOTES_LAST:
                return False
            arms = {}
            for n, a in d["arms"].items():
                g, h = a["grid"], a["hand"]
                arms[n] = dict(grid=Grid(np.array(g["origin"]), g["yaw"], g["studs"], g["spread"], g["size"]), plate_z=a["plate_z"],
                               loose=[Loose(np.array(b[:2]), *b[2:]) for b in a["loose"]],
                               hand=(h[0], np.array(h[1]), h[2]) if h else None)
            self.done, self.arms, self.goal = set(d["done"]), arms, d["goal"]
            return True
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return False

    def save(self) -> None:
        with self.lock:
            arms = {}
            for n, a in list(self.arms.items()):
                g, h = a["grid"], a["hand"]
                arms[n] = dict(grid=dict(origin=[float(x) for x in g.origin], yaw=float(g.yaw), studs=int(g.studs),
                                         spread=float(g.spread), size=float(g.size)), plate_z=float(a["plate_z"]),
                               loose=[[float(b.center[0]), float(b.center[1]), float(b.yaw), float(b.match), b.colour, list(b.studs)] for b in a["loose"]],
                               hand=[h[0], np.asarray(h[1]).tolist(), int(h[2])] if h else None)
            new = self.path.with_suffix(".new")
            new.write_text(json.dumps(dict(key=self.key, time=time.time(), done=sorted(self.done), goal=self.goal, arms=arms)), encoding="utf-8")
            new.replace(self.path)

    def forget(self) -> None:
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------- the run


def load_shared(path) -> tuple[list[Brick], list[str]]:
    """(design in building order, which arm places each brick)."""
    import yaml
    bricks = load_design(path)
    who = [b.get("arm") for b in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["bricks"]]
    if any(w not in ("left", "right") for w in who):
        raise BuildError(f"{path}: every brick needs arm: left or arm: right here")
    return bricks, who


def on_plate(me: Mapping) -> bool:
    """Is its next brick put down already, only not pressed? Then it is no longer among the loose ones."""
    return bool(me["hand"]) and me["hand"][0] == "let go"


def up(b: Builder, me: Mapping | None) -> None:
    """Off the table before anything else, wherever a stopped run left the hand."""
    if me:
        b.plate_z = me["plate_z"]
        if on_plate(me):
            b.p.gripper.open(speed=100)                   # the fingers may still be round the brick
    b.rise()


def check_hand(b: Builder, notes: TwoNotes) -> None:
    """A run stopped between gripping a brick and writing that down leaves one in the hand that would just be dropped."""
    name = b.p.arm.name
    if b.has_brick(b.p.gripper.state()) and not notes.arms.get(name, {}).get("hand"):
        raise BuildError(f"{name} is holding a brick nobody wrote down. Take it out (ur gripper {name} open), put it with the "
                         "loose ones and start again with " + ("--on " + ",".join(str(k + 1) for k in sorted(notes.done))
                                                               if notes.done else "--look"))


def work(b: TurnBuilder, mine: list[int], roughs: list[np.ndarray] | None, notes: TwoNotes, learned: Callable, log: Callable,
         spare: list[np.ndarray] = ()) -> None:
    """One arm's whole part. mine: its bricks still to place; roughs: where to look for them, None if already known;
    spare: where else to look if one of those is no brick."""
    name, design = b.p.arm.name, b.turns.design
    if roughs is not None:
        loose = b.look_round(design[mine[0]], roughs, spare)
        if any(np.linalg.norm(x.center - r) > 0.03 for x, r in zip(loose, roughs)):            # a spare is among them
            loose = [loose[k] for k in rehearse(b, [design[k] for k in mine], [x.center for x in loose])]
        notes.arms[name] = dict(grid=b.grid, plate_z=b.plate_z, loose=loose, hand=None)
        notes.save()
        learned(name, felt=float(b.plate_z))
        log(f"{name}: seen the plate and {len(loose)} bricks")
    me = notes.arms[name]
    b.grid, b.plate_z = me["grid"], me["plate_z"]
    b.seen = [Seen(x.center, x.colour, x.yaw, x.studs) for x in me["loose"]]
    for k in mine:
        def note(state, T, k=k):
            if state == "let go":
                me["loose"].pop(0)                        # that one is used up
            me["hand"] = (state, T, k) if state else None
            if state is None:
                notes.done.add(k)
            notes.save()
        b.note, t = note, time.perf_counter()
        if me["hand"]:
            r = b.go_on(design[k], me["hand"][:2], me["loose"][0] if me["hand"][0] == "held" else None)
        else:
            r = b.place(design[k], me["loose"][0])
        learned(name, learned=b.learned.tolist())
        log(f"BRICK {k + 1} IS ON ({name}): top {r.height_error * 1000:+.1f} mm, {time.perf_counter() - t:.0f} s ("
            + ", ".join(f"{a} {v:.1f}" for a, v in b.laps.items()) + ")")


def together(jobs: Mapping[str, Callable[[], None]], guard: TwoGuard) -> None:
    """Run every arm's job in its own thread. The first real problem stops them all and is raised here."""
    wrong: list[BaseException] = []

    def run(name, job):
        guard.drive(name)
        try:
            job()
        except BaseException as e:
            if not isinstance(e, Halted):
                wrong.append(e)
                guard.fault(f"{name}: {e}")
            try:
                guard.driven[name].stop()
            except Exception as s:
                say(f"could not stop {name}: {s}")
    threads = [threading.Thread(target=run, args=x, name=x[0], daemon=True) for x in jobs.items()]
    switch = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)                         # one arm's planning may not hold up the other's force readings
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.05)
    except BaseException:                                 # Ctrl-C
        guard.fault("stopped from the keyboard")
        for t in threads:
            t.join(10)
        raise
    finally:
        sys.setswitchinterval(switch)
    if wrong:
        raise wrong[0]


# ----------------------------------------------------------------------------------------- on paper


def straight_down(b: Builder, q: np.ndarray, drop: float) -> np.ndarray:
    from .autocal import inverse_kinematics
    F, out = flange_pose(q), [q]
    for s in np.linspace(0, 1, 4)[1:]:
        k = inverse_kinematics(b.shifted(F, z=-drop * s), out[-1])
        if k is None:
            raise LimitError("the arm can't go straight down there")
        out.append(k)
    return np.array(out)


def hovers(b: Builder, xy, height: float, yaws=None) -> list[np.ndarray | None]:
    """Joints HOVER above there for every way the hand can be; None: not in reach. yaws: of the brick's length; if not
    given, a loose brick is there."""
    out = []
    for y in b.grip_yaws(xy) if yaws is None else yaws:
        out += [b.hover(T) for T in grasp_flange(b.p.cal, BrickPose(np.asarray(xy, float), y, 0.032, 0.016, None), flange_pose(b.p.ws.start), height)]
    return out


def over_plate(b: Builder, brick: Brick, before: list[Brick]) -> list[np.ndarray]:
    """Joints HOVER above that brick's place on the plate, for every way the hand can be."""
    return [q for q in hovers(b, b.plate.at(*brick.middle), b.plate_z + brick.layer * BRICK + TIP_CLEARANCE,
                              [b.plate.yaw + t for t in brick.finger_turns(before)]) if q is not None]


def T_table_bench(cal) -> np.ndarray:
    from .autocal import bench_frame
    return inverse(cal.T_base_table) @ bench_frame(cal.T_base_board)


def apart(scene: Scene, paths: Mapping[str, np.ndarray]) -> float:
    """The smallest gap over every combination of positions, not counting an arm against itself."""
    g, _, own = scene.gaps(paths, every=True)
    return float(g[:, ~own].min())


def check_together(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]],
                   loose: Mapping[str, list], gap: float = PLAN_GAP + ROOM) -> dict[str, float]:
    """The other arm must be able to fetch and to stand waiting over its next brick while this one works at the plate, or
    they would wait for each other for ever. steps: (brick, arm) in order; loose: per arm, None for one it already holds.
    Returns the smallest gaps found, m."""
    worst = {"working": np.inf, "going in": np.inf}
    left, spot = {n: list(x) for n, x in loose.items()}, {}
    for k, name in steps:                                 # which loose brick goes where
        spot[k] = left[name].pop(0) if left[name] else None
    first = {}                                            # the way each brick will be done if nothing comes between
    for k, name in steps:
        if spot[k] is not None:
            plans = builders[name].plans(design[k], spot[k])
            if not plans:
                raise LimitError(f"{name} can't take the loose brick meant for brick {k + 1} and set it down")
            first[k] = plans[0]
    def tight(k, name): return any(np.linalg.norm(t - spot[k]) < 0.02 for t in getattr(builders[name], "tight", ()))
    for i, (k, name) in enumerate(steps):
        nxt = next(((j, o) for j, o in steps[i + 1:] if o != name), None)
        if nxt is None or spot[nxt[0]] is None or spot[k] is None or tight(*nxt):
            continue
        (j, other), b = nxt, builders[name]
        o, mine = builders[other], first[k]
        w = straight_down(o, first[j].q_grip, HOVER)
        g = apart(scene, {name: straight_down(b, mine.q_place, HOVER), other: w})
        worst["working"] = min(worst["working"], g)
        if g < gap:
            x, y = (inverse(T_table_bench(o.p.cal)) @ np.r_[spot[j], 0, 1])[:2] * 100
            raise LimitError(f"{other} can't fetch its brick at ({x:.0f}, {y:.0f}) cm and wait there while {name} presses brick "
                             f"{k + 1}: only {g * 1000:.0f} mm apart. Move that brick farther from the plate")
        way = b.p.ws.connect(mine.q_grip, mine.q_place)
        if way is not None:
            legs = np.vstack([line(p, q) for p, q in zip([mine.q_grip, *way], way)])
            g = apart(scene, {name: legs, other: w[:1]})
            worst["going in"] = min(worst["going in"], g)
            if g < gap:
                raise LimitError(f"{name} has no clear way in for brick {k + 1} past {other}, waiting: {g * 1000:.0f} mm")
    return worst


def out_of_the_way(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]],
                   name: str, spot, gap: float = PLAN_GAP + ROOM) -> bool:
    """Can this arm fetch a brick there while the other one works anywhere it will on the plate?"""
    room = clearance(builders, scene, design, steps, name, spot)
    return room is not None and room >= gap


def clearance(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]], name: str, spot) -> float | None:
    """The gap while this arm fetches a brick there and the other one is at its worst place for that; None: out of reach."""
    b = builders[name]
    try:
        here = [straight_down(b, q, HOVER) for q in hovers(b, spot, TIP_CLEARANCE) if q is not None]
        there = [straight_down(builders[n], q, HOVER) for k, n in steps if n != name
                 for q in over_plate(builders[n], design[k], design[:k])]
    except LimitError:
        return None
    other = next(n for n in builders if n != name)
    return min((apart(scene, {name: h, other: t}) for h in here for t in there), default=np.inf) if here else None


def share_out(seen: list[np.ndarray], middle: np.ndarray, need: Mapping[str, int]) -> dict[str, list[np.ndarray]]:
    """Each arm gets everything that looks like a loose brick on its own side of the plate, the nearest first. Bench frame.
    More than it needs is fine: a cable plug can look like a brick, and what is out of reach is passed over."""
    out = {}
    for name, n in need.items():
        side = 1 if name == "left" else -1
        mine = sorted((p for p in seen if side * (p[0] - middle[0]) > PLATE_STUDS / 2 * PITCH + 0.02),
                      key=lambda p: np.linalg.norm(p - middle))
        if len(mine) < n:
            spots = ", ".join(f"({x * 100:.0f}, {y * 100:.0f})" for x, y in BRICK_SPOTS[name][:n])
            raise BuildError(f"{name} needs {n} loose bricks on its side and sees {len(mine)}. Good places, cm: {spots}")
        out[name] = mine
    return out


class OnDemand:
    """A camera that only runs while pictures are wanted: two of them streaming all along would load the computer."""

    def __init__(self, serial: str):
        self.serial, self.cam = serial, None

    def frame(self):
        if self.cam is None:
            from .vision import Camera
            self.cam = Camera(self.serial)                # ready once made: it lets the exposure settle itself
        return self.cam.frame()

    def close(self) -> None:
        cam, self.cam = self.cam, None
        if cam is not None:
            cam.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def travel(cfg, b: Builder, goal: np.ndarray, speed: float) -> None:
    """To a saved pose from anywhere, within the wide limits `ur go home` uses; the guard keeps it off the other arm."""
    from .autocal import AutoViews, Workspace, bench_frame, zones_for
    arm, cal = b.p.arm, b.p.cal
    q = arm.joints()
    if np.abs(q - goal).max() < math.radians(0.5):
        return
    pole = (inverse(bench_frame(cal.T_base_board)) @ cal.overhead["T_base_cam"])[:2, 3]
    for clearance in (0.12, 0.05):
        ws = Workspace(cal.T_flange_cam, cal.T_base_board,
                       zones_for(cal.T_base_board, pole, pole_radius=0.10, ceiling=1.40, clearance=clearance),
                       goal, cfg.arm(arm.name).tool_length, np.radians([400] * 6), np.radians(300))
        stops = ws.connect(q, goal)
        if stops:
            break
    else:
        raise LimitError(f"no clear path for {arm.name}: {ws.problem(q, q) or ws.problem(q, goal)}")
    mover = AutoViews(arm, None, np.eye(4), None, speed, log=b.p.log)
    for s in stops:
        mover.move(s)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m urcell.build_two", description=__doc__.split("\n")[0])
    ap.add_argument("design", nargs="?", default=str(REPO_ROOT / "designs" / "pyramid_two.yaml"))
    ap.add_argument("--only", choices=["left", "right"], help="this arm alone; the other one stays at home")
    ap.add_argument("--bricks", type=int, default=99, metavar="N", help="stop after this many")
    ap.add_argument("--on", default="", metavar="N,N", help="these bricks of the design are already on the plate")
    ap.add_argument("--look", action="store_true", help="forget what an earlier run saw")
    ap.add_argument("--plan-only", action="store_true", help="find the bricks and check everything; no motion")
    ap.add_argument("--speed", type=float, default=0.8, help="joint speed, rad/s")
    ap.add_argument("-y", "--yes", action="store_true")
    a = ap.parse_args(argv)
    from . import keep_going
    try:
        code = run(a)
    except KeyboardInterrupt:
        code = 130
    except (ArmError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        code = 1
    if keep_going.is_worker():
        keep_going.finish(code)
    return code


def run(a) -> int:
    from contextlib import ExitStack
    from . import keep_going
    from .arm import open_cell
    from .calibration import Calibration
    from .config import load_config
    from .gripper import Gripper
    from .manip_cli import _check_cal, _confirm, _pick_workspace, _tcp_offset
    from .poses import REAL_FILE, PoseStore
    from .studs import coloured_bricks
    from .vision import Camera
    cfg, names = load_config(), ["left", "right"]
    design, who = load_shared(a.design)
    cals, poses = {n: Calibration.load(n) for n in names}, PoseStore(REAL_FILE)
    for n in names:
        if cals[n].tip is None or not cals[n].overhead:
            raise ArmError(f"{n} isn't fully calibrated. Run: ur calibrate {n}")
    if not a.plan_only and not keep_going.is_worker():
        if not _confirm(f"{a.only or 'both arms, moving at once,'} will press bricks onto the plate, and go on a few seconds after a "
                        "broken link. Area clear, hand on the e-stop?", a.yes):
            return 1
        args = [a.design, "--bricks", str(a.bricks), "--speed", str(a.speed), "-y"] + ["--look"] * a.look
        args += (["--only", a.only] if a.only else []) + (["--on", a.on] if a.on else [])
        return keep_going.run([sys.executable, "-u", "-m", "urcell.build_two", *args], [cfg.arm(n).host(False) for n in names])
    if keep_going.is_worker():
        keep_going.watch_links()
    notes, again = TwoNotes(cals, design), keep_going.started_again()
    if again:                                             # what the first try saw and did counts, whatever it was told
        if not notes.load() or notes.goal is None:        # finished, or lost: never build a second one unasked
            raise ArmError("there is nothing to go on with; not starting a new build by itself")
    elif a.look or a.on or not notes.load():
        notes = TwoNotes(cals, design)
        notes.done = {int(x) - 1 for x in a.on.split(",") if x}
    if notes.done:
        print("already on: " + ", ".join(str(k + 1) for k in sorted(notes.done)), flush=True)
    steps = [(k, who[k]) for k in range(len(design)) if k not in notes.done and a.only in (None, who[k])][:a.bricks]
    if again:
        steps = [(k, who[k]) for k in notes.goal if k not in notes.done]
    elif not a.plan_only:
        notes.goal = [k for k, _ in steps]
        notes.save()
    if not steps and not again:
        raise ArmError("nothing left to do")
    check_design([design[k] for k in sorted(notes.done)] + [design[k] for k, _ in steps])
    mine = {n: [k for k, w in steps if w == n] for n in names}
    active = [n for n in names if mine[n]]
    for n, m in notes.arms.items():                       # a brick in the hand comes first
        if m["hand"] and (not mine[n] or m["hand"][2] != mine[n][0]):
            raise ArmError(f"{n} still has brick {m['hand'][2] + 1} in hand or not pressed yet; let it finish that one first")
    log = say
    homes, starts = {n: poses.get(n, "home") for n in names}, {n: build_start(poses, n) for n in names}
    with ExitStack() as st:
        cell = st.enter_context(open_cell(names, control=not a.plan_only, sim=False, config=cfg))
        scene = Scene.load(cfg)
        if scene is None:
            raise ArmError("two arms need the collision map: ur calibrate")
        if not a.plan_only and any(arm.guard is None for arm in cell):
            raise ArmError("two arms need the collision guard (is URCELL_GUARD=0 set?)")
        guard, builders = TwoGuard(scene, list(cell)), {}
        for n in names:
            arm = cell[n]
            _check_cal(arm, cals[n])
            if not a.plan_only:
                arm.guard = guard
            grip = None if a.plan_only else st.enter_context(Gripper(cfg.arm(n).gripper))
            if grip and not grip.state().initialized:
                raise ArmError(f"{n}'s gripper needs starting up: ur gripper {n} init")
            plate, z = plate_grid(cals[n])
            p = Picker(arm, st.enter_context(OnDemand(cals[n].camera)), grip, cals[n], _tcp_offset(arm), lambda s: True,
                       workspace=_pick_workspace(cals[n], starts[n]), joint_speed=a.speed, log=lambda s, n=n: log(f"{n}: {s}"))
            p.ws.own = scene.alone(n)
            b = builders[n] = TurnBuilder(p, plate, z, learned_offset(n))
            b.order = {d: k for k, d in enumerate(design)}
        middle = (inverse(T_table_bench(cals["left"])) @ np.r_[builders["left"].plate.at(15.5, 15.5), 0, 1])[:2]

        def over(n: str) -> bool:
            tip = (scene.bases[n] @ flange_pose(guard.look(n)[0]) @ np.r_[cals[n].tip, 1])[:2]
            return bool(np.abs(tip - middle).max() < PLATE_STUDS / 2 * PITCH + OVER)
        turns = Turns(design, set(notes.done), [k for k, _ in steps], guard, over, names)
        for b in builders.values():
            b.turns, b.built = turns, [design[k] for k in sorted(notes.done)]
        if not a.plan_only:
            for n in active:
                check_hand(builders[n], notes)
        unknown = [n for n in active if n not in notes.arms
                   or len(notes.arms[n]["loose"]) + on_plate(notes.arms[n]) < len(mine[n])]
        for n in unknown:
            if notes.arms.get(n, {}).get("hand"):         # looking round needs an empty hand
                raise ArmError(f"{n} has brick {notes.arms[n]['hand'][2] + 1} to finish first: --only {n} --bricks 1")
        if not a.plan_only:
            for n in names:
                guard.drive(n)
                up(builders[n], notes.arms.get(n))
            guard.drive(None)
        for n in names:                                   # nothing to do, or in the overhead camera's way
            if np.abs(cell[n].joints() - homes[n]).max() > math.radians(2) and (n not in active or unknown):
                if a.plan_only:
                    raise ArmError(f"{n} isn't at home. Run: ur go home {n}")
                guard.drive(n)
                travel(cfg, builders[n], homes[n], a.speed)
                guard.drive(None)
        roughs, spare, close = {}, {}, {}
        if unknown:
            o = cals["left"].overhead
            with Camera(o["camera"]) as cam:
                time.sleep(1.0)
                seen = [s for s in coloured_bricks(cam.frame(), o["optics"], scene.bases["left"] @ o["T_base_cam"],
                                                   {d.colour for d in design}, {d.size for d in design})
                        if -0.66 < s.xy[0] < 1.13 and -0.54 < s.xy[1] < 0.08]                    # on the table
            for n in names:
                T = T_table_bench(cals[n])
                builders[n].seen = [s._replace(xy=(T @ np.r_[s.xy, 0, 1])[:2], yaw=s.yaw + math.atan2(T[1, 0], T[0, 0])) for s in seen]
            for n, spots in share_out([s.xy for s in seen], middle, {n: len(mine[n]) for n in unknown}).items():
                b, there = builders[n], [(T_table_bench(cals[n]) @ np.r_[s, 0, 1])[:2] for s in spots]
                if len(active) > 1:
                    room = {i: clearance(builders, scene, design, steps, n, t) for i, t in enumerate(there)}
                    # those it can fetch at any time first, then the ones close to the plate, the least close first
                    fine = sorted((i for i, g in room.items() if g is not None), key=lambda i: -min(room[i], PLAN_GAP + ROOM))
                    close[n] = [there[i] for i in fine if room[i] < PLAN_GAP + ROOM]
                    if len(fine) < len(mine[n]):
                        good = ", ".join(f"({x * 100:.0f}, {y * 100:.0f})" for x, y in BRICK_SPOTS[n][:len(mine[n])])
                        bad = ", ".join(f"({s[0] * 100:.0f}, {s[1] * 100:.0f})" for i, s in enumerate(spots) if i not in fine)
                        raise ArmError(f"{n} needs {len(mine[n])} loose bricks within reach, and has {len(fine)}. "
                                       f"Out of reach, cm: {bad}. Good places: {good}")
                    spots, there = [spots[i] for i in fine], [there[i] for i in fine]
                b.p.flange = lambda q=starts[n]: flange_pose(q)                             # as if it stood at its start
                try:
                    pick = rehearse(b, [design[k] for k in mine[n]], there)
                    roughs[n], spare[n] = [there[i] for i in pick], [t for i, t in enumerate(there) if i not in pick]
                    turn, dist, same = b.one_view(design[mine[n][0]], roughs[n])
                finally:
                    del b.p.flange
                log(f"{n}: its bricks at " + ", ".join(f"({spots[i][0] * 100:.0f}, {spots[i][1] * 100:.0f}) {b.colour_at(there[i]) or ''}".rstrip() for i in pick) + " cm, all in reach, "
                    + ("seen from one camera angle" if same else "seen from several camera angles"))
        if len(active) > 1:
            loose = {n: roughs[n] if n in roughs else
                     [None] * on_plate(notes.arms[n]) + [x.center for x in notes.arms[n]["loose"]] for n in active}
            for n in active:
                b = builders[n]
                b.aside = lambda n=n: travel(cfg, builders[n], homes[n], a.speed)
                b.back = lambda n=n: travel(cfg, builders[n], starts[n], a.speed)
                if n not in roughs:
                    b.seen = [Seen(x.center, x.colour, x.yaw, x.studs) for x in notes.arms[n]["loose"]]
                    close[n] = [s for s in loose[n] if s is not None
                                and (clearance(builders, scene, design, steps, n, s) or 0.0) < PLAN_GAP + ROOM]
            try:                                          # close to the plate can still be fine for where the other arm is just then
                room = check_together(builders, scene, design, steps, loose)
            except LimitError:
                for n in active:
                    builders[n].tight = close[n]
                room = check_together(builders, scene, design, steps, loose)
                log("close to the plate, fetched only while the other arm is away: " + ", ".join(
                    f"{sum(any(np.linalg.norm(t - s) < 0.02 for t in close[n]) for s in loose[n] if s is not None)} by the {n} arm" for n in active))
            if np.isfinite(room["working"]):
                log(f"on paper the arms stay {room['working'] * 1000:.0f} mm apart while one presses and one waits, "
                    f"{room['going in'] * 1000:.0f} mm on the way in")
        if a.plan_only:
            return 0
        keep = threading.Lock()

        def learned(n: str, **what) -> None:
            with keep:                                    # one file for both arms
                for k, v in what.items():
                    old = json.loads(PLATE_FILE.read_text(encoding="utf-8")).get(k, {})
                    save_plate(**{k: {**old, n: v}})
        t0 = time.monotonic()

        def job(n: str) -> None:
            b, q = builders[n], cell[n].joints()
            if n in unknown or b.p.ws.problem(q, q):
                if notes.arms.get(n, {}).get("hand"):     # its start is over the plate: wait for its turn at home, not there
                    b._at_plate(design[mine[n][0]])
                travel(cfg, b, starts[n], a.speed)
            work(b, mine[n], roughs.get(n), notes, learned, log, spare.get(n, ()))
            b.p.camera.close()
            travel(cfg, b, homes[n], a.speed)
        try:
            together({n: (lambda n=n: job(n)) for n in active}, guard)
        finally:
            log(f"{len(notes.done)} of {len(design)} bricks are on, {time.monotonic() - t0:.0f} s")
        notes.forget() if len(notes.done) == len(design) else notes.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
