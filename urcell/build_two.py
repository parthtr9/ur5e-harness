"""Both arms build one design together: `python -m urcell.build_two designs/pyramid_two.yaml`.

Each arm has its own loose bricks on its own side. It looks at one, with whatever others the picture shows, when it is about to fetch
one it hasn't seen; and at the plate at the start, unless that is where it was in an earlier build (recall; --survey looks anyway).
Otherwise it does its part of every brick exactly as one arm alone would (urcell.build). They overlap like this:

  the arm whose turn it is carries its brick in, finds the studs, presses, and leaves
  meanwhile the other one fetches its next brick and waits with it beside the plate, as near its place as the first one's work leaves room
  the next one starts in as soon as the first one is on its way off the plate and what is left of that way doesn't cross the way in
  an arm that is in the way steps aside to the nearest place that is clear, and goes home only if there is none

One thread per arm. What keeps them apart, on top of the turns:

  TwoGuard.check_paths   a path is only started if it stays PLAN_GAP clear of the whole path the other arm is on, or of
                         where that arm stands. If it doesn't, the arm waits until it does.
  TwoGuard.watch         while anything moves, both arms' live positions and speeds, as with any other move
  Workspace zones        still limit each arm to its side; they are not what keeps two moving arms apart

A brick that went on at the first try, near the aim and to its height isn't looked at by the arm that pressed it: the next arm sees it in
passing, before anything goes on it, and the overhead camera watches the plate (urcell.checker). --checker off: every brick is looked at.

A brick that doesn't go on right is put right at once (urcell.build: finish), before anything goes on it or beside it. When all are on, the arm
that put the last one on takes a picture or two of the model. A brick that looks doubtful there, or that no picture has shown in place since
it was pressed, is gone over: is it there, the right colour, on the right studs, all the way down? What isn't is repaired, and everything
is gone over again. A picture of every round goes to logs/. One brick is put
right at most MENDS times, all together at most REPAIRS times, or once per brick of a bigger design; then both arms go home and the build ends with what is wrong.

If anything else goes wrong with one arm, both stop. What each hand holds and what is built is written down after every step, so
the same command goes on from there.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from . import experience
from .arm import CAN_MOVE, ArmError, LimitError, LinkDropped, MotionError
from .build import (ASK, BRICK, HOVER, LEVEL, LOOKS, PLATE_FILE, PLATE_STUDS, STRAY_CLEAR, TIP_CLEARANCE, TURNS, UNSEEN, Brick, Builder, BuildError, GaveUp, Missing, Placed,
                    build_start, check_design, fits, is_down, learned_offset, load_design, look_fix, place_of, plate_grid, rehearse, save_plate, swap)
from .checker import Checker, Doubt, in_view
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
GIVE_WAY = 1.0               # s before that one of them goes out of the way, if it can
SCOOTS = 3                   # times an arm only steps aside while it does one brick; after that it goes home, so two arms can't keep dodging each other
PARKS_TRIED = 60             # of the nearest waiting places, before it goes home
WORTH = 0.25                 # rad nearer to its place a waiting arm has to get for a move beside the plate to be worth it
MENDS, REPAIRS, ROUNDS = 3, 15, 4      # tries at putting one brick right, at all of them together (or one per brick of the design), and at going over the whole model
PLATE_EXPOSURE = 23          # the overhead camera's, for seeing bricks on the plate (2026-12-25; left to itself it took 156)
PICTURES = REPO_ROOT / "logs"
ROOM = 0.01                  # m more than PLAN_GAP asked of the plan on paper: the real joints differ a little
BRICK_SPOTS = {"right": ((-0.03, -0.10), (-0.10, -0.10), (-0.17, -0.10)),       # good places for loose bricks, bench frame, m
               "left": ((0.57, -0.01), (0.62, -0.04), (0.64, -0.12))}


SURE = 0.0020                # m from the aim, at most, for a brick that dropped on to need no look: 1.6 in 9 of 10 real ones, 2.4 at worst


def say(text: str) -> None:
    """One write per line: two threads talk."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


SAME_PLATE = 0.0008, math.radians(0.25), 24 * 3600     # m, rad, s: seen from above no farther than this from where it was when an arm last looked at
# it closely, and that not longer ago, the plate is where it was then. At rest the overhead camera reads within 0.2 mm and 0.2 deg (2026-12-28)
GENERAL = "something is wrong in general"        # then trying again by itself is no use


class Halted(MotionError):
    """The other arm had a problem, so this one stopped too."""


class Ended(Halted):
    """The other arm gave up on a brick: finish cleanly, there is no danger."""


class InTheWay(LimitError):
    """Both arms wait for each other, and this is the one to go out of the way."""
    yields = True                                         # not to be waited out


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
        self._wants: dict[str, np.ndarray] = {}           # the path an arm can't start on because another one is in its way
        self._yields: dict[str, tuple] = {}               # arms that can go out of the way instead of this move; the highest does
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
        """Where every other arm is, or will still be on the path it is on: what lies behind it is free again."""
        return {n: ahead(q, self._way[n]) if n in self._way else np.atleast_2d(q) for n, q in now.items() if n != but}

    def heading(self, name: str) -> np.ndarray:
        """Where that arm's move ends, or where it stands."""
        with self._lock:
            way = self._way.get(name)
        return self.look(name)[0] if way is None else way[-1]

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
                    self._blocked[name], self._wants[name] = True, path
                    both = all(self._blocked.get(n) for n in self.driven) and not self._way
                stuck = (stuck or time.monotonic()) if both else None
                if stuck and time.monotonic() - stuck > STUCK:
                    raise LimitError(f"the arms block each other: this move would bring {near}")
                if stuck and time.monotonic() - stuck > GIVE_WAY and (mine := self._yields.get(name)):
                    if all(mine > r for n, r in list(self._yields.items()) if n != name):
                        raise InTheWay(f"the arms block each other: this move would bring {near}")
                if time.monotonic() - t0 > PATIENCE:
                    raise LimitError(f"the other arm stayed in the way for {PATIENCE:.0f} s: this move would bring {near}")
                if not said and time.monotonic() - t0 > 1.0:
                    said = True
                    say(f"  {name} waits: {near}")
                self.sleep(0.05)
        finally:
            self._blocked[name] = False
            self._wants.pop(name, None)

    @contextmanager
    def can_yield(self, name: str, rank: tuple):
        """In here a move that ends in both arms waiting for each other raises InTheWay for the arm with the higher rank."""
        before, self._yields[name] = self._yields.get(name), rank
        try:
            yield
        finally:
            if before is None:
                self._yields.pop(name, None)
            else:
                self._yields[name] = before

    def crossing(self, name: str, path: np.ndarray) -> str | None:
        """What this path would come too near to, the other arm where it is now or on the path it is on. For choosing a way: check_paths
        still decides when it is driven."""
        try:
            now = {n: q for n, (q, _) in self.state().items()}
        except LinkDropped:
            return None
        with self._lock:
            near = self.scene.trouble({name: np.atleast_2d(path), **self._taken(now, name)}, self.plan_gap + 0.005)
        return None if near is None else str(near)

    def bars(self, name: str, q: np.ndarray) -> bool:
        """Would this arm, standing there, be in the way of a move another one is waiting to start?"""
        want = {n: p for n, p in list(self._wants.items()) if n != name}
        return bool(want) and self.scene.trouble({name: np.atleast_2d(q), **want}, self.plan_gap + 0.005, every=True, slack=-1.0) is not None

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


def ahead(q: np.ndarray, way: np.ndarray) -> np.ndarray:
    """An arm at q on that path: q, and what of the path is still before it."""
    far = np.abs(way - q).max(1)
    return np.vstack([q, way[int(np.flatnonzero(far <= far.min() + 1e-6)[0]):]])


# ----------------------------------------------------------------------------------------- whose turn


class Turns:
    """Bricks go on in the design's order, one hand over the plate at a time."""

    def __init__(self, design: list[Brick], done: set[int], doing: list[int], guard: TwoGuard,
                 over: Callable[[str], bool], names: list[str], tries: dict[int, int] | None = None):
        """doing: the bricks this run will place, in order. over(name): is that arm's hand over the plate?
        tries: how often each brick was put right already."""
        self.tries = {} if tries is None else tries
        self.mending = False                              # then the other arm's patience doesn't run out
        self.ended = ""                                   # why one arm gave up
        self.looked_over = False                          # the finished model, by the arm that put the last brick on
        self.design, self.done, self.doing, self.guard, self.over, self.names = design, done, doing, guard, over, names
        self.cond = threading.Condition()
        self.plate: str | None = None                     # whose hand may be over the plate
        self.queue: dict[str, int | None] = {}            # who waits for its turn, for which brick
        self.whose: dict[int, str] = {}                   # which arm places each brick
        self.work: dict[int, np.ndarray] = {}             # on paper: the joints over and at each brick's place, every way the hand can be
        self.exits: dict[int, np.ndarray] = {}            # and on the way from there to that arm's next loose brick
        self.target: dict[str, np.ndarray] = {}           # the same for the brick an arm has in hand, the way it really holds it

    def share(self, old: "Turns") -> "Turns":
        """The same places on paper, for another round."""
        self.work, self.exits, self.whose = old.work, old.exits, old.whose
        return self

    def free(self, name: str, brick: int | None = None) -> bool:
        """Could this arm go over the plate right now?"""
        return self.plate in (None, name) and not self._before(brick) and self._others_off(name)

    def _before(self, brick: int | None) -> list[int]:
        return [k for k in self.doing if brick is not None and k < brick and k not in self.done]

    def keeps_waiting(self, name: str, brick: int) -> bool:
        """Does another arm stand ready with a brick that waits for nothing but this one?"""
        return any(n != name and k is not None and k not in self.done and set(self._before(k)) <= {brick} for n, k in list(self.queue.items()))

    def others_work(self, name: str) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
        """For each other arm: where it stands while it does its brick, and on its way out after that; as far as that is known."""
        out = []
        for n in self.names:
            k = next((k for k in self.doing if k not in self.done and self.whose.get(k) == n), None)
            at = self.target.get(n, self.work.get(k))
            if n != name and at is not None:
                out.append((n, at, self.exits.get(k)))
        return out

    def in_the_way(self, name: str) -> bool:
        """Does another arm wait for the plate only because this one, itself waiting, has its hand over it?"""
        if self.plate not in (None, *(n for n in self.names if n != name)):
            return False                                  # it is this one's turn
        try:
            return any(n != name and not self._before(k) and self.over(name) for n, k in list(self.queue.items()))
        except LinkDropped:
            return False

    def _others_off(self, name: str) -> bool:
        try:
            return not any(self.over(n) for n in self.names if n != name)
        except LinkDropped:
            return False                                  # can't see it: assume it is still there

    def enter(self, name: str, brick: int | None = None, alive: Callable[[], None] = lambda: None) -> None:
        """Wait until this arm may go over the plate; with brick, until everything before it is on."""
        self.queue[name] = brick
        try:
            self._enter(name, brick, alive)
        finally:
            self.queue.pop(name, None)

    def _enter(self, name: str, brick: int | None, alive: Callable[[], None]) -> None:
        t0 = time.monotonic()
        while True:
            self.guard.check_halt()
            alive()
            if self.ended:
                raise Ended(f"the other arm gave up ({self.ended})")
            if self.mending:
                t0 = time.monotonic()
            with self.cond:
                if self.free(name, brick):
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
                self.plate, self.mending = None, False
            self.cond.notify_all()


class TurnPicker(Picker):
    """A joint move that ends in both arms waiting for each other is planned again after one of them went out of the way. Until 2026-12-28
    only an arm that waited for its turn made way, and two that were both about to start a move ended the build."""

    make_way: Callable[[], None] | None = None            # home, and back when the other one is done at the plate
    at_plate: Callable[[], bool] = staticmethod(lambda: False)

    def joint_move(self, options: list[np.ndarray], what: str) -> np.ndarray:
        guard, name, can = self.arm.guard, self.arm.name, True
        if self.make_way is None or not isinstance(guard, TwoGuard):
            return super().joint_move(options, what)
        for _ in range(4):
            try:
                if not can:                               # it couldn't get away just now: the other one's turn to try
                    can = True
                    return super().joint_move(options, what)
                with guard.can_yield(name, (not self.at_plate(), name)):                 # whoever works at the plate stays, if it can
                    return super().joint_move(options, what)
            except InTheWay as e:
                self.log(f"  {e}: making way")
                why = e
                try:
                    self.make_way()
                except LimitError as e:
                    self.log(f"  can't get out of the way: {e}")
                    can = False
        raise why


class TurnBuilder(Builder):
    """One of the two arms. turns and order (each brick's number in the design) are set right after making it."""

    turns: Turns
    order: dict[Brick, int]
    tight: list[np.ndarray] = ()                          # loose bricks (table xy) it can't fetch while the other arm is at the plate
    parks: list[np.ndarray] = ()                          # joints: places beside the plate and over its own bricks where it can wait
    home: Callable[[], None] = staticmethod(lambda: None)           # all the way: out of the overhead camera's view too
    back: Callable[[], None] = staticmethod(lambda: None)           # from home to where its paths are planned from
    _since: float | None = None                           # when it began to stand in the other arm's way
    _away: bool = False                                   # at home, waiting: it has to come back before it can go on
    _scoots: int = 0                                      # how often it stepped aside for this brick
    _goal: np.ndarray | None = None                       # joints it goes to next, if known

    keep: Callable[[], None] = staticmethod(lambda: None)           # writes the notes
    from_above: Callable[[], list[Seen]] = staticmethod(lambda: [])  # loose bricks nobody knew of, by the overhead camera

    def before(self, brick: Brick) -> list[Brick]:
        k = self.order[brick]
        return [b for i, b in enumerate(self.turns.design) if i < k or i > k and i in self.turns.done]

    def standing_now(self) -> list[Brick]:
        done = set(self.turns.done)
        coming = min((k for k in self.turns.doing if k not in done), default=-1)                   # the other arm may be at it
        return [b for i, b in enumerate(self.turns.design) if i in done or i == coming] if hasattr(self, "turns") else self.built

    def hunt(self) -> list[Seen]:
        self.p.log("  looking for it on the table from above")
        self.home()                                       # out of the overhead camera's view
        found = self.from_above()
        self.back()
        return found

    later: Callable[[], list[Loose]] = staticmethod(lambda: [])      # the loose bricks for what this arm does after this one

    def meant_for_later(self, brick: Brick) -> list[Loose]:
        """Those still lying there. One that is taken stays on the list: when its turn comes its place is found empty, and it is looked
        for on the table, where a person may have laid another by then."""
        return [x for x in self.later() if fits(brick, x) and any(np.linalg.norm(s.xy - x.center) < 0.012 for s in self.seen)]

    def to_come(self, brick: Brick) -> list[Brick]:
        return [self.turns.design[k] for k in self.turns.doing if k not in self.turns.done]

    def count(self, brick: Brick, why: str) -> None:
        k, tries = self.order[brick], self.turns.tries
        self.turns.mending, self.trusted = True, False
        n = self.tries[brick] = tries[k] = tries.get(k, 0) + 1
        self.keep()
        if n > self.mends and self.anew > 0 and sum(tries.values()) <= max(REPAIRS, len(self.turns.design)):
            # What the second start did for brick 8, without both arms going home, the pause and the start-up (74 s, 2026-12-28).
            self.anew -= 1
            n = self.tries[brick] = tries[k] = 1
            self.learned = np.zeros(2)
            self.reseated.discard(brick)
            self.reaimed.discard(brick)
            self.keep()
            self.p.log(f"  brick {k + 1}: put right {self.mends} times already; once more from the beginning, without stopping")
        if n > self.mends:
            self.give_up(brick, f"{why}. It was put right {self.mends} times already")
        most = max(REPAIRS, len(self.turns.design))       # the real house took 6 for its last 11 bricks: 15 would end a whole one
        if sum(tries.values()) > most:
            self.give_up(brick, f"{why}. That would be repair {most + 1}; {GENERAL}")
        self.p.log(f"  brick {k + 1}: {why}. Putting it right ({n} of at most {self.mends})")

    def give_up(self, brick: Brick, why: str) -> None:
        """Home first, then tell the other arm, which goes home too."""
        text = f"brick {self.order[brick] + 1}: {why}"
        self.p.log(f"  giving up on {text}")
        self.rise()
        self.home()
        self.turns.ended = text
        self.turns.leave(self.p.arm.name)
        raise GaveUp(text)

    close: list[np.ndarray] | None = None                 # loose bricks (table xy) that are fetched only while the other arm is away; None: nobody checked
    anew: int = 0                                         # so many times a brick gets its tries again right here, instead of a second start
    _for: Brick | None = None                             # the brick it is busy with
    above: tuple[float, float] | None = None              # Cell.plate_shift in this run

    def aside(self) -> None:
        """Out of the other arm's way: only as far as it takes, and home if there is no such place or it had to do so SCOOTS times for this
        brick. _away tells afterwards whether it is at home, and so has to come back() before it goes on."""
        while self._scoots < SCOOTS:
            self._scoots += 1
            try:
                if not self.scoot():
                    break
                self._away = False
                return
            except LimitError as e:                       # the other one set off meanwhile: from how things are now, once more
                self.p.log(f"  not there: {e}")
        self.home()
        self._away = True

    def scoot(self, worth: float | None = None) -> bool:
        """To the nearest of its waiting places that is clear of the other arm: of its work at the plate and its way out, of the path it is on
        and of the one it is waiting to start. worth: only if that brings it so much (rad) nearer to _goal. False: there is none."""
        arm, guard = self.p.arm, self.turns.guard
        q, goal = arm.joints(), self._goal
        def far(a, b): return float(np.abs(a - b).max())
        ways = [(far(q, p) + (0.0 if goal is None else far(p, goal)), i) for i, p in enumerate(self.parks) if far(q, p) > 0.05
                and (worth is None or goal is not None and far(p, goal) < far(q, goal) - worth)]
        others = self.turns.others_work(arm.name)
        for out in (True, False):                         # clear of the other one's way out too, if there is such a place
            if not out and all(x is None for _, _, x in others):
                break
            for _, i in sorted(ways)[:PARKS_TRIED]:
                p = self.parks[i]
                if any(apart(guard.scene, {arm.name: p, n: at if x is None or not out else np.vstack([at, x])}) < PLAN_GAP + ROOM for n, at, x in others):
                    continue
                if guard.bars(arm.name, p) or self.p.ws.problem(q, p) or guard.crossing(arm.name, line(q, p)):
                    continue
                with guard.can_yield(arm.name, (True, arm.name)):           # never worth holding up the other one
                    self.p._again(lambda: arm.move_joints(p, self.p.v))
                return True
            if worth is not None:                         # only to save time: never at the price of being in the way
                break
        return False

    def make_way(self) -> None:
        """Out of the other arm's way, and on from there once the plate is this one's."""
        self.rise()
        self._away = True
        self.aside()
        if self._for is None:                             # still looking round: look_round gives the plate back
            self._since = None
            self._enter(self.p.arm.name, None)
            self._return()
        else:
            self._at_plate(self._for)

    def _return(self) -> None:
        if self._away:
            self._away = False
            self.back()

    def claim(self, brick: Brick, at=None) -> None:
        if at is not None and self.close is not None and all(np.linalg.norm(at - t) >= 0.02 for t in self.close):
            return                                        # checked on paper at the start: it can be fetched at any time
        if self.turns.plate != self.p.arm.name:           # nobody checked on paper whether the arms fit there together
            self._at_plate(brick)                         # if they don't, alive() makes way

    def place(self, brick: Brick, loose: Loose) -> Placed:
        self._for, self._scoots, self._goal = brick, 0, None
        if any(np.linalg.norm(t - loose.center) < 0.02 for t in self.tight) and not self.turns.free(self.p.arm.name, self.order[brick]):
            self.p.log("  the next brick is close to the plate: fetching it once the other arm is away")
            self._goal = next((q for q in hovers(self, loose.center, TIP_CLEARANCE) if q is not None), None)
            self._away = True
            self.aside()                                  # waiting over it, or over the plate, would block the other arm
            self._at_plate(brick)
        return super().place(brick, self.close_up(loose))                # by way of put, which finds that it is its turn already

    close_up: Callable[[Loose], Loose] = staticmethod(lambda loose: loose)         # a brick only seen from above is looked at first
    trusting: bool = False                                # the plate's place is from an earlier run, and no brick has gone on there yet
    new_grid: Callable[[], None] = staticmethod(lambda: None)       # writes down that the plate was looked at again

    def see_more(self, loose: list[Loose]) -> list[Loose]:
        """The first of these not seen close up yet, now, and whatever else the picture shows of them. If it can't be seen there, a spare of its
        kind; and if there is none, as it was: gripping will tell, and that is put right like any brick that isn't there."""
        want = [i for i, x in enumerate(loose) if x.match == UNSEEN]
        if not want:
            return loose
        first, t = loose[want[0]], time.perf_counter()
        spare = [s.xy for s in self.spares if (s.colour, tuple(s.studs)) == (first.colour, first.studs)]
        try:
            got = self.look_all([loose[i].center for i in want], spare, None)
        except (VisionError, LimitError, BuildError) as e:
            self.p.log(f"  {e}")
            return loose
        out = list(loose)
        for i, x in zip(want, got):
            if x.match != UNSEEN:
                out[i] = x
                self.seen = [Seen(x.center, x.colour, x.yaw, x.studs) if np.linalg.norm(s.xy - loose[i].center) < 0.012 else s for s in self.seen]
        self.spares = [s for s in self.spares if np.linalg.norm(s.xy - out[want[0]].center) > 0.012]
        self.p.log(f"  looked at {sum(x.match != UNSEEN for x in got)} more loose bricks, {time.perf_counter() - t:.1f} s")
        return out

    def set_down(self, brick: Brick) -> Loose:
        """If the very first brick doesn't go on, the plate may have moved since the run it is known from."""
        spot = super().set_down(brick)
        if self.trusting:
            self.trusting = self.felt = False
            self.p.log("  the plate may not be where it was: looking at it")
            turn, dist, _ = self.one_view(brick, [])
            Builder.survey(self, brick.middle, turn, dist, brick.touch(self.built), brick.layer, brick.turn)          # it has the plate
            self.new_grid()
        return spot

    def overlook(self, ks: list[int]) -> dict[int, bool]:
        """One or two pictures of the finished model: which of these bricks they show, and whether it is plainly where it belongs."""
        design, out = self.turns.design, {}
        self.built = [design[i] for i in sorted(self.turns.done)]
        at, top = {k: self.grid.at(*design[k].middle) for k in ks}, {k: self.plate_z + design[k].layer * BRICK for k in ks}
        lift = self.plate_z + BRICK * (1 + max((b.layer for b in self.built), default=0))
        for _ in range(2):
            left, ways = [k for k in ks if k not in out], []
            for k in left[:4]:
                for d in LOOKS:
                    for t in TURNS:
                        for spot in self.off_centre(at[k], t):
                            options = [self.shifted(T, z=lift) for T in self.views(spot, self.plate.yaw, t, d)]
                            T = inverse(self.p.cal.T_base_table) @ options[0] @ self.p.cal.T_flange_cam
                            ways.append((sum(self.in_picture(at[j], T, top[j] + BRICK) is not None for j in left), options))
            for shown, options in sorted(ways, key=lambda w: -w[0]):
                if shown and self.reachable(options):
                    break
            else:
                break
            try:
                self.p.joint_move(options, "Look at the finished model")
            except LimitError:
                break
            self.seen_on = self._picture()
            for k in left:
                if self.in_picture(at[k], self.seen_on[1], top[k] + BRICK) is None:
                    continue
                try:
                    self.sure = True
                    b = self.judge_on(design[k], at[k], top[k])
                    out[k] = bool(self.sure and not self.off(design[k], b) and not self.other_colour(design[k], b))
                except VisionError:
                    out[k] = False
        return out

    def alive(self) -> None:
        """A waiting arm that was stopped at the pendant must stop the other one too."""
        mode = self.p.arm.safety_mode()
        if mode not in CAN_MOVE:
            raise MotionError(f"{self.p.arm.name} was stopped while it waited: {mode}")
        if self._away or not (self.turns.guard.blocks(self.p.arm.name) or self.turns.in_the_way(self.p.arm.name)):
            self._since = None
            return
        self._since = self._since or time.monotonic()
        if time.monotonic() - self._since > YIELD_AFTER:  # the other one can't get off the plate past this one
            self.p.log("  making way for the other arm")
            self._away = True
            try:
                self.aside()
                self._since = None
            except LimitError as e:                       # not from here, not now: the other one's move may have changed that in a moment
                self.p.log(f"  can't yet: {e}")
                self._away, self._since = False, time.monotonic() + 1.0

    def _enter(self, name: str, k: int | None) -> None:
        try:
            self.turns.enter(name, k, self.alive)
        except Ended:                                     # home, and out of the way of whoever puts it right
            if not self._away:
                self.rise()
                self.home()
            raise

    def _at_plate(self, brick: Brick) -> tuple[str, int]:
        name, k = self.p.arm.name, self.order[brick]
        t = time.perf_counter()
        self._since = None
        self._enter(name, k)
        self._return()
        self.built = [self.turns.design[i] for i in sorted(self.turns.done) if i != k]        # the other arm's too
        self.lap(None)
        self.laps["wait"] = time.perf_counter() - t
        return name, k

    # what the other pair of eyes says (urcell.checker)

    checker: Checker | None = None
    trusted = False                                       # has a look shown, since the last trouble, that this arm's bricks land where they are aimed?

    def proven(self, brick: Brick, error: float, found: np.ndarray, ends: bool) -> bool:
        """On at the first try, close to the aim, at its height, and the bricks before it were right. In 117 looks at bricks that were at their
        height (real log, to 2026-12-28) not one was wrong; twice the camera was, and a good brick was pulled out. So no look, 3.5 s
        each: the next arm sees it in passing, before anything goes on it. Without a checker: a look, as ever."""
        sure = (self.checker is not None and self.checker.alive() and self.trusted and not ends and not self._pressed and brick.colour is not None
                and not self.tries.get(brick) and abs(error) <= LEVEL and np.linalg.norm(found) <= SURE)
        if sure:
            self.checker.unseen.add(self.order[brick])
        return sure

    def check(self, brick: Brick) -> bool:
        seen = super().check(brick)
        self.trusted = self.trusted or seen
        return seen

    def glance(self) -> Callable[[float], list] | None:
        """One picture from here, over the place of the next brick, for the bricks nobody has looked at yet. None: there are none in view."""
        c = self.checker
        if c is None or not c.unseen or not c.alive():
            return None
        design, done = self.turns.design, set(self.turns.done)
        c.unseen &= set(on_top(design, done))             # too late for those something is on by now
        T, items = inverse(self.p.cal.T_base_table) @ self.p.flange() @ self.p.cal.T_flange_cam, []
        for k in sorted(c.unseen):
            b, under = design[k], self.plate_z + design[k].layer * BRICK
            at, yaw = self.grid.at(*b.middle), self.grid.yaw + b.turn
            if b.colour and in_view(self.p.cal.optics, T, at, yaw, b.size, under + BRICK):
                items.append(dict(number=k, want=at.tolist(), under=float(under), size=list(b.size), colour=b.colour, yaw=float(yaw),
                                  others=[(self.grid.at(*o.middle).tolist(), float(self.grid.yaw + o.turn), list(o.size), float(self.plate_z + o.layer * BRICK))
                                          for i, o in enumerate(design) if i in done and i != k]))
        if not items:
            return None
        self.p.sleep(0.15)
        try:
            image = self.p.camera.frame()
        except VisionError as e:                          # no reason to stop: they were all the way down
            self.p.log(f"  no look in passing: {e}")
            return None
        return c.near(image, self.p.cal.optics, T, items)

    def look_into(self, T_place: np.ndarray) -> bool:
        """Something may be wrong with what is built: a proper look before this arm's brick goes on. True: it moved for that and is back."""
        if self.checker is None or not self.checker.doubts():
            return False
        self.rise()
        while doubts := self.checker.doubts():            # asked anew each time: some may not count any more
            key, d = doubts[0]
            self.p.log("  looking into it: " + ("something may lie on the plate" if d.brick < 0 else f"brick {d.brick + 1} may be on the wrong studs"))
            self.checker.settle(key, nothing=self.settle_doubt(d) is False)
        self.ready([self.shifted(T_place, z=HOVER)], "Back over the target with the brick")
        return True

    def settle_doubt(self, d: Doubt) -> bool | None:
        """Returns if all is well (False: there was nothing to it) or nobody can tell; a brick that is down on the wrong studs is for a person: nobody pulls at it."""
        if d.brick < 0:
            return self.stray_there(d)
        b = self.turns.design[d.brick]
        if d.brick not in on_top(self.turns.design, self.turns.done):
            return
        try:
            at = self.look_on(b, 2)
        except (VisionError, LimitError) as e:
            self.p.log(f"  the camera can't tell ({e}); its height was right")
            return
        wrong = self.off(b, at)
        if wrong and self.sure and not self.between_studs(b, at):
            self.give_up(b, f"{ASK}: {wrong}, and it is pressed on. Put it on its own studs by hand, then start again")
        self.p.log("  it is where it should be" if not wrong else f"  the camera says {wrong}, but isn't sure; its height was right")
        return None if wrong else False

    def stray_there(self, d: Doubt) -> bool | None:
        """False: nothing lies there."""
        g, spot, pictures = self.grid, self.grid.at(*d.at), []
        lift = self.plate_z + BRICK * max([1, *(o.layer + 1 for o in self.built)])
        for far, t in ((far, t) for far in LOOKS for t in TURNS):
            ways = [self.shifted(T, z=lift) for T in self.views(spot, self.plate.yaw, t, far)]
            if self.p.ws is None or self.reachable(ways):
                try:
                    self.p.joint_move(ways, "Look at the plate")
                    pictures.append(self._picture())
                except (LimitError, VisionError):
                    continue
                if len(pictures) == 2:
                    break
        there = [f for f in (self.see_strays(self._for, pictures)[0] if pictures else []) if np.linalg.norm(f - spot) < 0.03]
        if not there:
            self.p.log("  nothing lies there")
            return False if pictures else None
        c, s, o = math.cos(g.yaw), math.sin(g.yaw), there[0] - g.origin
        self.strays.append([round(float(c * o[0] + s * o[1]) / PITCH, 2), round(float(-s * o[0] + c * o[1]) / PITCH, 2)])
        self.p.log("  something does lie there: it stays, and nothing goes near it")
        if any(b.layer * BRICK < 0.018 and np.linalg.norm(g.at(*b.middle) - there[0]) < STRAY_CLEAR for b in self.to_come(self._for)):
            self.give_up(self._for, f"{ASK}: something lies on the plate where the hand has to go. Take it off")

    def search(self, T_place: np.ndarray, expect: float) -> tuple[np.ndarray, float, np.ndarray]:
        """As ever, but nothing goes on or beside a brick while there is a doubt about it."""
        self.look_into(T_place)
        said = self.glance()
        out = super().search(T_place, expect)
        if said is not None:
            said(3.0)                                     # long since there, as a rule: the search takes 2 to 15 s
        return super().search(T_place, expect) if self.look_into(T_place) else out

    def put(self, brick: Brick, T_place: np.ndarray) -> Placed:
        name, k = self.p.arm.name, self.order[brick]
        self._goal = q = self.hover(T_place) if self.parks else None
        if q is not None:
            try:
                self.turns.target[name] = straight_down(self, q, HOVER)
            except LimitError:
                pass
            if not self.turns.free(name, k) and self.height() > 0.9 * HOVER:
                try:
                    self.scoot(WORTH)                     # waits beside the plate, near its place, rather than where the brick lay
                except LimitError as e:
                    self.p.log(f"  waiting where it is: {e}")
        at = self._at_plate(brick)
        out = super().put(brick, T_place)
        self.turns.target.pop(name, None)
        self.turns.leave(*at)
        return out

    def go_on(self, brick: Brick, hand, loose: Loose | None = None) -> Placed:
        self._for, self._scoots, self._goal = brick, 0, None
        if hand[0] == "held" and (loose is not None or self.has_brick(self.p.gripper.state())):
            return super().go_on(brick, hand, loose)      # by way of put
        at = self._at_plate(brick)
        self.turns.mending = True                         # searching for it takes longer than the other one's patience (2026-12-28); ends with leave
        out = super().go_on(brick, hand)
        self.turns.leave(*at)
        return out

    def survey(self, *a, **kw) -> None:
        self._since = None
        self._enter(self.p.arm.name, None)
        self._return()                                    # if it went home meanwhile: from up there no look can be planned
        for left in (2, 1, 0):
            try:                                          # its straight lines give way too, not only its joint moves: the other arm may be lifting a brick
                with self.turns.guard.can_yield(self.p.arm.name, (True, self.p.arm.name)) if left else nullcontext():
                    super().survey(*a, **kw)
                break
            except InTheWay as e:
                self.p.log(f"  {e}: making way")
                self.make_way()
                self._enter(self.p.arm.name, None)
                self._return()
        self.turns.leave(self.p.arm.name)

    def look_round(self, first: Brick, roughs: list[np.ndarray], spare: list[np.ndarray] = ()) -> list[Loose]:
        """The arm that places the first brick looks at the plate first, the other one at its bricks: at the same time.
        If the plate's place is known (trusting), neither looks at it."""
        if self.trusting:
            self.turn, dist, same = self.one_view(first, roughs)
            loose = self.look_all(roughs, spare, dist if same else None)
            self.turns.leave(self.p.arm.name)             # it has the plate if it had to make way
            return loose
        if not self.turns.doing or self.order[first] == self.turns.doing[0]:
            loose = super().look_round(first, roughs, spare)
            self.turns.leave(self.p.arm.name)             # it has the plate if it had to make way
            return loose
        self.turn, dist, same = self.one_view(first, roughs)
        turn, loose = self.turn, self.look_all(roughs, spare, dist if same else None)
        self.turns.leave(self.p.arm.name)
        if first.layer and not self.felt:                 # it will feel the bricks below: they have to be on first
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
        self.tries: dict[int, int] = {}                   # how often each brick was put right
        self.known: dict[str, str] = {}                   # by place: "empty", also "looked" for on the plate, or "searched": it lies there for good
        self.strays: list[list[float]] = []               # studs (col, row) where bricks lie that can't be picked up
        self.redo: set[int] = set()                       # on the plate, but found wrong when the model was gone over
        self.proven: set[int] = set()                     # seen in their places after they were pressed; not kept on disk: a new run looks for itself
        # name -> grid, plate_z, loose: the bricks for what is still to do, in order; hand: (state, flange pose, brick) or None;
        # used: that brick is no longer among the loose ones; from: where each brick was fetched; spare: seen from above only
        self.arms: dict[str, dict] = {}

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
                               hand=(h[0], np.array(h[1]), h[2]) if h else None, used=a["used"],
                               spare=[Seen(np.array(b[0]), b[1], b[2], tuple(b[3])) for b in a["spare"]])
                arms[n]["from"] = {int(k): Loose(np.array(b[:2]), *b[2:]) for k, b in a["from"].items()}
            self.done, self.arms, self.goal = set(d["done"]), arms, d["goal"]
            self.tries, self.redo = {int(k): v for k, v in d["tries"].items()}, set(d["redo"])
            self.known, self.strays = d.get("known", {}), d.get("strays", [])
            return True
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return False

    def save(self) -> None:
        def flat(b): return [float(b.center[0]), float(b.center[1]), float(b.yaw), float(b.match), b.colour, list(b.studs)]
        with self.lock:
            arms = {}
            for n, a in list(self.arms.items()):
                g, h = a["grid"], a["hand"]
                arms[n] = dict(grid=dict(origin=[float(x) for x in g.origin], yaw=float(g.yaw), studs=int(g.studs),
                                         spread=float(g.spread), size=float(g.size)), plate_z=float(a["plate_z"]),
                               loose=[flat(b) for b in a["loose"]], used=bool(a.get("used")),
                               spare=[[[float(x) for x in b.xy], b.colour, None if b.yaw is None else float(b.yaw), list(b.studs)] for b in a.get("spare", ())],
                               hand=[h[0], np.asarray(h[1]).tolist(), int(h[2])] if h else None)
                arms[n]["from"] = {str(k): flat(b) for k, b in a.get("from", {}).items()}
            new = self.path.with_suffix(".new")
            new.write_text(json.dumps(dict(key=self.key, time=time.time(), done=sorted(self.done), goal=self.goal, tries=self.tries,
                                           redo=sorted(self.redo), known=dict(self.known), strays=list(self.strays), arms=arms)), encoding="utf-8")
            swap(new, self.path)

    def forget(self) -> None:
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------- the run


def numbers(text: str) -> set[int]:
    """'1-19,22' or '1 2 3' (PowerShell makes that of 1,2,3): indices into the design."""
    out = set()
    for x in text.replace(",", " ").split():
        a, _, b = x.partition("-")
        if not a.isdigit() or b and not b.isdigit() or _ and not b or int(a) < 1 or b and int(b) < int(a):
            raise BuildError(f"--on: '{x}' is no brick number; write 1-19 or 1,2,3")
        out |= set(range(int(a) - 1, int(b or a)))
    return out


def load_shared(path) -> tuple[list[Brick], list[str]]:
    """(design in building order, which arm places each brick)."""
    import yaml
    bricks = load_design(path)
    who = [b.get("arm") for b in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["bricks"]]
    if any(w not in ("left", "right") for w in who):
        raise BuildError(f"{path}: every brick needs arm: left or arm: right here")
    return bricks, who


def fetched(notes: "TwoNotes", name: str, mine: list[int]) -> list[Loose | None]:
    """Which loose brick is for which of its bricks. None: that one was fetched already. Too short if there aren't enough."""
    me, out = notes.arms[name], []
    left = list(me["loose"])
    for i, k in enumerate(mine):
        if k in notes.redo or not i and me["hand"] and me["used"]:
            out.append(None)
        elif left:
            out.append(left.pop(0))
        else:
            break
    return out


def up(b: Builder, me: Mapping | None) -> None:
    """Off the table before anything else, wherever a stopped run left the hand."""
    if me:
        b.plate_z = me["plate_z"]
        if me["hand"] and me["hand"][0] != "held":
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
        spares = [b.spot(s) for s in spare if all(np.linalg.norm(x.center - s) > 0.03 for x in loose)]
        notes.arms[name] = {**dict(grid=b.grid, plate_z=b.plate_z, loose=loose, hand=None, used=False, spare=spares), "from": {}}
        notes.save()
        if not b.trusting:
            if not b.felt:
                learned(name, felt=float(b.plate_z))
            learned(name, seen=remembered(b))
        seen = sum(x.match != UNSEEN for x in loose)
        log(f"{name}: " + ("" if b.trusting else "seen the plate and ") + f"{seen} bricks" + (f", {len(loose) - seen} to look at later" if seen < len(loose) else ""))
    me = settle(b, notes)

    def new_grid():
        me.update(grid=b.grid, plate_z=b.plate_z)
        notes.save()
        learned(name, felt=float(b.plate_z))
        learned(name, seen=remembered(b))

    def close_up(loose):
        if loose.match != UNSEEN or not any(x is loose for x in me["loose"]):
            return loose
        i = next(i for i, x in enumerate(me["loose"]) if x is loose)
        me["loose"][i:] = b.see_more(me["loose"][i:])
        me["spare"] = list(b.spares)
        me["from"][mine_now[0]] = me["loose"][i]
        notes.save()
        return me["loose"][i]
    b.new_grid, b.close_up, mine_now = new_grid, close_up, [None]
    for k in mine:
        def note(state, T, k=k):
            if state in ("let go", "astray") and not me["used"]:
                me["loose"].pop(0)                        # that one is used up
                me["used"] = True
            me["hand"] = (state, T, k) if state else None
            if state is None:
                me["used"] = False
                notes.done.add(k)
                notes.redo.discard(k)
            me["spare"] = list(b.spares)
            notes.save()

        def restock(loose, k=k):
            if me["used"]:
                me["loose"].insert(0, loose)
                me["used"] = False
            else:
                me["loose"][0] = loose
            me["from"][k], me["spare"] = loose, list(b.spares)
            notes.redo.discard(k)
            notes.save()
        b.note, b.restock, b.keep, t = note, restock, notes.save, time.perf_counter()
        b.later = lambda: me["loose"][0 if me["used"] else 1:]
        if k in notes.redo and not me["hand"]:
            me["used"] = True
            note("astray", b.over(design[k], b.plate_z + design[k].layer * BRICK + TIP_CLEARANCE)[0])
        if me["hand"] and me["hand"][0] == "astray" and not me["used"]:
            me["hand"] = None                             # its place was empty, and another one was on its way there
        b.source = me["from"].get(k)
        if me["hand"]:
            r = b.go_on(design[k], me["hand"][:2], None if me["used"] else me["loose"][0])
        else:
            me["from"][k], mine_now[0] = me["loose"][0], k
            r = b.place(design[k], me["loose"][0])
        learned(name, learned=b.learned.tolist())
        b.trusting = False                                # it is where it was: a brick has gone on
        (notes.proven.add if design[k] in b.proved else notes.proven.discard)(k)
        log(f"BRICK {k + 1} IS ON ({name}): top {r.height_error * 1000:+.1f} mm, {time.perf_counter() - t:.0f} s ("
            + ", ".join(f"{a} {v:.1f}" for a, v in b.laps.items()) + ")")


def remembered(b: TurnBuilder) -> dict:
    """What this arm saw of the plate, for later runs, with what it depends on. b.above: how the overhead camera saw the plate then."""
    g = b.grid
    return dict(origin=[float(x) for x in g.origin], yaw=float(g.yaw), studs=int(g.studs), spread=float(g.spread), size=float(g.size),
                plate_z=float(b.plate_z), time=time.time(), above=None if b.above is None else [float(x) for x in b.above], key=arm_key(b))


def arm_key(b: Builder) -> list:
    """The calibration, and what is known of its camera's errors: with others, what the arm saw of the plate means something else."""
    c = b.p.cal
    return json.loads(json.dumps([np.round(np.asarray(m, float), 9).tolist() for m in (c.T_base_table, c.T_flange_cam, c.tip, *(b.fix or ()))]))


def recall(b: TurnBuilder, above, path: Path | None = None) -> str | None:
    """Take the plate's place, or at least its height, from an earlier run. What was taken, in words."""
    b.above = above
    try:
        d = json.loads((path or PLATE_FILE).read_text(encoding="utf-8"))["seen"][b.p.arm.name]
        old = time.time() - d["time"]
        if d["key"] != arm_key(b) or old < 0:
            return None
        b.felt, b.plate_z = True, d["plate_z"]            # nothing but a new calibration changes that
        if (above is None or d["above"] is None or abs(above[0] - d["above"][0]) > SAME_PLATE[0]
                or abs(above[1] - d["above"][1]) > SAME_PLATE[1] or old > SAME_PLATE[2]):
            return "the height of the plate's studs"
        b.grid, b.trusting = Grid(np.array(d["origin"]), d["yaw"], d["studs"], d["spread"], d["size"]), True
        return f"the plate's place: it hasn't moved since {time.strftime('%d %b %H:%M', time.localtime(d['time']))}"
    except (OSError, ValueError, KeyError, TypeError):
        return None


def settle(b: TurnBuilder, notes: TwoNotes) -> dict:
    """What the notes say about this arm, into its builder."""
    me = notes.arms[b.p.arm.name]
    b.grid, b.plate_z, b.spares = me["grid"], me["plate_z"], list(me["spare"])
    b.known, b.strays = notes.known, notes.strays         # what one arm found out, both know, and so does the next run
    b.seen = [Seen(x.center, x.colour, x.yaw, x.studs) for x in me["loose"]] + b.spares
    return me


# ----------------------------------------------------------------------------------------- is it what was asked for?

FINE, UNSURE, WRONG = "fine", "unsure", "wrong"


def go_over(b: TurnBuilder, mine: list[int]) -> dict[int, tuple[str, str]]:
    """Look at each of these bricks and feel its height. Number -> (FINE, UNSURE or WRONG, why)."""
    design, out, unseen, beside = b.turns.design, {}, set(), {}
    b.built = [design[i] for i in sorted(b.turns.done)]
    b.rise()
    b.p.gripper.begin(1000)
    for k in mine:
        try:
            at = b.look_on(design[k])
            why = b.other_colour(design[k], at) or b.off(design[k], at)
            if why and b.sure and not b.other_colour(design[k], at) and b.between_studs(design[k], at):
                out[k], beside[k] = (UNSURE, f"the camera thinks {why}, where there are no studs; its height was"), why
            else:
                out[k] = (FINE, "") if not why else (WRONG, why) if b.sure else (UNSURE, f"others of its colour touch it; the camera thinks {why}")
        except (VisionError, LimitError) as e:            # Missing too: a reflection can hide it. Feeling for it settles that
            out[k] = (UNSURE, f"the camera can't tell: {e}")
            if isinstance(e, Missing):
                unseen.add(k)
    for k in mine:
        if out[k][0] == WRONG:
            continue
        try:
            high = b.touch(design[k])
        except Missing:
            out[k] = (WRONG, "there is nothing to feel at its height")
            b.known[place_of(design[k])] = "empty"        # felt once is enough
            continue
        except LimitError as e:
            high = None
            out[k] = (UNSURE, f"{out[k][1]} its height can't be felt: {e}".strip())
        if high is not None and not is_down(high):
            out[k] = (WRONG, f"its top is {high * 1000:+.1f} mm off")
        elif high is None and k in unseen:
            out[k] = (WRONG, "no brick is to be seen there from any side, and there is no room to feel for it")
        elif high is None and k in beside:                # only its height could have shown that the camera is wrong
            out[k] = (WRONG, f"{beside[k]}, and its height can't be felt")
    b.rise()
    return out


def on_top(design: list[Brick], done: set[int]) -> list[int]:
    """The bricks nothing lies on. The others were looked at just before they were covered."""
    return [k for k in sorted(done) if not any(o.layer == design[k].layer + 1 and o.studs() & design[k].studs() for i, o in enumerate(design) if i in done)]


def check_plate(shift: tuple[float, float] | None, built: bool) -> str:
    """Raises if the overhead camera or the plate was moved since the calibration. shift: from urcell.stock."""
    if shift is None:
        if built:                                         # then the plate isn't plain white any more
            return "the overhead camera can't check the plate's place with the model on it"
        raise BuildError("the overhead camera doesn't see the whole plate, so nobody knows whether it or the camera was moved. "
                         "Take off whatever is on it, or say with --on which bricks of this design are; clear the view and the light")
    from .stock import out_of_place
    d, turn = shift
    if out_of_place(shift):
        raise BuildError(f"the plate is {d * 1000:.0f} mm and {math.degrees(turn):.1f} deg from where the calibration has it: the overhead camera "
                         "or the plate was moved. Calibrate again first")
    return f"the plate is where it should be ({d * 1000:.1f} mm, {math.degrees(turn):.1f} deg)"


@contextmanager
def dark(cam, exposure: int = PLATE_EXPOSURE):
    """The overhead camera at a short exposure: left to itself it shows the white plate, and what is on it, as plain white."""
    s = None
    if hasattr(cam, "_pipe"):
        import pyrealsense2 as rs
        s = cam._pipe.get_active_profile().get_device().first_color_sensor()
        s.set_option(rs.option.enable_auto_exposure, 0)
        s.set_option(rs.option.exposure, exposure)
    try:
        for _ in range(8 if s else 0):                    # it takes a few frames to show
            cam.latest()
        yield cam
    finally:
        if s:
            s.set_option(rs.option.enable_auto_exposure, 1)


def plate_place(cam, paper) -> tuple[float, float] | None:
    """Cell.plate_shift from pictures dark enough to tell the white plate from wood under a lamp. At the camera's own exposure that wood
    is as white as the plate: it read 5 to 7 mm for a plate that had not moved (2026-12-28); at 35 and 50 it was 2.4 to 2.8."""
    for _ in range(3):                                    # one round of pictures can miss a plate in full view (2026-12-28); never a guess
        for exposure in (35, 50, 60, 100):
            with dark(cam, exposure):
                shift = paper.plate_shift(cam.frame())
            if shift is not None:
                return shift
        time.sleep(0.5)                                   # its own exposure again
        shift = paper.plate_shift(cam.frame())
        if shift is not None:
            return shift
    return None


def pictures(cam) -> list:
    """The table at the camera's own exposure, then darker: under a lamp a yellow brick melts into the wood in one picture and not
    in the next (2026-12-28: 1, 2 or 3 of 3 seen)."""
    out = [cam.frame()]
    for exposure in (50, 40, 30):
        with dark(cam, exposure):
            out.append(cam.frame())
    return out


def merged(lots: Sequence[list[Seen]]) -> list[Seen]:
    """Every brick seen in any of the pictures, once."""
    out = []
    for s in (s for lot in lots for s in lot):
        if all(np.linalg.norm(s.xy - o.xy) > 0.012 for o in out):
            out.append(s)
    return out


def picture(image, optics, T_table_cam: np.ndarray, b: Builder, design: list[Brick], found: Mapping[int, tuple[str, str]], path: Path) -> None:
    """The overhead picture with every checked brick outlined: green fine, yellow unsure, red wrong."""
    import cv2
    im, T = image.copy(), inverse(T_table_cam)
    for k, (state, _) in found.items():
        d = design[k]
        c, r, z = d.col - 0.5, d.row - 0.5, b.plate_z + (d.layer + 1) * BRICK
        q = np.array([[*b.grid.at(x, y), z] for x, y in ((c, r), (c + d.cols, r), (c + d.cols, r + d.rows), (c, r + d.rows))]) @ T[:3, :3].T + T[:3, 3]
        uv = np.rint(q[:, :2] / q[:, 2:] * [optics.fx, optics.fy] + [optics.cx, optics.cy]).astype(np.int32)
        cv2.polylines(im, [uv], True, {FINE: (0, 200, 0), UNSURE: (0, 220, 255), WRONG: (0, 0, 255)}[state], 1)
        if state != FINE:
            cv2.putText(im, str(k + 1), tuple(int(x) for x in uv[1] + [4, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), im)


def together(jobs: Mapping[str, Callable[[], None]], guard: TwoGuard) -> None:
    """Run every arm's job in its own thread. The first real problem stops them all and is raised here."""
    wrong: list[BaseException] = []

    def run(name, job):
        guard.drive(name)
        try:
            job()
        except BaseException as e:
            if isinstance(e, GaveUp):                     # it is home already, and the other one ends by itself
                wrong.append(e)
                return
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
    if wrong:                                             # a real fault first: after it, not both arms are home
        raise next((e for e in wrong if not isinstance(e, GaveUp)), wrong[0])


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
    return scene.closest(paths)


class Crowded(LimitError):
    """That arm can't fetch its brick there, or wait over it, while the other one does the brick before."""

    def __init__(self, text: str, arm: str, spot):
        super().__init__(text)
        self.arm, self.spot = arm, np.asarray(spot, float)


def plan_together(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]],
                  loose: Mapping[str, list], first: dict | None = None) -> dict[str, float]:
    """check_together, and every loose brick that is in the way at its own turn goes on its arm's list `tight`: that one is fetched only
    once the other arm is off the plate. Until 2026-12-29 one such brick made all of those near the plate wait, 14 of the house's 30."""
    first = {} if first is None else first
    for b in builders.values():
        b.tight = []
    while True:
        try:
            return check_together(builders, scene, design, steps, loose, first=first)
        except Crowded as e:
            builders[e.arm].tight.append(e.spot)


def check_together(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]],
                   loose: Mapping[str, list], gap: float = PLAN_GAP + ROOM, first: dict | None = None) -> dict[str, float]:
    """The other arm must be able to fetch and to stand waiting over its next brick while this one works at the plate, or
    they would wait for each other for ever. steps: (brick, arm) in order; loose: per arm, None for one it already holds.
    Returns the smallest gaps found, m."""
    worst = {"working": np.inf, "going in": np.inf}
    left, spot = {n: list(x) for n, x in loose.items()}, {}
    for k, name in steps:                                 # which loose brick goes where
        spot[k] = left[name].pop(0) if left[name] else None
    first = {} if first is None else first                # the way each brick will be done if nothing comes between
    for k, name in steps:
        if spot[k] is not None and k not in first:
            plans = builders[name].plans(design[k], spot[k])
            if not plans:
                raise LimitError(f"{name} can't take the loose brick meant for brick {k + 1} and set it down")
            first[k] = plans[0]
    def tight(k, name): return any(np.linalg.norm(t - spot[k]) < 0.02 for t in getattr(builders[name], "tight", ()))
    for k, name in steps[:1]:                             # the other arm looks at the plate meanwhile (rehearsal, 2026-12-29: they blocked each other)
        for j in meanwhile(steps, k):
            other = dict(steps)[j]
            if spot[k] is None or spot[j] is None or tight(k, name):
                continue
            g = apart(scene, {name: straight_down(builders[name], first[k].q_grip, HOVER), other: straight_down(builders[other], first[j].q_place, HOVER)})
            if g < gap:
                raise Crowded(f"{name} can't fetch its first brick while {other} looks at the plate: only {g * 1000:.0f} mm apart. "
                              "Move that brick farther from the plate", name, spot[k])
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
            raise Crowded(f"{other} can't fetch its brick at ({x:.0f}, {y:.0f}) cm and wait there while {name} presses brick "
                             f"{k + 1}: only {g * 1000:.0f} mm apart. Move that brick farther from the plate", other, spot[j])
        way = b.p.ws.connect(mine.q_grip, mine.q_place)
        if way is not None:
            legs = np.vstack([line(p, q) for p, q in zip([mine.q_grip, *way], way)])
            g = apart(scene, {name: legs, other: w[:1]})
            worst["going in"] = min(worst["going in"], g)
            if g < gap:
                raise Crowded(f"{name} has no clear way in for brick {k + 1} past {other}, waiting: {g * 1000:.0f} mm", other, spot[j])
    return worst


CLASH = 10.0                 # s it costs when a loose brick can only be fetched once the other arm is off the plate


def meanwhile(steps: list[tuple[int, str]], k: int) -> list[int]:
    """The bricks the other arm does between this arm's last one and brick k: while it fetches and holds brick k. While the very first
    one is fetched the other arm looks at the plate and feels it, where its own first one goes."""
    name, i = dict(steps)[k], [j for j, _ in steps].index(k)
    if i == 0:
        return [j for j, n in steps if n != name][:1]
    out = []
    for j, n in reversed(steps[:i]):
        if n == name:
            break
        out.append(j)
    return out


def pick_bricks(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]], name: str,
                there: list[np.ndarray], work: Mapping[int, np.ndarray]) -> list[int]:
    """rehearse, but of all loose bricks of a kind each step gets one that can be fetched while the other arm does what it does just then,
    and that is carried in quickly. Indices into there. work: see Turns."""
    from scipy.optimize import linear_sum_assignment
    b, mine, seen = builders[name], [k for k, n in steps if n == name], builders[name].seen
    other, cost = next(n for n in builders if n != name), np.full((len(mine), len(there)), 1e4)
    near = {k: np.vstack(x) if (x := [work[j] for j in meanwhile(steps, k) if j in work]) else None for k in mine}
    try:
        for i, t in enumerate(there):
            s = b.spot(t)
            b.seen = [s]                                  # by itself; rehearse looks at its neighbours, and makes the real plans
            try:
                down = [straight_down(b, q, HOVER) for q in hovers(b, t, TIP_CLEARANCE) if q is not None]
            except LimitError:
                down = []
            finally:
                b.seen = seen
            for a, k in enumerate(mine):
                if not down or not fits(design[k], s) or k not in work:
                    continue
                far, d = min(((float(np.abs(work[k] - d[0]).max(1).min()), d) for d in down), key=lambda x: x[0])
                clash = near[k] is not None and apart(scene, {name: d, other: near[k]}) < PLAN_GAP + ROOM
                cost[a, i] = CLASH * clash + far + 1e-3 * i
    finally:
        b.seen = seen
    rows, cols = linear_sum_assignment(cost)
    first = [int(c) for _, c in sorted(zip(rows, cols))]
    order = first + [i for i in range(len(there)) if i not in first]
    return [order[i] for i in rehearse(b, [design[k] for k in mine], [there[i] for i in order])]


def on_the_plate(builders: Mapping[str, Builder], design: list[Brick], steps: list[tuple[int, str]]) -> dict[int, np.ndarray]:
    """Turns.work."""
    out = {}
    for k, n in steps:
        ways = []
        for q in over_plate(builders[n], design[k], design[:k]):
            try:
                ways.append(straight_down(builders[n], q, HOVER))
            except LimitError:
                pass
        if ways:
            out[k] = np.vstack(ways)
    return out


def ways_out(builders: Mapping[str, Builder], steps: list[tuple[int, str]], first: Mapping[int, object]) -> dict[int, np.ndarray]:
    """Turns.exits, from the plans check_together made."""
    out = {}
    for i, (k, n) in enumerate(steps):
        j = next((j for j, o in steps[i + 1:] if o == n), None)
        if k in first and j in first and (way := builders[n].p.ws.connect(first[k].q_place, first[j].q_grip)):
            out[k] = np.vstack([line(p, q) for p, q in zip([first[k].q_place, *way], way)])
    return out


def waiting_places(b: Builder, left: bool) -> list[np.ndarray]:
    """TurnBuilder.parks: joints with the hand level beside the plate, on its own side, turned every way."""
    from .autocal import inverse_kinematics
    out, ws = [], b.p.ws
    for beyond in np.arange(OVER + 0.015, 0.27, 0.045):
        for row in (-6, 4, 15.5, 27, 37):
            at = b.plate.at(PLATE_STUDS - 0.5 + beyond / PITCH if left else -0.5 - beyond / PITCH, row)
            for yaw in (b.plate.yaw, b.plate.yaw + math.pi / 2):
                for T in grasp_flange(b.p.cal, BrickPose(at, yaw, 0.032, 0.016, None), flange_pose(ws.start), HOVER + 0.04):
                    q = inverse_kinematics(T, ws.start)
                    if q is not None and ws.problem(q, q) is None:
                        out.append(q)
    return out


def out_of_the_way(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]],
                   name: str, spot, gap: float = PLAN_GAP + ROOM) -> bool:
    """Can this arm fetch a brick there while the other one works anywhere it will on the plate?"""
    room = clearance(builders, scene, design, steps, name, spot)
    return room is not None and room >= gap


def clearance(builders: Mapping[str, Builder], scene: Scene, design: list[Brick], steps: list[tuple[int, str]], name: str, spot,
              work: Mapping[int, np.ndarray] | None = None) -> float | None:
    """The gap while this arm fetches a brick there and the other one is at its worst place for that; None: out of reach.
    work: Turns.work, if that was worked out already."""
    b = builders[name]
    try:
        here = [straight_down(b, q, HOVER) for q in hovers(b, spot, TIP_CLEARANCE) if q is not None]
        there = [work[k] for k, n in steps if n != name and k in work] if work else at_the_plate(
            builders[next(n for n in builders if n != name)], design, [k for k, n in steps if n != name])
    except LimitError:
        return None
    other = next(n for n in builders if n != name)
    return None if not here else apart(scene, {name: np.vstack(here), other: np.vstack(there)}) if there else np.inf


def at_the_plate(b: Builder, design: list[Brick], ks: list[int]) -> list[np.ndarray]:
    """Straight down to each of those bricks' places, every way that arm can. The same for every loose brick of the other one, so worked
    out once: for the house's 37 loose bricks that was half of the planning at the start (2026-12-29)."""
    key = (tuple(design), tuple(ks), b.plate_z, *b.plate.origin, b.plate.yaw)
    if getattr(b, "_at_the_plate", (None,))[0] != key:
        b._at_the_plate = key, [straight_down(b, q, HOVER) for k in ks for q in over_plate(b, design[k], design[:k])]
    return b._at_the_plate[1]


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
    """A camera that only runs while pictures are wanted: two of them streaming all along would load the computer.
    ahead() starts it without waiting: that takes 2 to 3 s, and there is planning or travelling to do meanwhile."""

    def __init__(self, serial: str):
        self.serial, self.cam, self._coming, self._lock = serial, None, None, threading.Lock()

    def ahead(self) -> None:
        with self._lock:
            if self.cam is None and self._coming is None:
                self._coming = Future()
                threading.Thread(target=self._open, args=(self._coming,), daemon=True).start()

    def _open(self, coming: Future) -> None:
        from .vision import Camera
        try:
            coming.set_result(Camera(self.serial))        # ready once made: it lets the exposure settle itself
        except BaseException as e:
            coming.set_exception(e)

    def ready(self):
        """The camera itself, running."""
        if self.cam is None:
            self.ahead()
            coming = self._coming
            try:
                self.cam = coming.result()
            finally:
                self._coming = None                       # after an error the next one tries again
        return self.cam

    def frame(self):
        return self.ready().frame()

    def close(self) -> None:
        coming, self._coming = self._coming, None
        if coming is not None and self.cam is None:
            try:
                self.cam = coming.result(10)
            except Exception:                             # it never came up
                pass
        cam, self.cam = self.cam, None
        if cam is not None:
            cam.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def watch_over(paper, design: list[Brick], serial: str, state: Callable[[], dict], log: Callable, camera) -> Checker:
    """The overhead camera on the plate, in a process of its own; inside this one with a stand-in for the camera, which no other process has."""
    b, back = paper.builders["left"], inverse(paper.T["left"])
    x, y = (back @ np.r_[b.plate.origin, 0, 1])[:2]
    set_up = dict(camera=serial, T=paper.T_bench_cam.tolist(), grid=[float(x), float(y), float(b.plate.yaw + math.atan2(back[1, 0], back[0, 0]))],
                  top=float(b.plate_z), design=[(d.col, d.row, d.layer, d.cols, d.rows, d.colour) for d in design])
    return Checker(set_up, state, log, None if getattr(camera, "__module__", "") == "urcell.vision" else (camera, dark))


def travel(cfg, b: Builder, goal: np.ndarray, speed: float) -> None:
    """To a saved pose from anywhere, within the wide limits `ur go home` uses; the guard keeps it off the other arm."""
    from .autocal import AutoViews, Workspace, bench_frame, zones_for
    arm, cal = b.p.arm, b.p.cal
    q = arm.joints()
    if np.abs(q - goal).max() < math.radians(0.5):
        return
    pole = (inverse(bench_frame(cal.T_base_board)) @ cal.overhead["T_base_cam"])[:2, 3]
    crossing = getattr(arm.guard, "crossing", None)       # with two arms: does that path come too near the other one, as it is now?
    # First a way that is clear of the other arm too: any other one may have to wait for it, while it waits for this one (2026-12-28:
    # the only detour tried passed it at 42 mm, both waited, and a good build ended). Without one: as before, and wait.
    for clearance, clear in ((0.12, True), (0.05, True), (0.12, False), (0.05, False)) if crossing else ((0.12, False), (0.05, False)):
        ws = Workspace(cal.T_flange_cam, cal.T_base_board,
                       zones_for(cal.T_base_board, pole, pole_radius=0.10, ceiling=1.40, clearance=clearance),
                       goal, cfg.arm(arm.name).tool_length, np.radians([400] * 6), np.radians(300))
        ws.own = (lambda path: b.tower(path) or crossing(arm.name, path)) if clear else b.tower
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
    ap.add_argument("--on", default="", metavar="1-19,22", help="these bricks of the design are already on the plate")
    ap.add_argument("--look", action="store_true", help="forget what an earlier run saw")
    ap.add_argument("--survey", action="store_true", help="look at the plate and feel it afresh, even if it hasn't moved since the last build")
    ap.add_argument("--plan-only", action="store_true", help="find the bricks and check everything; no motion")
    ap.add_argument("--looks-only", type=int, default=0, metavar="N", help="only look at every loose brick close up, N times, one arm at "
                    "a time, and go home; nothing is touched")
    ap.add_argument("--speed", type=float, default=0.8, help="joint speed, rad/s")
    ap.add_argument("--checker", choices=["on", "off"], default="on", help="on: bricks proven by force and height are checked in passing by the "
                    "next arm and by the overhead camera; off: the arm that pressed a brick stops and looks at it, every time")
    ap.add_argument("-y", "--yes", action="store_true")
    a = ap.parse_args(argv)
    from . import keep_going
    try:
        code = run(a)
    except KeyboardInterrupt:
        code = 130
    except GaveUp as e:                                   # both arms are home and nothing is wrong with them
        print(f"error: {e}", file=sys.stderr)
        code = 1 if GENERAL in str(e) or ASK in str(e) else keep_going.GAVE_UP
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
    cfg, names = load_config(), ["left", "right"]
    design, who = load_shared(a.design)
    cals, poses = {n: Calibration.load(n) for n in names}, PoseStore(REAL_FILE)
    for n in names:
        if cals[n].tip is None or not cals[n].overhead:
            raise ArmError(f"{n} isn't fully calibrated. Run: ur calibrate {n}")
    if not a.plan_only and not keep_going.is_worker():
        if not _confirm(f"{a.only or 'both arms, moving at once,'} will {'look at every loose brick' if a.looks_only else 'press bricks onto the plate'}, and go on a few seconds after a "
                        "broken link. Area clear, hand on the e-stop?", a.yes):
            return 1
        args = [a.design, "--bricks", str(a.bricks), "--speed", str(a.speed), "--checker", a.checker, "-y"] + ["--look"] * a.look + ["--survey"] * a.survey
        args += (["--only", a.only] if a.only else []) + (["--on", a.on] if a.on else [])
        args += ["--looks-only", str(a.looks_only)] if a.looks_only else []           # without this the worker would build
        return keep_going.run([sys.executable, "-u", "-m", "urcell.build_two", *args], [cfg.arm(n).host(False) for n in names])
    if keep_going.is_worker():
        keep_going.watch_links()
    notes, again = TwoNotes(cals, design), keep_going.started_again()
    if again:                                             # what the first try saw and did counts, whatever it was told
        if not notes.load() or notes.goal is None:        # finished, or lost: never build a second one unasked
            raise ArmError("there is nothing to go on with; not starting a new build by itself")
    elif a.look or a.on or not notes.load():
        notes = TwoNotes(cals, design)
        notes.done = numbers(a.on)
        if max(notes.done, default=0) >= len(design):
            raise BuildError(f"--on: this design has only {len(design)} bricks")
    if not a.plan_only:
        print(experience.run_line(a.design, a.speed, bool(a.looks_only)), flush=True)
    if notes.done:
        print("already on: " + ", ".join(str(k + 1) for k in sorted(notes.done)), flush=True)
    steps = [(k, who[k]) for k in range(len(design)) if k not in notes.done and a.only in (None, who[k])][:a.bricks]
    if again:
        steps = [(k, who[k]) for k in notes.goal if k not in notes.done]
    elif not a.plan_only:
        notes.goal = [k for k, _ in steps]
        notes.save()
    if not again or keep_going.tries_anew():
        notes.tries = {}                                  # somebody looked at it and started anew, or it does so by itself, once
    if not steps and not again and (a.plan_only or not notes.arms):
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
        ceiling = st.enter_context(OnDemand(cals["left"].overhead["camera"]))
        if not again:
            ceiling.ahead()                               # while the arms are being connected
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
            p = TurnPicker(arm, st.enter_context(OnDemand(cals[n].camera)), grip, cals[n], _tcp_offset(arm), lambda s: True,
                       workspace=_pick_workspace(cals[n], starts[n]), joint_speed=a.speed, log=lambda s, n=n: log(f"{n}: {s}"))
            p.ws.own = scene.alone(n)
            b = builders[n] = TurnBuilder(p, plate, z, learned_offset(n))
            b.order, b.mends, b.fix = {d: k for k, d in enumerate(design)}, MENDS, look_fix(cals[n])
            b.as_needed = not a.looks_only
            p.make_way, p.at_plate = b.make_way, lambda b=b, n=n: b.turns.plate == n
        middle = (inverse(T_table_bench(cals["left"])) @ np.r_[builders["left"].plate.at(15.5, 15.5), 0, 1])[:2]

        def over(n: str) -> bool:
            tip = (scene.bases[n] @ flange_pose(guard.heading(n)) @ np.r_[cals[n].tip, 1])[:2]       # on its way off is as good as off
            return bool(np.abs(tip - middle).max() < PLATE_STUDS / 2 * PITCH + OVER)
        turns = Turns(design, set(notes.done), [k for k, _ in steps], guard, over, names, notes.tries)
        turns.whose = dict(enumerate(who))
        for b in builders.values():
            b.turns, b.built = turns, [design[k] for k in sorted(notes.done)]
        if not a.plan_only:
            for n in active:
                check_hand(builders[n], notes)
        unknown = [n for n in active if n not in notes.arms or len(fetched(notes, n, mine[n])) < len(mine[n])]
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
        from .stock import Cell
        if not a.plan_only:
            for n in unknown:
                builders[n].p.camera.ahead()
        paper, roughs, spare, close, above, warnings, first, checker = Cell(), {}, {}, {}, [None], [], {}, None
        busy = turns.work = on_the_plate(builders, design, steps) if len(active) > 1 else {}

        def from_overhead(warn: bool = False) -> list[Seen]:
            """Loose bricks of the design's kinds on the table, bench frame. Only if the camera and the plate are in their places."""
            with checker.rest() if checker else nullcontext():
                try:
                    cam = ceiling.ready()                 # it has let its exposure settle
                    images = pictures(cam)
                    shift = next((x for i in images[1:] if (x := paper.plate_shift(i)) is not None), None)
                    if shift is None and len(notes.done) < 2:  # with a model on it no picture will do
                        shift = plate_place(cam, paper)
                finally:
                    ceiling.close()
            log(check_plate(shift, len(notes.done) > 1))  # one small brick doesn't show on the white plate
            above[0] = shift
            at = {n: cell[n].joints() if n == guard.me or guard.me is None else guard.look(n)[0] for n in names}
            look, sizes = paper.look(images[0].shape, at), {d.size for d in design}
            find = lambda i, colours, sizes: coloured_bricks(i, paper.optics, paper.T_bench_cam, colours, sizes, look)
            if not warn:                                  # the arms may be moving: one after the other
                there = merged([find(i, {d.colour for d in design}, sizes) for i in images])
            else:
                with ThreadPoolExecutor(4) as pool:
                    there = merged(list(pool.map(lambda i: find(i, {d.colour for d in design}, sizes), images)))

                def missed():
                    every = merged([there, find(images[0], (None,), ((4, 2), (2, 2)))])       # the picture the rest is judged by
                    for x in paper.left_over(images[0], every, at):
                        if x["colour"]:
                            log(f"MISSED? something {x['colour']} at ({x['xy'][0] * 100:.0f}, {x['xy'][1] * 100:.0f}) cm: {x['why']}")
                warnings.append(threading.Thread(target=missed, daemon=True))
                warnings[0].start()                       # nothing waits for it but the arms' first move
            return [s for s in there if -0.66 < s.xy[0] < 1.13 and -0.54 < s.xy[1] < 0.08]                # on the table
        if not unknown and not again and not a.plan_only and all(np.abs(cell[n].joints() - homes[n]).max() < math.radians(2) for n in names):
            from_overhead()                               # only for its check of the plate
        if unknown:
            seen = from_overhead(warn=True)
            if not a.survey:
                for n in unknown:
                    if what := recall(builders[n], above[0]):
                        log(f"{n}: known from an earlier build: {what}")
            for n in unknown:
                builders[n].above = above[0]
            for n in names:
                T = T_table_bench(cals[n])
                builders[n].seen = [s._replace(xy=(T @ np.r_[s.xy, 0, 1])[:2], yaw=s.yaw + math.atan2(T[1, 0], T[0, 0])) for s in seen]
            for n, spots in share_out([s.xy for s in seen], middle, {n: len(mine[n]) for n in unknown}).items():
                b, there = builders[n], [(T_table_bench(cals[n]) @ np.r_[s, 0, 1])[:2] for s in spots]
                if len(active) > 1:
                    room = {i: clearance(builders, scene, design, steps, n, t, busy) for i, t in enumerate(there)}
                    # those it can fetch at any time first, then the ones close to the plate, the least close first
                    fine = sorted((i for i, g in room.items() if g is not None), key=lambda i: -min(room[i], PLAN_GAP + ROOM))
                    close[n] = [there[i] for i in fine if room[i] < PLAN_GAP + ROOM]           # in the way of some brick of the other arm's, not of all
                    if len(fine) < len(mine[n]):
                        good = ", ".join(f"({x * 100:.0f}, {y * 100:.0f})" for x, y in BRICK_SPOTS[n][:len(mine[n])])
                        bad = ", ".join(f"({s[0] * 100:.0f}, {s[1] * 100:.0f})" for i, s in enumerate(spots) if i not in fine)
                        raise ArmError(f"{n} needs {len(mine[n])} loose bricks within reach, and has {len(fine)}. "
                                       f"Out of reach, cm: {bad}. Good places: {good}")
                    spots, there = [spots[i] for i in fine], [there[i] for i in fine]
                b.p.flange = lambda q=starts[n]: flange_pose(q)                             # as if it stood at its start
                try:
                    pick = pick_bricks(builders, scene, design, steps, n, there, busy) if busy else rehearse(b, [design[k] for k in mine[n]], there)
                    roughs[n], spare[n] = [there[i] for i in pick], [t for i, t in enumerate(there) if i not in pick]
                    turn, dist, same = b.one_view(design[mine[n][0]], roughs[n])
                finally:
                    del b.p.flange
                log(f"{n}: its bricks at " + ", ".join(f"({spots[i][0] * 100:.0f}, {spots[i][1] * 100:.0f}) {b.colour_at(there[i]) or ''}".rstrip() for i in pick) + " cm, all in reach, "
                    + ("seen from one camera angle" if same else "seen from several camera angles"))
        def from_above(n: str) -> list[Seen]:
            """What lies on the table and is on nobody's list, in this arm's frame. The plate is for the wrist cameras."""
            out, there = [], [s for s in from_overhead() if np.abs(s.xy - middle).max() > PLATE_STUDS / 2 * PITCH + 0.01]
            known = [(inverse(T_table_bench(cals[m])) @ np.r_[x.xy, 0, 1])[:2] for m, x in ((m, x) for m, b in builders.items() for x in b.seen)]
            for s in there:
                if all(np.linalg.norm(s.xy - k) > 0.015 for k in known):
                    for m, b in builders.items():
                        T = T_table_bench(cals[m])
                        mine = s._replace(xy=(T @ np.r_[s.xy, 0, 1])[:2], yaw=s.yaw + math.atan2(T[1, 0], T[0, 0]))
                        if m == n:
                            out.append(mine)
                        else:
                            b.seen = [*b.seen, mine]      # the other arm keeps its fingers off it too
            return out
        for n, b in builders.items():
            b.from_above = lambda n=n: from_above(n)
            b.home = lambda n=n: travel(cfg, builders[n], homes[n], a.speed)
            b.back = lambda n=n: travel(cfg, builders[n], starts[n], a.speed)
        for n, b in builders.items():                     # for putting things right
            b.anew = 0 if again else 1
            b.close = [] if len(active) == 1 else close[n] if n in unknown else None
        if len(active) > 1:
            loose = {n: roughs[n] if n in roughs else [x and x.center for x in fetched(notes, n, mine[n])] for n in active}
            for n in active:
                b = builders[n]
                if n not in roughs:
                    b.seen = [Seen(x.center, x.colour, x.yaw, x.studs) for x in notes.arms[n]["loose"]]
            room = plan_together(builders, scene, design, steps, loose, first)
            if any(builders[n].tight for n in active):
                log("close to the plate, fetched only while the other arm is away: " + ", ".join(f"{len(builders[n].tight)} by the {n} arm" for n in active))
            turns.exits = ways_out(builders, steps, first)
            for n in active:
                builders[n].parks = waiting_places(builders[n], n == "left")
            if np.isfinite(room["working"]):
                log(f"on paper the arms stay {room['working'] * 1000:.0f} mm apart while one presses and one waits, "
                    f"{room['going in'] * 1000:.0f} mm on the way in")
        for t in warnings:                                # nothing heavy may run while an arm moves
            t.join()
        if a.plan_only:
            return 0
        keep = threading.Lock()

        def learned(n: str, **what) -> None:
            with keep:                                    # one file for both arms
                for k, v in what.items():
                    old = json.loads(PLATE_FILE.read_text(encoding="utf-8")).get(k, {})
                    save_plate(**{k: {**old, n: v}})
        t0, glanced = time.monotonic(), {}

        def last_look(n: str) -> None:
            """The arm that puts the last brick on is over the model anyway: a picture or two show whether all that can be seen is as it was put
            there. It took 57 s to go home, come back, look at 2 bricks and feel them (2026-12-28)."""
            b = builders[n]
            with keep:                                    # only one of them
                if set(b.turns.doing) - b.turns.done or b.turns.looked_over:
                    return
                b.turns.looked_over = True
            ks = on_top(design, b.turns.done)
            b.turns.enter(n, None, b.alive)
            try:
                b.rise()
                glanced.update(b.overlook(ks))
            except (VisionError, LimitError) as e:        # then it is gone over the long way
                b.p.log(f"  {e}")
            b.turns.leave(n)

        def job(n: str, todo: list[int]) -> None:
            b, q = builders[n], cell[n].joints()
            if n in unknown or b.p.ws.problem(q, q):
                if n in notes.arms and (notes.arms[n].get("hand") or todo[0] in notes.redo):
                    b._at_plate(design[todo[0]])          # its start is over the plate: wait for its turn at home, not there
                travel(cfg, b, starts[n], a.speed)
            work(b, todo, roughs.pop(n, None), notes, learned, log, spare.get(n, ()))
            last_look(n)
            if set(b.turns.doing) <= b.turns.done:
                if checker:
                    checker.close()                       # it has the camera
                ceiling.ahead()                           # for the picture at the end, while this arm goes home
            b.p.camera.close()
            travel(cfg, b, homes[n], a.speed)

        if a.looks_only:
            missed = 0
            for turn in range(1, a.looks_only + 1):
                for n in active:
                    def gaze(n=n):
                        nonlocal missed
                        b, spots = builders[n], [*roughs[n], *spare[n]]
                        b.keep_all, good = True, 0
                        travel(cfg, b, starts[n], a.speed)
                        dist = None
                        for t in spots:
                            try:
                                at = b.look_at(t, dist)
                                good += 1
                                log(f"{n}: {at.colour} {at.studs[1]}x{at.studs[0]} seen, {np.linalg.norm(at.center - t) * 1000:.1f} mm from where it was seen from above")
                            except (VisionError, LimitError, BuildError) as e:
                                missed += 1
                                log(f"{n}: MISSED the {b.colour_at(t)} one at {np.round(t * 1000)} mm: {e}")
                        b.p.camera.close()
                        travel(cfg, b, homes[n], a.speed)
                        log(f"look {turn}, {n}: {good} of {len(spots)} bricks seen close up")
                    together({n: gaze}, guard)
            log("EVERY BRICK WAS SEEN" if not missed else f"{missed} looks failed")
            return 0 if not missed else 1

        def begin(todo: list[int]) -> None:
            fresh = Turns(design, set(notes.done), todo, guard, over, names, notes.tries).share(turns)
            for b in builders.values():
                b.turns = fresh

        def inspect() -> dict[int, tuple[str, str]]:
            there, tours = on_top(design, notes.done), {}
            found = {k: (FINE, "") for k in there if glanced.get(k)}
            for n in names:
                its = [k for k in there if who[k] == n and n in notes.arms and k not in found
                       and not (glanced and k not in glanced and k in notes.proven)]
                if not its:
                    continue

                def tour(n=n, its=its):
                    b = builders[n]
                    settle(b, notes)
                    b._at_plate(design[its[0]])
                    travel(cfg, b, starts[n], a.speed)
                    found.update(go_over(b, its))
                    b.turns.leave(n)                      # the other one may come as soon as this hand is off the plate
                    b.p.camera.close()
                    travel(cfg, b, homes[n], a.speed)
                tours[n] = tour
            if tours:
                together(tours, guard)
            return found
        def now() -> dict:
            t = builders["left"].turns
            return dict(done=set(t.done), coming=[k for k in t.doing if k not in t.done][:2], busy=t.mending, strays=list(notes.strays),
                        joints={n: guard.look(n)[0] for n in names})
        if a.checker == "on":
            ceiling.close()                               # one program at a time can have it
            from .vision import Camera
            checker = st.enter_context(watch_over(paper, design, cals["left"].overhead["camera"], now, log, Camera))
            checker.unseen |= set(on_top(design, notes.done))        # a person may have put one right since
            for b in builders.values():
                b.checker = checker
        try:
            together({n: (lambda n=n: job(n, mine[n])) for n in active}, guard)
            if checker:                                   # the final check needs the camera; what it finds is put right with a look at each
                checker.close()
            log(f"{len(notes.done)} of {len(design)} bricks are on, {time.monotonic() - t0:.0f} s")
            unknown.clear()
            stamp = time.strftime("%Y%m%d-%H%M%S")
            for turn in range(1, ROUNDS + 1):
                begin([])
                found, quick = inspect(), sum(glanced.values())
                bad = [k for k in sorted(found) if found[k][0] == WRONG]
                log(f"check {turn}: {len(found)} bricks looked at{' and felt' if len(found) > quick else ''}, {len(bad)} wrong; {len(notes.done) - len(found)} lie under others"
                    + (" or were seen in place when they were pressed" if quick else ""))
                for k, (state, why) in sorted(found.items()):
                    if state != FINE:
                        log(f"  brick {k + 1} ({design[k].colour or 'any colour'}, {who[k]}): {state}, {why}")
                o = cals["left"].overhead
                eye = next((b for b in builders.values() if b.grid is not None and b.p.arm.name == "left"), None)
                if eye is not None:
                    with ceiling:
                        cam = ceiling.ready()
                        log("  " + check_plate(paper.plate_shift(cam.frame()), True))
                        with dark(cam):
                            image = cam.frame()
                        shot = PICTURES / f"check-{stamp}-{turn}.png"
                        picture(image, o["optics"], inverse(cals["left"].T_base_table) @ o["T_base_cam"], eye, design, found, shot)
                        log(f"  picture: {shot}")
                if not bad:
                    unsure = sum(state == UNSURE for state, _ in found.values())
                    log("THE MODEL MATCHES THE DESIGN" + (f", except that {unsure} bricks couldn't be judged fully" if unsure else ""))
                    break
                if turn == ROUNDS:
                    notes.redo |= set(bad)                # so that the notes are kept, and tell what is wrong
                    notes.done -= set(bad)
                    notes.goal = sorted({*(notes.goal or []), *bad})
                    raise GaveUp(f"still wrong after going over the model {ROUNDS} times: bricks " + ", ".join(str(k + 1) for k in bad))
                notes.redo |= set(bad)
                notes.done -= set(bad)
                notes.goal = sorted({*(notes.goal or []), *bad})
                notes.save()
                glanced.clear()                           # what was seen before a repair doesn't count after it
                begin(bad)
                together({n: (lambda n=n, x=x: job(n, x)) for n in names if (x := [k for k in bad if who[k] == n])}, guard)
        except GaveUp as e:
            raise GaveUp(f"{e}. Both arms are home") from None        # what to do then, the keeper says: it may start again by itself
        finally:
            log(f"{len(notes.done)} of {len(design)} bricks are on, {time.monotonic() - t0:.0f} s in all")
        notes.forget() if len(notes.done) == len(design) else notes.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
