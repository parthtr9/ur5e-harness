"""Checks what is built while the arms go on, so that no arm has to stop and look at what it just pressed on.

What proves a brick is the force and the height felt under the fingertips (build_two: proven). What those can't tell is a brick that went all
the way down on the wrong studs, or something lying on the plate. Two pairs of eyes watch for that:
  near      the next arm stops 10 cm over its place anyway, brick in hand. There its wrist camera has the bricks put on just before in view:
            one picture, judged while the hand goes down and feels for the studs (near_look)
  above     the overhead camera, all the time (Eye). From 1.4 m a pixel is 2.2 mm, a stud 3.7 pixels; on the white plate the outline of the
            finished house was within half a pixel of the design's in all three real pictures of 2026-12-28. It sees anything that lies on
            the plate, but misses most bricks that stand one stud off on a wall: the wall below hides the difference
Neither judges alone: they raise a doubt, and the arm that is there looks properly before its brick goes on (build_two: look_into).

It runs in a process of its own at low priority, one small part of one picture every PERIOD: heavy computing beside the arms' links has cost
one before. The arms' joints are sent along, so that arms are never mistaken for bricks. Without news from it the arms look for themselves.
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

import cv2
import numpy as np

from .config import REPO_ROOT
from .studs import BRICK, PITCH
from .vision import Optics, VisionError

LOOKS = REPO_ROOT / "logs" / "looks"
PERIOD = 0.5                 # s between pictures
JOINTS = 0.1                 # s between two times it is told where the arms are
AGREE = 2                    # pictures in a row that have to say the same
QUIET = 6.0                  # s without a word from it: it isn't running
COLOURED = 60                # saturation, the plate itself taken as white: above it is no plate; bricks have 100 and more, their smeared edges less
WHITE = 300                  # pixels of bare plate it takes to tell what white looks like
LEAST = 10                   # pixels; a 2x2 one stud beside its place shows about 18, a 2x4 35 to 50
MOST = 220                   # a brick lying flat has 108. More is a sleeve or a hand
ARM = 6                      # pixels round an arm that are the arm: a brick in the jaws
STILL, MOVING = 40, 60       # and that aren't judged, beside an arm that stands and one that moves: a cable hangs loose, and the picture and the
                             # joints are never of quite the same moment
MOVED = 0.01                 # rad between two times: it moves
EMPTY = 2                    # looks for something from above that found nothing: from then on the view from above counts for nothing
KEEP = 12                    # pictures of what it took for a doubt, at most
EDGE = 24                    # pixels of the picture round the plate


class Doubt(NamedTuple):
    kind: str                # "beside" and "stray" from above, "near" from a wrist camera
    brick: int               # its number in the design; -1 for a stray
    at: tuple[float, float]  # plate columns and rows: where it seems to be
    pixels: int


class Eye:
    """Compares one picture with the design. at(col, row, z) -> bench xyz; z over the plate's stud tops."""

    def __init__(self, optics, T_bench_cam: np.ndarray, grid: Sequence[float], top: float, design: Sequence[Sequence], scene=None):
        """grid: x, y (bench, m) of stud (0, 0) and the plate's yaw; design: (col, row, layer, cols, rows, colour) of every brick."""
        self.optics, self.T, self.grid, self.top, self.scene = optics, np.asarray(T_bench_cam, float), tuple(grid), top, scene
        self.design = [tuple(d) for d in design]
        q = self.pixels([(c, r, 0.0) for c, r in ((-0.2, -0.2), (31.2, -0.2), (31.2, 31.2), (-0.2, 31.2))])
        self.x, self.y = np.maximum(np.floor(q.min(0)) - EDGE, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(q.max(0)) + EDGE, [optics.width, optics.height]).astype(int)
        self.shape = (int(y1 - self.y), int(x1 - self.x))
        self.plate = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(self.plate, np.rint(q - [self.x, self.y]).astype(np.int32), 1)
        self._hulls: dict = {}
        self._built: tuple = (None, None, None)

    def pixels(self, points) -> np.ndarray:
        from .stock import pixels
        x0, y0, yaw = self.grid
        c, s = math.cos(yaw), math.sin(yaw)
        return pixels(self.optics, self.T, [(x0 + PITCH * (c * a - s * b), y0 + PITCH * (s * a + c * b), self.top + z) for a, b, z in points])

    def cover(self, col, row, layer, cols, rows, *_) -> np.ndarray:
        """0 to 1: how much of each pixel a brick there hides, its sides included."""
        key = (col, row, layer, cols, rows)
        if key not in self._hulls:
            big = 4
            q = self.pixels([(x, y, z) for z in (layer * BRICK, (layer + 1) * BRICK) for x in (col - 0.5, col + cols - 0.5) for y in (row - 0.5, row + rows - 0.5)])
            m = np.zeros((self.shape[0] * big, self.shape[1] * big), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.rint((q - [self.x, self.y] + 0.5) * big).astype(np.int32)), 255)
            self._hulls[key] = cv2.resize(m, self.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        return self._hulls[key]

    def built(self, done: frozenset) -> tuple[np.ndarray, np.ndarray]:
        """(how much of each pixel the model hides, the number of the brick seen there or -1)."""
        if self._built[0] != done:
            whole, which = np.zeros(self.shape, np.float32), np.full(self.shape, -1)
            for k in sorted(done, key=lambda k: self.design[k][2]):
                m = self.cover(*self.design[k])
                whole = np.maximum(whole, m)
                which[m > 0.5] = k
            self._built = (done, whole, which)
        return self._built[1:]

    def arms(self, joints: Iterable[Mapping[str, Sequence[float]]]) -> np.ndarray:
        """Where an arm may hide the plate, at any of these times."""
        from .collision import RADII
        out = np.zeros(self.shape, np.uint8)
        for q in joints if self.scene is not None else ():
            for name, j in q.items():
                parts = self.scene.parts(name, np.asarray(j, float))[0]
                p = (parts[:, 0, None] + (parts[:, 1] - parts[:, 0])[:, None] * np.linspace(0, 1, 9)[None, :, None]).reshape(-1, 3)
                d = (p - self.T[:3, 3]) @ self.T[:3, 2]
                r = np.repeat(RADII[:len(parts)], 9) / np.maximum(d, 0.05) * self.optics.fx + ARM
                uv = (p - self.T[:3, 3]) @ self.T[:3, :3]              # without the lens: a pixel or two, which ARM covers
                uv = uv[:, :2] / np.maximum(uv[:, 2:], 0.05) * [self.optics.fx, self.optics.fy] + [self.optics.cx - self.x, self.optics.cy - self.y]
                for (u, v), k, far in zip(uv, r, d):
                    if far > 0.05 and -k < u < self.shape[1] + k and -k < v < self.shape[0] + k:
                        cv2.circle(out, (int(round(u)), int(round(v))), int(math.ceil(k)), 1, -1)
        return out > 0

    def judge(self, image: np.ndarray, done: Iterable[int], coming: Iterable[int] = (), joints: Iterable[Mapping] = (),
              strays: Iterable[Sequence[float]] = ()) -> tuple[list[Doubt], set[int]]:
        """(what doesn't look as designed, the bricks that were in clear view). coming: may be on already, or not."""
        done = frozenset(done)
        whole, which = self.built(done)
        im = image[self.y:self.y + self.shape[0], self.x:self.x + self.shape[1]]
        arms = self.arms(joints := list(joints))
        if arms.any():
            q = [np.concatenate([np.asarray(j[n], float) for n in sorted(j)]) for j in joints]
            far = MOVING if np.ptp(q, axis=0).max() > MOVED else STILL
            arms = cv2.distanceTransform((~arms).astype(np.uint8), cv2.DIST_L2, 5) <= far
        see = (self.plate > 0) & ~arms
        maybe = np.max([self.cover(*self.design[k]) for k in coming], axis=0) if (coming := list(coming)) else np.zeros(self.shape, np.float32)
        wide = lambda m: cv2.dilate((m > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        free = see & ~wide(np.maximum(whole, maybe))
        for c, r in strays:                               # known to lie there
            u, v = self.pixels([(c, r, BRICK)])[0] - [self.x, self.y]
            y, x = np.mgrid[:self.shape[0], :self.shape[1]]
            free &= np.hypot(x - u, y - v) > 11
        if (sat := self.saturation(im, free)) is None:
            return [], set()
        by_arm, out = cv2.dilate(arms.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, []
        # Only what is there and shouldn't be. White where a brick should be is mostly a lamp's reflection on it (real picture of 16:40:35).
        two = np.ones((2, 2), np.uint8)                   # at least two pixels wide; MORPH_OPEN with an even size moves everything by one
        n, labels, st, mid = cv2.connectedComponentsWithStats(cv2.dilate(cv2.erode((free & (sat > COLOURED)).astype(np.uint8), two), two, anchor=(0, 0)))
        for i in range(1, n):
            me = labels == i
            if not LEAST <= st[i, 4] <= MOST or (by_arm & me).any() or self._at_rim(st[i]):
                continue
            k, at = self._whose(me, done, free)
            out.append(Doubt("beside" if k >= 0 else "stray", k, tuple(round(float(v), 1) for v in (at or self._place(mid[i]))), int(st[i, 4])))
        seen = {k for k in done if (which == k).sum() >= 6 and (see & (m := wide(self.cover(*self.design[k])))).sum() > 0.9 * m.sum()}
        return out, seen

    @staticmethod
    def saturation(im: np.ndarray, bare: np.ndarray) -> np.ndarray | None:
        """Of each pixel, if the bare plate is white. The camera sets its white balance anew whenever an arm comes into view, and then shows
        the whole plate bluish: at 61 to 64 all over, patches of it were "strays" on an empty plate, 25 in 2 minutes (2026-12-30). None: too little of it in view to tell."""
        if bare.sum() < WHITE:
            return None
        plate = np.median(im[bare], axis=0).astype(np.float32)
        if plate.min() < 60:                              # that is no white plate
            return None
        return cv2.cvtColor(np.clip(im * (plate.mean() / plate), 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[..., 1]

    def _at_rim(self, box) -> bool:
        """It goes on beyond the plate: no brick does."""
        x, y, w, h = map(int, box[:4])
        rim = cv2.dilate((self.plate == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        return bool(rim[y:y + h, x:x + w].any())

    def _place(self, uv) -> tuple[float, float]:
        """Plate columns and rows of a pixel, as if it lay flat on the plate."""
        q = np.array([(c, r) for c in range(0, 32) for r in range(0, 32)], float)
        if not hasattr(self, "_grid"):
            self._grid = self.pixels([(c, r, BRICK) for c, r in q]) - [self.x, self.y]
        return tuple(q[int(np.linalg.norm(self._grid - uv, axis=1).argmin())])

    def _whose(self, me: np.ndarray, done: frozenset, free: np.ndarray) -> tuple[int, tuple | None]:
        """The brick that would show just there if it were one or two studs beside its place."""
        best = (0.25, -1, None)
        for k in done:
            c, r, z, a, b = self.design[k][:5]
            if any(self.design[o][2] == z + 1 and self.design[o][0] < c + a and c < self.design[o][0] + self.design[o][3]
                   and self.design[o][1] < r + b and r < self.design[o][1] + self.design[o][4] for o in done):
                continue                                  # something is on it: it was right when that went on
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
                extra = (self.cover(c + dc, r + dr, z, a, b) > 0.3) & free
                both = (extra & me).sum()
                fit = both / max((extra | me).sum(), 1)
                if fit > best[0] and both > 0.7 * me.sum():
                    best = (float(fit), k, (c + dc + (a - 1) / 2, r + dr + (b - 1) / 2))
        return best[1:]


class Judge:
    """Pictures one after the other: a doubt counts once AGREE of them in a row have it."""

    def __init__(self, eye: Eye):
        self.eye, self.last, self.count = eye, None, {}

    def look(self, image, done, coming, joints, strays) -> dict:
        found, seen = self.eye.judge(image, done, coming, joints, strays)
        if self.last != sorted(done):
            self.last, self.count = sorted(done), {}
        keys = {(d.kind, d.brick) if d.brick >= 0 else (d.kind, *(round(v / 3) for v in d.at)): d for d in found}
        self.count = {k: self.count.get(k, 0) + 1 for k in keys}
        doubted = {d.brick for d in found}
        return dict(doubts=[list(keys[k]) for k, n in self.count.items() if n >= AGREE], seen=sorted(seen - doubted))


# --------------------------------------------------------------------------------- from close by, in passing

BESIDE, ASKEW = 0.004, math.radians(10)       # farther from its place, or more turned, than that: not on its studs (the same as in urcell.build)
USABLE = 0.56                # of a wrist camera's picture, from its top: below that are the fingers


def in_view(optics: Optics, T_table_cam: np.ndarray, middle, yaw: float, size, top: float) -> bool:
    """Is the whole top of a brick there in the usable part of the picture?"""
    from .onplate import box, pixels
    uv = pixels(optics, T_table_cam, np.column_stack([box(middle, yaw, size, 0.0)[0], np.full(4, top)]))
    return bool((uv > 10).all() and (uv[:, 0] < optics.width - 10).all() and (uv[:, 1] < USABLE * optics.height).all())


def near_look(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, items: Sequence[Mapping]) -> list[tuple[int, str, list | None]]:
    """(brick, "fine", "off" or "unclear", where it is). items: dicts of number, want (table xy), under (height of its underside), size,
    colour, yaw, and others: the other bricks as (middle, yaw, size, bottom). "off" only if two ways of looking agree on where it is, and
    there are studs there: colour alone took brick 13 of the house for one 10 mm off (2026-12-28)."""
    from .onplate import box, find_among
    from .studs import find_brick_2x4
    out = []
    for i in items:
        want, size, half = np.asarray(i["want"], float), tuple(i["size"]), math.pi / 2 if i["size"][0] == i["size"][1] else math.pi
        ways = (lambda: find_brick_2x4(image, optics, T_table_cam, want, z=i["under"], studs=size, colour=i["colour"]),
                lambda: find_among(image, optics, T_table_cam, want, i["under"], size, i["colour"], [box(*o) for o in i["others"]], i["yaw"]))
        got = []
        for see in ways:
            try:
                at = see()
            except (VisionError, cv2.error, IndexError):  # IndexError: nothing of its colour in view (find_among)
                continue
            d, turn = at.center - want, (at.yaw - i["yaw"] + half / 2) % half - half / 2
            if np.linalg.norm(d) <= BESIDE and abs(turn) <= ASKEW:
                out.append((i["number"], "fine", at.center.tolist()))
                break
            c, s = math.cos(i["yaw"]), math.sin(i["yaw"])
            e = np.array([[c, s], [-s, c]]) @ d
            got.append((at.center, bool(np.linalg.norm(e - PITCH * np.round(e / PITCH)) <= 0.0018)))
        if out and out[-1][0] == i["number"]:
            continue
        sure = len(got) == 2 and np.linalg.norm(got[0][0] - got[1][0]) < 0.003 and got[0][1]          # the second reads up to 2 mm long, seen askance
        out.append((i["number"], "off" if sure else "unclear", got[0][0].tolist() if sure else None))
    return out


# --------------------------------------------------------------------------------- the process of its own


def keep(image: np.ndarray, about: dict) -> None:
    """What it took for a doubt, to find out afterwards whether it was one: of the 25 false ones of 2026-12-30 there was no picture."""
    if "PYTEST_CURRENT_TEST" in os.environ or os.environ.get("URCELL_REHEARSAL"):
        return
    try:
        LOOKS.mkdir(parents=True, exist_ok=True)
        name = LOOKS / f"{time.strftime('%Y%m%d-%H%M%S')}-from-above-{time.monotonic_ns() % 1000:03d}"
        cv2.imwrite(str(name) + ".png", image)
        name.with_suffix(".json").write_text(json.dumps(about), encoding="utf-8")
    except OSError as e:
        print(e, file=sys.stderr)


def serve(lines, say: Callable[[dict], None], camera: Callable, dark: Callable) -> None:
    """One JSON line in: how things are now. One out per picture. Ends when nobody writes to it any more."""
    from .calibration import Calibration
    from .collision import Scene
    from .config import load_config
    news, more, jobs = [], threading.Condition(), queue.Queue()

    def near() -> None:
        while True:
            x = jobs.get()
            try:
                image = np.load(x["file"])
                os.unlink(x["file"])
                said = near_look(image, Optics(*x["optics"]), np.array(x["T"]), x["items"])
            except Exception as e:                        # then nothing was seen; it was all the way down
                said = [(i["number"], "unclear", None) for i in x["items"]]
                print(e, file=sys.stderr)
            say(dict(near=x["near"], said=said))
    threading.Thread(target=near, daemon=True).start()

    def read() -> None:
        for line in lines:
            x = json.loads(line)
            if "near" in x:
                jobs.put(x)
                continue
            with more:
                news.append(x)
                more.notify()
        with more:
            news.append(None)
            more.notify()
    threading.Thread(target=read, daemon=True).start()

    def take(least: int) -> list:
        with more:
            while len(news) < least and None not in news:
                more.wait(1.0)
            out = news[:]
            news.clear()
            return out
    first = take(1)
    if None in first:
        return
    set_up, first = first[0], first[1:]
    over = Calibration.load("left").overhead
    judge = Judge(Eye(over["optics"], np.array(set_up["T"]), set_up["grid"], set_up["top"], set_up["design"], Scene.load(load_config())))
    now, last, kept = first or take(1), None, set()
    while None not in now:
        if now[-1]["pause"]:                              # somebody else needs the camera
            say(dict(paused=True))
            while None not in now and now[-1]["pause"]:
                now = take(1)
            continue
        for again in (5, 4, 3, 2, 1, 0):                  # a run that broke a moment ago may still hold it
            try:
                eye = camera(set_up["camera"])
                break
            except VisionError:
                if not again:
                    raise
                time.sleep(1.0)
        with eye as cam, dark(cam):
            while None not in now and not now[-1]["pause"]:
                t0, before = time.monotonic(), now[-1]
                image = cam.frame()
                now = take(1)                             # told after the picture was taken
                if None in now:
                    break
                if before["busy"] or now[-1]["busy"] or before["done"] != now[-1]["done"]:
                    say(dict(doubts=[], seen=[]))
                else:
                    was = [x["joints"] for x in (last or before, before, *now)]        # the one before too: the picture may be a little older
                    said = judge.look(image, before["done"], {*before["coming"], *now[-1]["coming"]}, was, now[-1]["strays"])
                    say(said)
                    if (new := [d for d in said["doubts"] if (d[0], d[1], *map(round, d[2])) not in kept]) and len(kept) < KEEP:
                        kept |= {(d[0], d[1], *map(round, d[2])) for d in new}
                        keep(image, dict(doubts=new, joints=was, done=before["done"]))
                last = before
                left = PERIOD - (time.monotonic() - t0)
                if left > 0:
                    time.sleep(left)
                    now = (take(1) or now)[-1:]
        if None not in now:
            say(dict(paused=True))


class Checker:
    """The build's side of it. state() -> dict(done, coming, busy, strays, joints) is asked for every JOINTS seconds, in a thread of its own."""

    def __init__(self, set_up: dict, state: Callable[[], dict], log: Callable[[str], None] = print, inside=None):
        """inside: (camera, dark) to run it in this process, for tests and rehearsals; None: a process of its own."""
        self.state, self.log, self.lock = state, log, threading.Lock()
        self.found: dict[tuple, Doubt] = {}
        self.fine: set = set()                            # doubts an arm looked into: not again
        self.seen: set[int] = set()                       # in clear view from above, and nothing wrong
        self.unseen: set[int] = set()                     # proven by force and height only: the next arm that comes over has a look
        self.asked: dict[int, list] = {}                  # near looks not answered yet: number -> [done, what was said]
        self.pausing, self.paused, self.over = False, threading.Event(), False
        self.heard = -math.inf
        self.empty, self.deaf = 0, False                  # looks from above that found nothing; and so it isn't listened to any more
        self.p = None
        if inside is None:
            low = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.p = subprocess.Popen([sys.executable, "-u", "-m", "urcell.checker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, creationflags=low)
            writing = threading.Lock()

            def send(d: dict) -> None:
                with writing:                             # three threads write
                    self.p.stdin.write(json.dumps(d) + "\n")
                    self.p.stdin.flush()
            self._send = send

            def hear() -> None:
                for x in self.p.stdout:
                    self._hear(json.loads(x))
                if not self.over:
                    self.log("the checker has stopped: from here on every brick is looked at by the arm that pressed it")
            threading.Thread(target=hear, daemon=True).start()
        else:
            box = queue.Queue()
            self._send = lambda d: box.put(None if d is None else json.dumps(d))
            threading.Thread(target=serve, args=(iter(box.get, None), self._hear, *inside), daemon=True).start()
        self._send(set_up)
        threading.Thread(target=self._tell, daemon=True).start()

    def _tell(self) -> None:
        while not self.over:
            try:
                s = self.state()
            except Exception:                             # an arm's readings are stale for a moment: nothing to say then
                time.sleep(JOINTS)
                continue
            try:
                self._send(dict(done=sorted(s["done"]), coming=sorted(s["coming"]), busy=bool(s["busy"]), pause=self.pausing,
                                strays=[list(map(float, x)) for x in s["strays"]], joints={n: [round(float(v), 4) for v in q] for n, q in s["joints"].items()}))
            except (OSError, ValueError):
                return                                    # it is gone; alive() tells
            time.sleep(JOINTS)

    def _hear(self, x: dict) -> None:
        with self.lock:
            self.heard = time.monotonic()
            if "near" in x:
                self._answer(x["near"], x["said"])
                return
            if x.get("paused"):
                self.paused.set()
                return
            self.paused.clear()
            self.seen |= set(x["seen"])
            for d in (Doubt(k, b, tuple(at), n) for k, b, at, n in x["doubts"] if not self.deaf):
                key = (d.kind, d.brick) if d.brick >= 0 else (d.kind, *(round(v / 3) for v in d.at))
                if key not in self.fine and key not in self.found:
                    self.found[key] = d
                    what = f"something lies on the plate near column {d.at[0]:.0f}, row {d.at[1]:.0f}" if d.kind == "stray" else \
                        f"brick {d.brick + 1} seems to be on the wrong studs"
                    self.log(f"  from above: {what} ({d.pixels} pixels). The next arm looks before it goes on")

    def _answer(self, n: int, said: Sequence) -> None:
        for k, how, at in said:
            if how == "off" and ("near", k) not in self.fine:
                self.found[("near", k)] = Doubt("near", k, tuple(at), 0)
                self.log(f"  in passing: brick {k + 1} seems to be on the wrong studs. This arm looks before it goes on")
            if how != "off":
                self.unseen.discard(k)
        if n in self.asked:
            self.asked[n][1] = list(said)
            self.asked[n][0].set()

    def near(self, image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, items: Sequence[dict]) -> Callable[[float], list]:
        """Have these bricks looked at in that picture, by the other process. Returns wait(seconds) -> what near_look said, [] if nothing yet."""
        with self.lock:
            n = max(self.asked, default=0) + 1
            job = self.asked[n] = [threading.Event(), []]
        f, name = tempfile.mkstemp(suffix=".npy")
        with os.fdopen(f, "wb") as out:
            np.save(out, image)
        o = optics
        try:
            self._send(dict(near=n, file=name, optics=[o.width, o.height, o.fx, o.fy, o.cx, o.cy, list(o.coeffs), o.lens], T=np.asarray(T_table_cam).tolist(), items=list(items)))
        except (OSError, ValueError):
            pass

        def wait(seconds: float) -> list:
            job[0].wait(seconds)
            return job[1]
        return wait

    def alive(self) -> bool:
        return not self.over and not self.pausing and time.monotonic() - self.heard < QUIET

    def doubts(self) -> list[tuple[tuple, Doubt]]:
        with self.lock:
            return list(self.found.items())

    def settle(self, key: tuple, nothing: bool = False) -> None:
        """An arm looked: it is all right. nothing: there was nothing at all to it. After EMPTY of those from above, no arm goes to look for
        the like again: every look costs 5 s, and they came faster than the arm could look (2026-12-30: 100 s without a brick)."""
        with self.lock:
            self.fine.add(key)
            self.unseen.discard(key[1])
            self.found.pop(key, None)
            if nothing and key[0] in ("stray", "beside") and not self.deaf:
                self.empty += 1
                if self.empty >= EMPTY:
                    self.deaf = True
                    self.found = {k: d for k, d in self.found.items() if k[0] == "near"}
                    self.log(f"  the view from above was wrong {self.empty} times: it doesn't count any more in this build. Force, height and the wrist cameras do")

    @contextmanager
    def rest(self):
        """The camera is somebody else's for a while."""
        if self.over or self.pausing or self.p is not None and self.p.poll() is not None:
            yield
            return
        self.paused.clear()
        self.pausing = True
        try:
            self.paused.wait(5.0)
            yield
        finally:
            self.pausing = False

    def close(self) -> None:
        self.pausing = True
        if self.p is None and not self.over:
            self.paused.wait(2.0)
        self.over = True
        try:
            if self.p is not None:
                self.p.stdin.close()
                self.p.wait(5)
            else:
                self._send(None)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            if self.p is not None:
                self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main() -> int:
    from .build_two import dark
    from .vision import Camera
    out, one = sys.stdout, threading.Lock()

    def say(x: dict) -> None:
        with one:                                         # two threads talk
            out.write(json.dumps(x) + "\n")
            out.flush()
    cv2.setNumThreads(1)
    serve(sys.stdin, say, Camera, dark)
    return 0


if __name__ == "__main__":
    sys.exit(main())
