"""The collision map: where both arms, their grippers and cameras, and the overhead camera's pole are,
and how close they come to each other.

Everything is a capsule (a line with a thickness) in the bench frame both calibrations share:
origin at the calibration board's first corner, x toward the left arm, z up.

Three layers use it, so a move typed here, a script and a policy are all covered:

  before a move   Arm.move_joints, move_linear and Cell.move_joints refuse a path that comes
                  within PLAN_GAP of anything. Two arms moved together are checked for every
                  combination of their positions, so it holds whichever arm runs ahead.
  while moving    Arm.poll and Streamer.send look at both arms' live positions and speeds, work
                  out where they would come to rest if they braked now, and stop at STOP_GAP.
  on its own      `ur guard` watches from a separate process and stops both arms through their
                  dashboards, whoever is driving them (raw ur_rtde calls and pendant programs too).

It knows only what is listed here. Not people, not cables, not things put on the table. The
table itself is the floor check's job (min_height in arms.yaml).

Arm shapes: fitted to Universal Robots' UR5e collision meshes. They cover the joint housings fully;
along the upper arm the mesh is a hull that also fills the empty space beside the tube, which
these leave out.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from .kinematics import chains

if TYPE_CHECKING:
    from .config import Config

PLAN_GAP = 0.05          # m, closest a planned path may come to anything
STOP_GAP = 0.03          # m, closest the arms may come to anything, braking included
LATENCY = 0.04           # s between reading the arms and the brakes acting
BRAKE = 2.0              # rad/s^2, how hard a stop brakes a joint (stopJ)
OWN_GAP = 0.3            # an arm's tool may come this fraction of the gap to its own links
OWN_BODY = 2.6           # and this much of it (13 cm when planning) to its own base, shoulder and upper arm: cables hang there, and the
                         # left arm pressed on itself with 69 mm to spare on this map (protective stop C157A2, 2026-12-25)
FOLD = np.radians(150)   # and the elbow is never bent farther than this; it was at 161 deg then
STEP = np.radians(3.0)   # joint spacing of the positions checked along a path
SCENE = Path(__file__).resolve().parent.parent / "calibration" / "scene.json"

# name, thickness (radius, m). Links first, then what is mounted on the flange.
PARTS = ("base", "shoulder", "upper arm", "elbow", "forearm", "wrist 1", "wrist 2", "wrist 3",
         "gripper", "fingers", "wrist camera", "held object")
RADII = np.array([0.076, 0.070, 0.072, 0.070, 0.066, 0.058, 0.058, 0.046, 0.060, 0.035, 0.050, 0.020])
TOOL = slice(8, 12)
# The controller keeps the arm from folding into itself, but knows nothing of the tool.
SELF_PAIRS = [(i, j) for i in range(8, 12) for j in range(0, 5)]


@dataclass
class Tool:
    """What is on one arm's flange, in the flange frame."""
    tip: float                      # m from the flange to the fingertips
    camera: np.ndarray              # the wrist camera's position
    held: np.ndarray | None = None  # the two ends (2, 3) of what the jaws hold


def capsules(q: np.ndarray, tool: Tool, T_bench_base: np.ndarray) -> np.ndarray:
    """(B, 12, 2, 3): the two ends of every part, in the bench frame."""
    o, axes, R = chains(q)
    p, z = o[:, 1:], axes[:, 1]                             # z: the shoulder's, elbow's and wrist 1's axis
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    e, up, zero = 0.04, np.array([0, 0, 0.2]), np.zeros_like(z)
    w1, a4, a5 = p[:, 2] + 0.007 * z, unit(p[:, 4] - p[:, 3]), unit(p[:, 5] - p[:, 4])
    on = lambda v: o[:, 6] + R @ np.asarray(v, float)
    t, tip = tool, np.array([0, 0, tool.tip])
    ends = [(zero, zero + up), (p[:, 0] - e * z, p[:, 0] + (0.138 + e) * z),
            (p[:, 0] + 0.138 * z, p[:, 1] + 0.138 * z), (p[:, 1] + (0.138 + e) * z, p[:, 1] + (0.007 - e) * z),
            (p[:, 1] + 0.007 * z, w1), (w1 - e * z, p[:, 3] + e * z), (p[:, 3] - e * a4, p[:, 4] + e * a4),
            (p[:, 4] - e * a5, p[:, 5]),
            (on([0, 0, 0]), on(tip * 0.65)), (on(tip * 0.65), on(tip - [0, 0, 0.01])), (on([0, 0, 0.02]), on(t.camera)),
            (on(tip if t.held is None else t.held[0]), on(tip if t.held is None else t.held[1]))]
    c = np.stack([np.stack(x, 1) for x in ends], 1)
    return c @ T_bench_base[:3, :3].T + T_bench_base[:3, 3]


def segment_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances between segments a (..., 2, 3) and b (..., 2, 3), broadcasting."""
    d1, d2, r = a[..., 1, :] - a[..., 0, :], b[..., 1, :] - b[..., 0, :], a[..., 0, :] - b[..., 0, :]
    dot = lambda x, y: np.einsum("...i,...i->...", x, y)
    aa, ee, bb = dot(d1, d1), dot(d2, d2), dot(d1, d2)
    c, f = dot(d1, r), dot(d2, r)
    tiny = 1e-12
    safe_a, safe_e = np.maximum(aa, tiny), np.maximum(ee, tiny)
    den = aa * ee - bb * bb
    s = np.where(den > 1e-9 * safe_a * safe_e, np.clip((bb * f - c * ee) / np.where(den > tiny, den, 1), 0, 1), 0.0)
    t = np.clip((bb * s + f) / safe_e, 0, 1)
    s = np.clip((bb * t - c) / safe_a, 0, 1)               # best s for that t; right also when either is a point
    t = np.clip((bb * s + f) / safe_e, 0, 1)
    gap = r + s[..., None] * d1 - t[..., None] * d2
    return np.sqrt(dot(gap, gap))


@dataclass
class Near:
    gap: float               # m between the surfaces; negative = overlapping
    what: str                # "left gripper and right forearm"

    def __str__(self) -> str:
        if not np.isfinite(self.gap):
            return "arms whose position isn't known (invalid numbers)"
        return f"{self.what} {self.gap * 1000:.0f} mm apart"


@dataclass
class Scene:
    bases: dict[str, np.ndarray]             # T_bench_base per arm
    tools: dict[str, Tool]
    obstacles: list[tuple[str, np.ndarray, float]] = field(default_factory=list)      # name, (2, 3) ends, radius
    touching: set = field(default_factory=set)      # pairs of parts meant to touch, such as a hand taking a brick
    _cache: dict = field(default_factory=dict, repr=False)

    def parts(self, name: str, q) -> np.ndarray:
        return capsules(q, self.tools[name], self.bases[name])

    def now(self) -> "Scene":
        """The same scene with what the hands hold at this moment. Each arm's own thread changes that when it grips or lets go, and one
        question must not be answered half with the brick and half without it (rehearsal, 2026-12-29: the watch broke on it)."""
        return Scene(self.bases, {n: Tool(t.tip, t.camera, t.held) for n, t in self.tools.items()}, self.obstacles, self.touching, self._cache)

    def _pairs(self, names: tuple) -> tuple:
        """Everything that could touch: part numbers, thicknesses, labels, and whether it's an arm's own tool against itself.
        Parts are numbered through the arms in order, then the obstacles."""
        key = (names, tuple(self.tools[n].held is not None for n in names))
        if key in self._cache:
            return self._cache[key]
        k, first, second, label, own = len(PARTS), [], [], [], []
        real = [[i for i in range(k) if i < k - 1 or self.tools[n].held is not None] for n in names]
        for a, n in enumerate(names):
            for i, j in SELF_PAIRS:
                if i in real[a]:
                    first.append(a * k + i), second.append(a * k + j), own.append(True)
                    label.append(f"{n} {PARTS[i]} and its own {PARTS[j]}")
            for o, (what, _, _) in enumerate(self.obstacles):
                for i in real[a][1:]:                           # the base doesn't move
                    first.append(a * k + i), second.append(len(names) * k + o), own.append(False)
                    label.append(f"{n} {PARTS[i]} and {what}")
            for b in range(a + 1, len(names)):
                for i in real[a]:
                    for j in real[b]:
                        first.append(a * k + i), second.append(b * k + j), own.append(False)
                        label.append(f"{n} {PARTS[i]} and {names[b]} {PARTS[j]}")
        radii = np.r_[np.tile(RADII, len(names)), [r for _, _, r in self.obstacles]]
        first, second = np.array(first), np.array(second)
        self._cache[key] = first, second, radii[first] + radii[second], label, np.array(own)
        return self._cache[key]

    def gaps(self, paths: Mapping[str, np.ndarray], every: bool = False) -> tuple[np.ndarray, list[str], np.ndarray]:
        """(N, pairs) gaps between surfaces, the pairs' names, and which are an arm against itself.
        every: all combinations of the arms' positions (the first row is every arm's first), else index by index."""
        names = tuple(n for n in self.bases if n in paths)
        q = [np.atleast_2d(np.asarray(paths[n], float)) for n in names]
        if every:
            grid = np.meshgrid(*[np.arange(len(x)) for x in q], indexing="ij")
            index = [g.ravel() for g in grid]
        else:
            n = max(len(x) for x in q)
            index = [np.arange(n) if len(x) == n else np.zeros(n, int) for x in q]
        still = np.array([e for _, e, _ in self.obstacles]).reshape(-1, 2, 3)
        parts = [self.parts(n, x)[i] for n, x, i in zip(names, q, index)]
        c = np.concatenate([*parts, np.broadcast_to(still, (len(index[0]), *still.shape))], 1)
        a, b, r, label, own = self._pairs(names)
        return segment_distance(c[:, a], c[:, b]) - r, label, own

    def nearest(self, paths: Mapping[str, np.ndarray], every: bool = False) -> Near:
        """The closest anything comes over the given positions."""
        g, label, _ = self.gaps(paths, every)
        i, k = np.unravel_index(int(np.argmin(g)), g.shape)
        return Near(float(g[i, k]), label[k])

    @staticmethod
    def needs(label: Sequence[str], own: np.ndarray, gap: float) -> np.ndarray:
        """How far apart every pair has to stay."""
        body = np.array([o and s.endswith(("its own base", "its own shoulder", "its own upper arm")) for s, o in zip(label, own)], bool)
        return np.where(body, OWN_BODY * gap, np.where(own, OWN_GAP * gap, gap))

    def trouble(self, paths: Mapping[str, np.ndarray], gap: float, every: bool = False, slack: float = 0.002) -> Near | None:
        """The worst pair that ends up closer than gap, or None. The first position is where the arms are now: a pair
        already inside the gap may stay or open up (that is how an arm gets out), but not close further."""
        self = self.now()
        if every and len(paths) == 2 and all(n in self.bases for n in paths):
            return self._trouble_every(paths, gap, slack)
        g, label, own = self.gaps(paths, every)
        if not np.isfinite(g).all():
            return Near(float("nan"), "unknown")      # unknown counts as unsafe
        need = self._need(tuple(n for n in self.bases if n in paths), gap)
        if self.touching:
            need = np.where([frozenset(s.split(" and ", 1)) in self.touching for s in label], -np.inf, need)
        low = g.min(0)
        bad = (low < need) & (low < g[0] - slack)
        if not bad.any():
            return None
        k = int(np.argmin(np.where(bad, low - need, np.inf)))
        return Near(float(low[k]), label[k])

    def _need(self, names: tuple, gap: float) -> np.ndarray:
        """needs() for these arms, worked out once."""
        key = (names, tuple(self.tools[n].held is not None for n in names), gap)
        if key not in self._cache:
            _, _, _, label, own = self._pairs(names)
            self._cache[key] = self.needs(label, own, gap)
        return self._cache[key]

    def _split(self, names: tuple) -> tuple:
        """The pairs of two arms sorted: per arm (which pairs, part, the other part or obstacle), and those between the arms."""
        key = (names, tuple(self.tools[n].held is not None for n in names), "split")
        if key not in self._cache:
            first, second, _, _, _ = self._pairs(names)
            k, out = len(PARTS), []
            for a in (0, 1):
                w = np.flatnonzero((first // k == a) & ((second // k == a) | (second >= 2 * k)))
                there = np.where(second[w] >= 2 * k, second[w] - k, second[w] - a * k)          # obstacles come right after this arm's parts
                out.append((w, first[w] - a * k, there))
            w = np.flatnonzero((first < k) & (second >= k) & (second < 2 * k))
            self._cache[key] = (*out, (w, first[w], second[w] - k))
        return self._cache[key]

    def _alone_and_across(self, paths: Mapping[str, np.ndarray]):
        """For every combination of two arms' positions, without working each of them out: (names, what each arm's own pairs and those
        with obstacles come to, (N, pairs) each; for the pairs between the arms: parts of both, and at least how far apart they are)."""
        names = tuple(n for n in self.bases if n in paths)
        still = np.array([e for _, e, _ in self.obstacles]).reshape(-1, 2, 3)
        parts, split, r = [self.parts(n, paths[n]) for n in names], self._split(names), self._pairs(names)[2]
        single = []
        for c, (w, i, j) in zip(parts, split):
            c = np.concatenate([c, np.broadcast_to(still, (len(c), *still.shape))], 1)
            single.append((w, segment_distance(c[:, i], c[:, j]) - r[w]))
        w, i, j = split[2]
        ball = [(c.mean(2), np.linalg.norm(c[:, :, 1] - c[:, :, 0], axis=2) / 2) for c in parts]          # around every part
        (ma, ha), (mb, hb) = ball
        d = np.zeros((len(ma), len(mb), len(w)))
        for x in range(3):
            d += (ma[:, None, i, x] - mb[None, :, j, x]) ** 2
        least = np.sqrt(d) - ha[:, None, i] - hb[None, :, j] - r[w]
        return names, parts, single, (w, i, j, r[w], least)

    @staticmethod
    def _exact(parts, across, which: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pair, gap) of those combinations between the arms."""
        _, i, j, r, _ = across
        a, b, k = np.nonzero(which)
        return k, segment_distance(parts[0][a, i[k]], parts[1][b, j[k]]) - r[k]

    def _trouble_every(self, paths: Mapping[str, np.ndarray], gap: float, slack: float) -> Near | None:
        """trouble() for every combination of two arms' positions, the same answer. Only pairs of parts that can be nearer than they may be
        are worked out: two arms' 40 positions each make 300,000, and an arm that waits asks 20 times a second."""
        paths = {n: np.atleast_2d(np.asarray(q, float)) for n, q in paths.items()}
        if not all(np.isfinite(q).all() for q in paths.values()):
            return Near(float("nan"), "unknown")          # unknown counts as unsafe
        names, parts, single, across = self._alone_and_across(paths)
        label, need = self._pairs(names)[3], self._need(names, gap)
        if self.touching:
            need = np.where([frozenset(s.split(" and ", 1)) in self.touching for s in label], -np.inf, need)
        low = np.full(len(label), np.inf)
        for w, g in single:
            low[w] = g.min(0)
        w, least = across[0], across[4]
        k, g = self._exact(parts, across, least < need[w])
        np.minimum.at(low, w[k], g)
        if not (low < need).any():
            return None
        g0 = self.gaps({n: q[:1] for n, q in paths.items()})[0][0]
        bad = (low < need) & (low < g0 - slack)
        if not bad.any():
            return None
        k = int(np.argmin(np.where(bad, low - need, np.inf)))
        return Near(float(low[k]), label[k])

    def closest(self, paths: Mapping[str, np.ndarray]) -> float:
        """The smallest gap over every combination of two arms' positions, not counting an arm against itself."""
        self = self.now()
        names, parts, single, across = self._alone_and_across({n: np.atleast_2d(np.asarray(q, float)) for n, q in paths.items()})
        own, least = self._pairs(names)[4], across[4]
        best = min((float(g[:, ~own[w]].min()) for w, g in single if (~own[w]).any()), default=np.inf)
        near = least == least.min()                        # start with the likeliest: it leaves few others to work out
        best = min(best, float(self._exact(parts, across, near)[1].min()))
        rest = self._exact(parts, across, (least < best) & ~near)[1]
        return min(best, float(rest.min())) if len(rest) else best

    def alone(self, name: str, gap: float = PLAN_GAP + 0.01):
        """For a planner: what one arm's positions would bring too close to its own links or the pole, by the guard's own
        rules and a little stricter, or None. A path may lead out of a spot that is too close, as with the guard."""
        def check(path: np.ndarray) -> str | None:
            path = np.atleast_2d(path)
            if folds(path):
                return f"{name}'s elbow bent past {np.degrees(FOLD):.0f} deg"
            if len(path) > 1 and np.abs(path - path[0]).max() > 1e-9:
                near = self.trouble({name: path}, gap)
            else:
                now = self.now()
                g, label, own = now.gaps({name: path[:1]})
                short = g[0] - now._need((name,), gap)
                k = int(np.argmin(short))
                near = Near(float(g[0, k]), label[k]) if short[k] < 0 else None
            return None if near is None else str(near)
        return check

    def let_touch(self, taker: str, holder: str) -> None:
        """Allow one arm's hand to close on what the other holds. `touching.clear()` ends it. The hand's camera is
        included: it sits a fixed 3 cm from a brick held by its end."""
        for part in ("gripper", "fingers", "wrist camera"):
            self.touching.add(frozenset((f"{taker} {part}", f"{holder} held object")))

    def braking(self, state: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
        """Where every arm goes if it brakes now. state: joints and joint speeds per arm."""
        s = np.linspace(0, 1, 4)[:, None]
        return {n: np.asarray(q) + s * (np.asarray(v) * LATENCY + np.asarray(v) * np.abs(v) / (2 * BRAKE))
                for n, (q, v) in state.items()}

    @staticmethod
    def load(cfg: "Config") -> "Scene | None":
        """From the saved calibrations, or None if they aren't all there yet."""
        from .autocal import bench_frame
        from .calibration import Calibration, CalibrationError
        from .geometry import inverse
        if not SCENE.exists():
            return None
        bases, tools, cameras = {}, {}, {}
        try:
            for name in cfg.arms:
                c = Calibration.load(name)
                bases[name] = inverse(bench_frame(c.T_base_board))
                tip = float(c.tip[2]) if c.tip is not None else cfg.arm(name).tool_length
                tools[name] = Tool(tip, c.T_flange_cam[:3, 3])
                if c.overhead:
                    cameras[name] = bases[name] @ c.overhead["T_base_cam"]
        except CalibrationError:
            return None
        if not cameras:
            return None
        # Saved relative to the overhead camera that stands on the pole: right again after every calibration.
        d = json.loads(SCENE.read_text(encoding="utf-8"))
        C = cameras.get(d["anchor"], next(iter(cameras.values())))
        obstacles = [(o["name"], np.asarray(o["ends"], float) @ C[:3, :3].T + C[:3, 3], float(o["radius"]))
                     for o in d["obstacles"]]
        return Scene(bases, tools, obstacles)


def folds(path: np.ndarray) -> bool:
    """Does the elbow end up bent past FOLD, and more than at the start? Out of a fold is always allowed."""
    bend = np.abs(path[:, 2])
    return bool(bend.max() > FOLD and (len(path) == 1 or bend.max() > bend[0] + 0.002))


def line(q0, q1) -> np.ndarray:
    """Positions along a joint move, close enough together to check."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / STEP)) + 1)
    return q0 + np.linspace(0, 1, n)[:, None] * (q1 - q0)


def enabled(cfg: "Config", sim: bool) -> bool:
    """On for the real arms. URCELL_GUARD=0 turns it off, e.g. with one arm unplugged."""
    return not sim and os.environ.get("URCELL_GUARD", "1") != "0" and len(cfg.arms) > 1


class Others:
    """Live joints of the arms this process isn't driving."""

    STALE = 0.25        # s without news before an arm counts as lost

    def __init__(self, cfg: "Config", names, hz: float = 125.0):
        self.cfg, self.hz, self.rx, self.seen = cfg, hz, {}, {}
        for n in names:
            self._open(n)

    def _open(self, name: str) -> None:
        import rtde_receive
        from .arm import NotReady
        try:
            self.rx[name] = rtde_receive.RTDEReceiveInterface(self.cfg.arm(name).host(False), self.hz)
        except RuntimeError as e:
            raise NotReady(f"can't see where {name} is, so it can't be avoided ({e}). If it is switched off and "
                           "well clear, set URCELL_GUARD=0") from None
        self.seen[name] = (None, time.monotonic())

    def state(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Raises LinkDropped, with the link open again, if an arm went quiet."""
        from .arm import LinkDropped
        out = {}
        for n, rx in list(self.rx.items()):
            stamp, now = rx.getTimestamp(), time.monotonic()
            if stamp != self.seen[n][0]:
                self.seen[n] = (stamp, now)
            if not rx.isConnected() or now - self.seen[n][1] > self.STALE:
                self._open(n)
                raise LinkDropped(f"lost sight of {n}, so everything was stopped")
            out[n] = (np.asarray(rx.getActualQ(), float), np.asarray(rx.getActualQd(), float))
        return out

    def close(self) -> None:
        for rx in self.rx.values():
            try:
                rx.disconnect()
            except Exception:
                pass
        self.rx = {}


class Guard:
    """Keeps the arms one process drives clear of everything on the map. Made by open_arm and open_cell."""

    def __init__(self, scene: Scene, driven, others: Others | None):
        self.scene, self.driven, self.others = scene, {a.name: a for a in driven}, others
        self.plan_gap, self.stop_gap = PLAN_GAP, STOP_GAP       # lower these for close two-arm work

    @staticmethod
    def make(cfg: "Config", driven, sim: bool) -> "Guard | None":
        if not enabled(cfg, sim):
            return None
        scene = Scene.load(cfg)
        if scene is None:
            print("collision guard is OFF: it needs every arm calibrated (ur calibrate)", flush=True)
            return None
        mine = {a.name for a in driven}
        return Guard(scene, driven, Others(cfg, [n for n in scene.bases if n not in mine]))

    def state(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        from .arm import LinkDropped
        out = {} if self.others is None else self.others.state()
        lost = [n for n, arm in self.driven.items() if not arm.rx.isConnected()]
        if lost:
            for n in lost:
                self.driven[n].joints()                 # opens the link again
            raise LinkDropped(f"lost sight of {' and '.join(lost)} for a moment, so the move was stopped")
        for n, arm in self.driven.items():
            out[n] = (arm.joints(), np.asarray(arm.rx.getActualQd(), float))
        return out

    def check_paths(self, paths: Mapping[str, np.ndarray]) -> None:
        """Before moving. paths: every moving arm's positions; the other arms count where they are now."""
        from .arm import LimitError, LinkDropped
        try:
            state = self.state()
        except LinkDropped:                             # nothing is moving yet: just look again
            state = self.state()
        now = {n: q for n, (q, _) in state.items()}
        for n, path in paths.items():
            if folds(np.atleast_2d(path)):
                raise LimitError(f"refused: this move would bend {n}'s elbow past {np.degrees(FOLD):.0f} deg, where the arm presses on itself")
        near = self.scene.trouble({**now, **paths}, self.plan_gap, every=True)
        if near:
            raise LimitError(f"refused: this move would bring {near} (needs {self.plan_gap * 1000:.0f} mm)")

    def watch(self, commanded: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        """While moving: raises if braking right now would only just keep clear. commanded: joints and speeds
        about to be sent, used instead of the measured ones. The caller stops its arm."""
        from .arm import MotionError
        near = self.scene.trouble(self.scene.braking({**self.state(), **(commanded or {})}), self.stop_gap, slack=0.001)
        if near:
            raise MotionError(f"stopped to avoid a collision: {near} even when braking now")

    def close(self) -> None:
        if self.others:
            self.others.close()


def patrol(cfg: "Config", seconds: float | None = None, log=print) -> int:
    """`ur guard`: watch every arm from outside and stop them all, whoever is driving. Returns how often it had to."""
    from .arm import LinkDropped, NotReady
    from .dashboard import Dashboard
    scene = Scene.load(cfg)
    if scene is None:
        raise NotReady("the collision map needs every arm calibrated: ur calibrate")
    names, stops, t0, said = list(scene.bases), 0, time.monotonic(), 0.0
    dash = {n: Dashboard(cfg.arm(n).host(False)) for n in names}
    others = Others(cfg, names)

    def halt(why: str) -> None:
        for n, d in dash.items():
            try:
                d.stop()
            except Exception as e:
                log(f"could not stop {n}: {e}")
        log(f"STOPPED both arms: {why}")
    try:
        while seconds is None or time.monotonic() - t0 < seconds:
            try:
                state = others.state()
            except LinkDropped as e:
                stops += 1
                halt(str(e))
                continue
            near = scene.trouble(scene.braking(state), STOP_GAP, slack=0.001)
            if near:
                stops += 1
                halt(str(near))
                time.sleep(0.5)
            if time.monotonic() - said > 1.0:
                said = time.monotonic()
                log(f"closest: {scene.nearest({n: q for n, (q, _) in state.items()})}")
            time.sleep(0.004)
    except KeyboardInterrupt:
        pass
    finally:
        others.close()
        for d in dash.values():
            d.close()
    return stops


def draw(scene: Scene, joints: Mapping[str, np.ndarray], image: np.ndarray, T_bench_cam: np.ndarray, optics) -> np.ndarray:
    """The map drawn over the overhead picture, to see that it matches."""
    import cv2
    from .geometry import apply, inverse
    out, colours = image.copy(), {n: c for n, c in zip(scene.bases, ((80, 220, 80), (255, 170, 60)))}
    items = [(ends, r, colours[n]) for n, q in joints.items() for ends, r in zip(scene.parts(n, q)[0][:11], RADII)]
    items += [(ends, r, (60, 60, 255)) for _, ends, r in scene.obstacles]
    for ends, r, colour in items:
        p = apply(inverse(T_bench_cam), ends[0] + np.linspace(0, 1, 60)[:, None] * (ends[1] - ends[0]))
        p = p[p[:, 2] > 0.12]
        for x, y, z in p:
            u = (int(x / z * optics.fx + optics.cx), int(y / z * optics.fy + optics.cy))
            if abs(u[0]) < 4000 and abs(u[1]) < 4000:
                cv2.circle(out, u, max(1, int(r / z * optics.fx)), colour, 1, cv2.LINE_AA)
    return out
