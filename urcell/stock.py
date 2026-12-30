"""Which loose bricks lie on the table, and which arm can use each: from one picture of the overhead camera, no motion.

    python -m urcell.stock --photo overhead.png --out stock.json --picture marked.png

Only the tabletop counts: not the baseplate, and not what an arm covers if its joints are given (--joints). A brick is an
arm's if that arm's wrist camera can look at it, there is room for the fingers, and it can be gripped and set down on
the plate, by the same checks as the build. The file is a list of {"colour", "studs", "xy" (bench, m), "yaw" (rad), "arms"} and,
where they apply, for each arm:
  "after"      once these bricks (their numbers in the list) are gone there is room for the fingers
  "turns"      so close to the plate that the arm can only fetch it while the other one is away from the plate
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from .arm import ArmError, LimitError
from .geometry import inverse
from .studs import AGAINST_WOOD, BRICK, PITCH, STEP, Seen, _against_wood, coloured_bricks, _around, from_above

# The tabletop's corners in the bench frame, m, off the overhead picture of 2026-12-25; its right end is out of view.
TABLE = np.array([(-0.645, -0.500), (1.150, -0.474), (1.150, 0.125), (-0.645, 0.100)])
MARGIN = 0.012               # m inside the table's edge
SIZES = ((4, 2), (2, 2))
OTHER = "on the other arm's side"
CORNERS = ((7, 7), (22, 7), (7, 22), (22, 22), (14, 15))     # a brick must reach at least one of these places on the plate
INK = {"brown": (40, 90, 170), "red": (30, 30, 230), "blue": (230, 110, 20), "yellow": (0, 215, 255), "orange": (0, 130, 255),
       "green": (60, 170, 60), "white": (255, 255, 255), "black": (0, 0, 0)}


def pixels(optics, T_bench_cam: np.ndarray, points) -> np.ndarray:
    """Where the camera sees these (N, 3) points of the bench; nan where it can't."""
    q = (np.asarray(points, float).reshape(-1, 3) - T_bench_cam[:3, 3]) @ T_bench_cam[:3, :3]
    want, f = q[:, :2] / np.maximum(q[:, 2:], 1e-3), np.array([optics.fx, optics.fy])
    uv = want * f + [optics.cx, optics.cy]
    for _ in range(25):
        r = optics.rays(uv)
        uv = uv + (want - r[:, :2] / r[:, 2:]) * f
    r = optics.rays(uv)                                   # far outside the picture the lens formula has no answer
    uv[(np.abs(want - r[:, :2] / r[:, 2:]).max(1) > 1e-3) | (q[:, 2] < 0.05)] = np.nan
    return uv


def _area(mask, optics, T, corners, z: float, value: int) -> None:
    c = np.asarray(corners, float)
    edge = np.vstack([a + (b - a) * np.linspace(0, 1, 20, endpoint=False)[:, None] for a, b in zip(c, np.roll(c, -1, 0))])
    cv2.fillPoly(mask, [np.rint(pixels(optics, T, np.c_[edge, np.full(len(edge), z)])).astype(np.int32)], value)


def where_to_look(shape, optics, T_bench_cam: np.ndarray, plate=None, scene=None, joints: Mapping[str, Sequence[float]] | None = None,
                  table=TABLE) -> np.ndarray:
    """A mask of the camera's picture: the tabletop without the plate, (4, 2) corners, and without the arms at these joints."""
    mask, mid = np.zeros(shape[:2], np.uint8), np.mean(table, 0)
    _area(mask, optics, T_bench_cam, table - np.sign(table - mid) * MARGIN, 0.0, 1)
    if plate is not None:
        _area(mask, optics, T_bench_cam, plate, 0.005, 0)
    for name, q in (joints or {}).items():
        from .collision import RADII                      # generous; 2 cm less still covers what matters and no brick beside the arm
        for (a, b), r in zip(scene.parts(name, np.asarray(q, float))[0][:11], RADII):
            cut = min(0.6 * r / max(np.linalg.norm(b - a), 1e-6), 0.5)          # the map's parts have round ends, the arm's are flat
            p = a + (b - a) * np.linspace(cut, 1 - cut, 25)[:, None]
            away = np.linalg.norm(p - T_bench_cam[:3, 3], axis=1)
            for (u, v), d in zip(pixels(optics, T_bench_cam, p), away):
                if np.isfinite(u + v) and abs(u) < 5000 and abs(v) < 5000:
                    cv2.circle(mask, (int(round(u)), int(round(v))), int((r - 0.02) / d * optics.fx), 0, -1)
    return mask


class Cell:
    """The calibrated cell on paper: what the planner needs to know, without any arm."""

    def __init__(self):
        from . import build as U
        from .build_two import T_table_bench
        from .calibration import Calibration
        from .collision import Scene
        from .config import load_config
        from .kinematics import flange_pose
        from .manip_cli import _pick_workspace
        from .pick import Picker
        from .poses import REAL_FILE, PoseStore
        self.scene, poses = Scene.load(load_config()), PoseStore(REAL_FILE)
        self.cals = {n: Calibration.load(n) for n in ("left", "right")}
        if self.scene is None or any(c.tip is None or not c.overhead for c in self.cals.values()):
            raise ArmError("both arms must be calibrated first: ur calibrate")
        self.camera = self.cals["left"].overhead
        self.optics, self.T_bench_cam = self.camera["optics"], self.scene.bases["left"] @ self.camera["T_base_cam"]
        self.builders, self.T = {}, {n: T_table_bench(c) for n, c in self.cals.items()}
        for n, c in self.cals.items():
            ws = _pick_workspace(c, U.build_start(poses, n))
            ws.own = self.scene.alone(n)
            p = Picker(None, None, None, c, np.eye(4), lambda s: True, workspace=ws)
            p.flange = lambda q=ws.start: flange_pose(q)                                    # as if it stood at its start
            self.builders[n] = U.Builder(p, *U.plate_grid(c))
        b, back = self.builders["left"], inverse(self.T["left"])
        self.plate = np.array([(back @ np.r_[b.plate.at(*k), 0, 1])[:2] for k in ((-1, -1), (32, -1), (32, 32), (-1, 32))])

    def look(self, shape, joints=None) -> np.ndarray:
        return where_to_look(shape, self.optics, self.T_bench_cam, self.plate, self.scene, joints)

    def bricks(self, image: np.ndarray, joints=None, wanted=(None,)) -> list[Seen]:
        """Every loose brick on the table, bench frame."""
        return coloured_bricks(image, self.optics, self.T_bench_cam, wanted, SIZES, self.look(image.shape, joints))

    def left_over(self, image: np.ndarray, found: list[Seen], joints=None) -> list[dict]:
        """What stands out from the wood and is in no found brick: {"xy", "size" (m), "colour" or None, "why"}. With a colour
        it may well be a brick that was missed. Other objects are only told apart from the arms if their joints are given."""
        whole = self.look(image.shape)
        flat, lo, sees = from_above(image, self.optics, self.T_bench_cam, part=_around(whole, self.optics, self.T_bench_cam, BRICK))
        use, table = sees(self.look(image.shape, joints)), sees(whole)
        rel, near = _against_wood(flat, use)
        light, red, blue = rel[..., 0], rel[..., 1], rel[..., 2]
        tint = np.hypot(red, blue)
        odd = ((tint > 0.3) | (light < -0.26) & (tint > 0.13) & (red > 0.1) | (light < -0.8)) & use
        odd = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for b in found:                                   # a brick and 7 mm around it, for its shadow and smeared colour
            x, y = (b.xy - lo) / STEP
            box = ((float(x), float(y)), tuple(n * PITCH / STEP + 14 for n in b.studs), math.degrees(b.yaw))
            cv2.fillConvexPoly(odd, np.rint(cv2.boxPoints(box)).astype(np.int32), 0)
        wide = lambda m, n: cv2.dilate(m.astype(np.uint8), np.ones((n, n), np.uint8)) > 0
        by_arm, by_edge, full = wide(table & ~use, 51), wide(~table, 9), 8 * (PITCH / STEP) ** 2
        names = list(AGAINST_WOOD)
        far = np.stack([np.max(np.abs(rel - np.float32(mid)) / np.float32(tol), 2) for mid, tol in AGAINST_WOOD.values()])
        best, far, out = far.argmin(0), far.min(0), []

        def pieces(mask, least):
            k, labels, st, middle = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            for i in range(1, k):
                if st[i, 4] >= least:
                    x, y, w, h, area = map(int, st[i])
                    here = (slice(y, y + h), slice(x, x + w))
                    m = labels[here] == i
                    yield here, m, area, dict(xy=[round(float(v), 3) for v in lo + middle[i] * STEP], size=[round(w * STEP, 3), round(h * STEP, 3)])
        like_brick = (odd > 0) & near & (far < np.where(by_arm | by_edge | (not joints), 1.0, 1.2))
        like_brick &= (tint > 0.6) | ~np.isin(best, [names.index("blue"), names.index("green")])         # the arms' covers are a pale blue-green
        for n, colour in enumerate(names):
            for here, m, area, d in pieces(like_brick & (best == n), 100):
                narrow = min(cv2.minAreaRect(np.argwhere(m).astype(np.float32))[1]) + 1
                if narrow < 9 or area > 3.5 * full:       # a cable, or something large: not a brick
                    continue
                why = ("partly hidden by an arm, or part of it" if (by_arm[here] & m).any() else
                       "at the edge of the table or plate" if (by_edge[here] & m).any() else
                       "too big for one brick: some that touch, or something else" if area > 1.5 * full else
                       "too small, or partly covered" if area < 0.35 * full else "its shape or colour isn't clear enough")
                out.append(dict(d, colour=colour, why=why))
                odd[here][m] = 0
        for here, m, area, d in pieces(odd > 0, 200) if joints else ():
            if not (by_arm[here] & m).any() and not (by_edge[here] & m).any():
                out.append(dict(d, colour=None, why="not a brick"))
        return out

    def plate_shift(self, image: np.ndarray) -> tuple[float, float] | None:
        """(m, rad) between where the white plate is seen and where the calibration has it; None if it isn't in clear view.
        The overhead camera gets knocked (2 degrees and up to 2 cm, seen 2026-12-25), and then every brick's place is wrong."""
        flat, lo, _ = from_above(image, self.optics, self.T_bench_cam, 0.003, (self.plate.min(0) - 0.09, self.plate.max(0) + 0.09))
        want = (self.plate - lo) / STEP
        (x0, y0), (x1, y1) = np.maximum(want.min(0) - 60, 0).astype(int), (want.max(0) + 60).astype(int)
        least, best = flat[y0:y1, x0:x1].min(2), None
        # How bright the plate is differs with the light and across it: with a fixed 235 its shaded edge was cut off, 227 mm wide, and two
        # builds didn't start (2026-12-28). So the level at which it has its own size best.
        for level in range(245, 145, -10):
            white = cv2.morphologyEx((least > level).astype(np.uint8), cv2.MORPH_OPEN, np.ones((61, 61), np.uint8))
            k, labels, st, _ = cv2.connectedComponentsWithStats(white)
            if k < 2 or st[1:, 4].max() < 0.5 * 256 ** 2:
                continue
            white = labels == 1 + st[1:, 4].argmax()
            (cx, cy), (w, h), _ = cv2.minAreaRect(np.argwhere(white)[:, ::-1].astype(np.float32))
            off = max(abs(w - 256), abs(h - 256))
            if off <= 12 and (best is None or off < best[0]):         # else something lies on it, or the wood beside it is washed out
                best = off, white, cx, cy
        if best is None:
            return None
        _, white, cx, cy = best
        side = want[1] - want[0]
        u = side / np.linalg.norm(side)
        rim = max(cv2.findContours(white.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float) - [cx, cy]
        along, across, turns = rim @ u, rim @ [-u[1], u[0]], []
        for a, c in ((along, across), (-across, along)):  # a line along each edge: the corners, frayed by glare, would turn a box by 1 deg
            turns += [math.degrees(math.atan(np.polyfit(a[k], c[k], 1)[0])) for k in ((c > 118) & (abs(a) < 95), (c < -118) & (abs(a) < 95)) if k.sum() > 50]
        if len(turns) < 3:
            return None
        turn = float(np.median(turns))
        return float(np.linalg.norm([cx + x0, cy + y0] - want.mean(0)) * STEP), math.radians(turn)

    def usable(self, seen: list[Seen]) -> list[dict]:
        """For each brick: arms, why not, after, turns."""
        from .build import Brick
        from .build_two import ROOM, clearance
        from .collision import PLAN_GAP
        for n, b in self.builders.items():
            T = self.T[n]
            turn = math.atan2(T[1, 0], T[0, 0])
            b.seen = [s._replace(xy=(T @ np.r_[s.xy, 0, 1])[:2], yaw=s.yaw + turn) for s in seen]
        middle = self.plate.mean(0)
        design = [Brick(c, r) for c, r in CORNERS[:4]]
        steps = [(k, n) for k in range(len(design)) for n in self.builders]
        out = [dict(arms=[], why={}, after={}, turns=[]) for _ in seen]
        for n, b in self.builders.items():
            everything, able = b.seen, []
            for i, s in enumerate(seen):
                if (s.xy[0] > middle[0]) != (n == "left"):          # the build gives every arm its own side of the plate
                    out[i]["why"][n] = OTHER
                    continue
                t, b.seen = everything[i], [everything[i]]          # by itself first, without its neighbours
                try:
                    b.sight(t.xy)
                    if any(b.plans(Brick(c, r, 0, *z), t.xy) for c, r in CORNERS for z in {s.studs, s.studs[::-1]}):
                        able.append(i)
                    else:
                        out[i]["why"][n] = "gripping it or setting it down is out of reach"
                except LimitError:
                    out[i]["why"][n] = "the wrist camera can't get over it"

            def room(i, gone) -> bool:
                b.seen = [x for k, x in enumerate(everything) if k not in gone]
                return bool(b.grip_yaws(everything[i].xy))
            taken: list[int] = []                                   # in an order that works
            while more := [i for i in able if i not in taken and room(i, taken)]:
                for i in more:
                    first = [k for k in taken if np.linalg.norm(seen[k].xy - seen[i].xy) < 0.10]
                    for k in list(first):                           # only those really in the way
                        if room(i, [x for x in first if x != k]):
                            first.remove(k)
                    out[i]["arms"].append(n)
                    if first:
                        out[i]["after"][n] = first
                taken += more
            for i in able:
                if i not in taken:
                    near = [k for k in range(len(seen)) if k != i and k not in taken and np.linalg.norm(seen[k].xy - seen[i].xy) < 0.10]
                    out[i]["why"][n] = "no room for the fingers beside " + " and ".join(map(str, near)) + "; move one by hand"
            b.seen = everything
            for i in taken:
                gap = clearance(self.builders, self.scene, design, steps, n, everything[i].xy) if n not in out[i]["after"] else None
                if gap is None:                                     # judged with its neighbours gone
                    b.seen = [everything[i]]
                    gap = clearance(self.builders, self.scene, design, steps, n, everything[i].xy)
                    b.seen = everything
                if gap is not None and gap < PLAN_GAP + ROOM:
                    out[i]["turns"].append(n)
        return out


def washed_out(image: np.ndarray, look: np.ndarray) -> float:
    """The share of the table that is plain white in the picture: no wood left to judge a brick's colour against."""
    return float((image.min(2)[look > 0] >= 235).mean()) if look.any() else 1.0


def as_list(seen: list[Seen], use: list[dict]) -> list[dict]:
    out = []
    for s, d in zip(seen, use):
        e = dict(colour=s.colour, studs=[int(k) for k in s.studs], xy=[round(float(v), 4) for v in s.xy], yaw=round(float(s.yaw), 4), arms=d["arms"])
        for k in ("after", "turns", "why"):
            v = {n: w for n, w in d[k].items() if w != OTHER} if k == "why" else d[k]
            if v:
                e[k] = v
        out.append(e)
    return out


def draw(image: np.ndarray, cell: Cell, stock: list[dict], joints=None, scale: int = 3, doubts: Sequence[dict] = ()) -> np.ndarray:
    """The table enlarged, every brick outlined in its colour with its number; what is wrong with it in words."""
    look = cell.look(image.shape, joints)
    lo, hi = pixels(cell.optics, cell.T_bench_cam, [(*p, 0) for p in TABLE]).min(0), pixels(cell.optics, cell.T_bench_cam, [(*p, 0) for p in TABLE]).max(0)
    (x0, y0), (x1, y1) = np.maximum(lo - 5, 0).astype(int), np.minimum(hi + 5, [image.shape[1], image.shape[0]]).astype(int)
    im = image.copy()
    im[look == 0] = im[look == 0] // 4                    # not looked at
    im = cv2.resize(im[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    at = lambda p: tuple(int(round(v)) for v in (p - [x0, y0] + 0.5) * scale)

    def text(s, p, size=0.5, colour=(255, 255, 255)):
        cv2.putText(im, s, p, 0, size, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, s, p, 0, size, colour, 1, cv2.LINE_AA)
    for i, b in enumerate(stock):
        c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
        h, w = b["studs"][0] * PITCH / 2, b["studs"][1] * PITCH / 2
        q = pixels(cell.optics, cell.T_bench_cam, [(b["xy"][0] + e * h * c - f * w * s, b["xy"][1] + e * h * s + f * w * c, BRICK)
                                                   for e, f in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        ring = np.array([at(p) for p in q + (q - q.mean(0)) * 0.35], np.int32)
        cv2.polylines(im, [ring], True, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.polylines(im, [ring], True, INK[b["colour"]], 3, cv2.LINE_AA)
        x, y = at(q.mean(0))
        text(str(i), (x - 5 * len(str(i)), y + 5), 0.5)
        if not b["arms"]:
            cv2.line(im, tuple(map(int, ring[0])), tuple(map(int, ring[2])), (60, 60, 255), 2, cv2.LINE_AA)
        elif b.get("after"):
            text("after " + ",".join(str(j) for v in b["after"].values() for j in v), (x - 24, int(ring[:, 1].max()) + 14), 0.4, (90, 90, 255))
        elif b.get("turns"):
            cv2.circle(im, (int(ring[:, 0].max()) + 5, int(ring[:, 1].min())), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(im, (int(ring[:, 0].max()) + 5, int(ring[:, 1].min())), 4, (90, 230, 255), -1, cv2.LINE_AA)
    text("outline: its colour   yellow dot: arms take turns there   after N: take N first   pink: check this   struck out: no arm can use it   dark: not looked at", (10, 44), 0.5)
    for d in doubts:
        (x, y), (w, h) = d["xy"], d["size"]
        p = pixels(cell.optics, cell.T_bench_cam, [(x + e * w / 2, y + f * h / 2, BRICK) for e in (1, -1) for f in (1, -1)])
        (u0, v0), (u1, v1) = at(p.min(0) - 2), at(p.max(0) + 2)
        cv2.rectangle(im, (u0, v0), (u1, v1), (255, 0, 255), 3, cv2.LINE_AA)
        text(f"MISSED? {d['colour']}" if d["colour"] else d["why"], (u0, v0 - 6), 0.45, (255, 120, 255))
    text(f"{len(stock)} bricks: {summary(stock)}", (10, 20), 0.6)
    return im


def summary(stock: list[dict]) -> str:
    n: dict[str, int] = {}
    for b in stock:
        k = f"{b['colour']} {b['studs'][1]}x{b['studs'][0]}"
        n[k] = n.get(k, 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(n.items(), key=lambda x: -x[1])) or "none"


def _joints(text: str | None) -> dict[str, np.ndarray] | None:
    """left:a,b,c,d,e,f;right:... in degrees."""
    if not text:
        return None
    out = {}
    for part in text.split(";"):
        name, _, values = part.partition(":")
        q = [float(v) for v in values.split(",")]
        if name not in ("left", "right") or len(q) != 6:
            raise ArmError("--joints wants left:a,b,c,d,e,f;right:a,b,c,d,e,f in degrees")
        out[name] = np.radians(q)
    return out


def _live(cell: Cell):
    """A picture and where the arms are. Reads only."""
    import time
    from .arm import open_arm
    from .config import load_config
    from .vision import Camera
    cfg, joints = load_config(), {}
    for n in cell.cals:
        with open_arm(n, sim=False, config=cfg) as arm:
            joints[n] = arm.joints()
    with Camera(cell.camera["camera"]) as cam:
        time.sleep(1.0)
        return cam.frame(), joints


def out_of_place(shift: tuple[float, float]) -> bool:
    """plate_shift's answer: too far for the brick places to be trusted. At rest it reads up to 2.3 mm and 0.4 deg."""
    return shift[0] > 0.004 or abs(shift[1]) > math.radians(0.8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="urcell.stock", description="List the loose bricks on the table and which arm can use each. No motion.")
    ap.add_argument("--photo", help="a picture from the overhead camera (default: take one, and read where the arms are)")
    ap.add_argument("--joints", help="with --photo: where the arms were, left:a,b,c,d,e,f;right:... in degrees")
    ap.add_argument("--out", help="write the list here (JSON)")
    ap.add_argument("--doubts", help="write what stands out but isn't in the list here (JSON); it is always printed as warnings too")
    ap.add_argument("--picture", help="write a marked-up picture here")
    a = ap.parse_args(argv)
    try:
        cell, joints = Cell(), _joints(a.joints)
        if a.photo:
            image = cv2.imread(a.photo)
            if image is None:
                raise ArmError(f"can't read {a.photo}")
            if image.shape[:2] != (cell.optics.height, cell.optics.width):
                raise ArmError(f"{a.photo} is {image.shape[1]}x{image.shape[0]}, the overhead camera takes {cell.optics.width}x{cell.optics.height}")
        else:
            image, joints = _live(cell)
        white = washed_out(image, cell.look(image.shape, joints))
        if white > 0.25:
            print(f"warning: {white:.0%} of the table is washed out; bricks lying there may be missed", file=sys.stderr)
        shift = cell.plate_shift(image)
        if shift is None:
            print("warning: the plate can't be seen clearly, so the overhead camera's place is not checked", file=sys.stderr)
        elif out_of_place(shift):
            print(f"warning: THE OVERHEAD CAMERA, THE PLATE OR THE TABLE HAS MOVED: the plate is seen {shift[0] * 1000:.0f} mm and "
                  f"{math.degrees(shift[1]):+.1f} deg from where it was calibrated. Every place in this list is off by about as much", file=sys.stderr)
        seen = sorted(cell.bricks(image, joints), key=lambda s: (round(float(s.xy[1]) / 0.04), float(s.xy[0])))
        doubts = cell.left_over(image, seen, joints)
        stock = as_list(seen, cell.usable(seen))
    except (ArmError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{len(stock)} loose bricks: {summary(stock)}")
    for i, b in enumerate(stock):
        note = [f"{n}: {w}" for n, w in b.get("why", {}).items()] + [f"take {', '.join(map(str, v))} first" for v in b.get("after", {}).values()]
        note += ["arms take turns"] if b.get("turns") else []
        print(f"  {i:2d} {b['colour']:7s}{b['studs'][1]}x{b['studs'][0]} at ({b['xy'][0] * 100:6.1f}, {b['xy'][1] * 100:6.1f}) cm  "
              f"{' '.join(b['arms']) or '-':6s}{'; '.join(note)}")
    for d in sorted(doubts, key=lambda d: d["colour"] is None):
        what = f"MISSED? something {d['colour']}" if d["colour"] else "an object"
        print(f"warning: {what} at ({d['xy'][0] * 100:.1f}, {d['xy'][1] * 100:.1f}) cm, {d['size'][0] * 1000:.0f} x {d['size'][1] * 1000:.0f} mm: {d['why']}", file=sys.stderr)
    if a.doubts:
        Path(a.doubts).write_text(json.dumps(doubts, indent=1), encoding="utf-8")
    if a.out:
        Path(a.out).write_text(json.dumps(stock, indent=1), encoding="utf-8")
    if a.picture and not cv2.imwrite(a.picture, draw(image, cell, stock, joints, doubts=doubts)):
        print(f"error: can't write {a.picture}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
