"""See LEGO from a wrist camera: the stud grid of the baseplate, and loose 2x4 bricks.

Both work on the picture flattened onto the plane where the thing's top lies. Studs are found by their round
outline: every edge pixel votes for a centre one stud radius away on either side, so shading doesn't matter.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from .vision import Optics, VisionError

PITCH = 0.008                # m between studs
BRICK = 0.0096               # m, a brick's height without studs
STUD = 0.0017                # m, a stud's height
STUD_RADIUS = 0.0024
SCALE = 0.00025              # m per pixel of the flattened picture
BLUE = ((92, 70, 40), (125, 255, 255))
# OpenCV hue (0-180), saturation, brightness; red wraps round. The table's wood is hue 5-20 with saturation up to about 110.
COLOURS = {
    "blue": (BLUE,),
    "red": (((0, 165, 60), (6, 255, 255)), ((172, 130, 60), (180, 255, 255))),
    "orange": (((7, 180, 120), (17, 255, 255)),),
    "yellow": (((18, 140, 110), (32, 255, 255)),),
    "brown": (((2, 100, 50), (17, 180, 195)),),           # darker than the wood, which is the same hue
    "green": (((36, 80, 35), (88, 255, 255)),),
    "white": (((0, 0, 170), (180, 38, 255)),),
    "black": (((0, 0, 0), (180, 255, 50)),),
}


def colour_mask(hsv: np.ndarray, colour: str) -> np.ndarray:
    return np.bitwise_or.reduce([cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in COLOURS[colour]])


def flatten(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, centre, z: float, half: float, yaw: float = 0.0):
    """(picture, u, v): the table plane at height z, seen square on, x along yaw. u, v: where each pixel comes from."""
    n, st = 2 * int(round(half / SCALE)) + 1, 16
    e = (np.arange(0, n + st, st) - n // 2) * SCALE
    X, Y = np.meshgrid(e, e)
    c, s = math.cos(yaw), math.sin(yaw)
    P = np.column_stack([centre[0] + c * X.ravel() - s * Y.ravel(), centre[1] + s * X.ravel() + c * Y.ravel(), np.full(X.size, z)])
    d = (P - T_table_cam[:3, 3]) @ T_table_cam[:3, :3]
    if d[:, 2].min() < 0.03:
        raise VisionError("the camera can't see that spot from here")
    want, f = d[:, :2] / d[:, 2:], np.array([optics.fx, optics.fy])
    uv = want * f + [optics.cx, optics.cy]
    for _ in range(25):                                   # undo the lens
        r = optics.rays(uv)
        uv = uv + (want - r[:, :2] / r[:, 2:]) * f
    k = np.arange(n, dtype=np.float32) / st
    a, b = np.meshgrid(k, k)
    m = cv2.remap(uv.reshape(*X.shape, 2).astype(np.float32), a, b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(image, m[..., 0], m[..., 1], cv2.INTER_CUBIC), m[..., 0], m[..., 1]


@dataclass
class Grid:
    """Stud (col, row) is at origin + 8 mm * (col, row) turned by yaw, table frame."""
    origin: np.ndarray
    yaw: float
    studs: int               # how many were used
    spread: float            # m, how far a stud typically is from the fitted grid
    size: float              # measured over true stud spacing

    def at(self, col: float, row: float) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.origin + PITCH * np.array([c * col - s * row, s * col + c * row])


def _votes(grey: np.ndarray, seen: np.ndarray) -> np.ndarray:
    n, rad = len(grey), STUD_RADIUS / SCALE
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    g = np.hypot(gx, gy)
    local = cv2.GaussianBlur(g * seen, (0, 0), 24) / (cv2.GaussianBlur(seen, (0, 0), 24) + 1e-3)
    w = np.minimum(g / (local + 1), 3) * seen
    y, x = np.nonzero(w > 0.6)
    u, v, w = gx[y, x] / g[y, x], gy[y, x] / g[y, x], w[y, x]
    out = np.zeros(n * n)
    for s in (1, -1):
        a, b = np.rint(x + s * rad * u).astype(int), np.rint(y + s * rad * v).astype(int)
        k = (a >= 0) & (a < n) & (b >= 0) & (b < n)
        out += np.bincount(b[k] * n + a[k], w[k], n * n)
    return cv2.GaussianBlur(out.reshape(n, n).astype(np.float32), (0, 0), 2.2)


def find_studs(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, guess: Grid, near: tuple[float, float], z: float,
               half: float = 0.045) -> Grid:
    """The white plate's stud grid around stud `near` = (col, row). guess numbers the studs, so it must be within half
    a stud; z: height of the stud tops. Refuses unless the studs form one regular grid of the right size."""
    c0 = guess.at(*near)
    flat, u, v = flatten(image, optics, T_table_cam, c0, z, half, guess.yaw)
    hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]
    white = ((hsv[..., 1] < 75) & (hsv[..., 2] > 50) & (u > 4) & (u < w - 5) & (v > 4) & (v < 0.56 * h)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((61, 61), np.uint8))
    seen = cv2.erode(white, np.ones((7, 7), np.uint8), borderValue=0).astype(np.float32)
    if seen.mean() < 0.15:
        raise VisionError("the baseplate isn't in view")
    grey = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    votes = _votes(grey, seen)
    top = (votes == cv2.dilate(votes, np.ones((19, 19), np.uint8))) & (votes > 0.45 * np.percentile(votes[seen > 0], 99)) & (seen > 0)
    top[:3], top[-3:], top[:, :3], top[:, -3:] = False, False, False, False
    p = []
    for y, x in zip(*np.nonzero(top)):
        k = votes[y - 2:y + 3, x - 2:x + 3]
        k = k - k.min()
        p.append((x + (k * np.arange(-2, 3)).sum() / k.sum(), y + (k * np.arange(-2, 3)[:, None]).sum() / k.sum()))
    p = np.array(p).reshape(-1, 2)
    best, step = {}, PITCH / SCALE
    if len(p):
        for s in np.argsort(np.linalg.norm(p - len(flat) / 2, axis=1))[:60:3]:        # walk from stud to stud
            idx, todo = {int(s): (0, 0)}, deque([int(s)])
            while todo:
                i = todo.popleft()
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    d = np.linalg.norm(p - p[i] - [a * step, b * step], axis=1)
                    j = int(np.argmin(d))
                    if d[j] < 5 and j not in idx:
                        idx[j] = (idx[i][0] + a, idx[i][1] + b)
                        todo.append(j)
            if len(idx) > len(best):
                best = idx
    if len(best) < 25:
        raise VisionError(f"only {len(best)} studs found where the baseplate should be")
    q, I = (p[list(best)] - len(flat) // 2) * SCALE, np.array(list(best.values()), float)
    keep = np.ones(len(q), bool)
    for _ in range(6):                                    # turn, size and place of the grid, without the odd ones out
        a = np.column_stack([I[keep], np.ones(keep.sum())])
        A = np.vstack([np.column_stack([a[:, 0], -a[:, 1], a[:, 2], 0 * a[:, 2]]), np.column_stack([a[:, 1], a[:, 0], 0 * a[:, 2], a[:, 2]])])
        m = np.linalg.lstsq(A, np.r_[q[keep, 0], q[keep, 1]], rcond=None)[0]
        fit = np.column_stack([m[0] * I[:, 0] - m[1] * I[:, 1] + m[2], m[1] * I[:, 0] + m[0] * I[:, 1] + m[3]])
        off = np.linalg.norm(q - fit, axis=1)
        keep = off < max(0.0005, 2.5 * np.median(off))
    size, turn = math.hypot(m[0], m[1]) / PITCH, math.atan2(m[1], m[0])
    spread = float(np.sqrt((off[keep] ** 2).mean()))
    if keep.sum() < 25 or keep.mean() < 0.6 or abs(size - 1) > 0.05 or abs(turn) > math.radians(4) or spread > 0.0008:
        raise VisionError(f"the studs don't form a clean grid ({keep.sum()} of {len(q)}, size {size:.3f}, "
                          f"turn {math.degrees(turn):.1f} deg, spread {spread * 1000:.2f} mm)")
    # the grid's own numbers -> the plate's: the picture's middle is stud `near`, give or take
    r = np.array([[m[0], -m[1]], [m[1], m[0]]])
    mid = -np.linalg.solve(r, m[2:])                      # fractional index at the picture's middle
    part = np.asarray(near, float) % 1                    # a brick's middle lies between studs
    shift = np.round(mid - part) + part
    if np.abs(mid - shift).max() > 0.40:
        raise VisionError("the studs are half a stud from where the plate was last seen; locate the plate again")
    c, s = math.cos(guess.yaw), math.sin(guess.yaw)
    here = r @ shift + m[2:]                              # where stud `near` really is, from the picture's middle
    yaw = guess.yaw + turn
    g = Grid(np.zeros(2), yaw, int(keep.sum()), spread, size)
    g.origin = c0 + np.array([c * here[0] - s * here[1], s * here[0] + c * here[1]]) - g.at(*near)
    return g


@dataclass
class Loose:
    """A loose brick's middle (table x, y), long axis, and how sharply its outline was matched (1 = as sharp as the best edge)."""
    center: np.ndarray
    yaw: float
    match: float
    colour: str | None = None
    studs: tuple[int, int] = (4, 2)

    def __post_init__(self):
        self.studs = tuple(self.studs)


class Seen(NamedTuple):
    """A loose brick as seen from above: roughly where, which way its long side points, and what it is."""
    xy: np.ndarray
    colour: str | None = None
    yaw: float | None = None
    studs: tuple[int, int] = (4, 2)


def find_brick_2x4(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, rough, z: float = 0.0, studs=(4, 2),
                   half: float = 0.032, colour: str = "blue") -> Loose:
    """The brick nearest rough = (x, y), lying on height z. Its known outline is slid over the picture's edges,
    so a reflection on top or a visible side doesn't pull it off."""
    length, width = (n * PITCH - 0.0002 for n in studs)
    flat, u, v = flatten(image, optics, T_table_cam, rough, z + BRICK, half)
    hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(colour_mask(hsv, colour), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))                 # over reflections
    blobs = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
             if cv2.contourArea(c) * SCALE ** 2 > 0.5 * length * width]
    mid = len(flat) // 2
    if not blobs:
        raise VisionError(f"no {colour} brick there")
    (x, y), (a, b), ang = min((cv2.minAreaRect(c) for c in blobs), key=lambda r: math.hypot(r[0][0] - mid, r[0][1] - mid))
    if a < b:
        a, b, ang = b, a, ang + 90
    if not (0.75 * length < a * SCALE < 1.35 * length and 0.75 * width < b * SCALE < 1.6 * width):
        raise VisionError(f"that isn't a {studs[1]}x{studs[0]} brick: {a * SCALE * 1000:.0f} x {b * SCALE * 1000:.0f} mm")
    lab = cv2.cvtColor(cv2.GaussianBlur(flat, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    gx = [cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) for i in range(3)]
    gy = [cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) for i in range(3)]
    t = np.linspace(-0.46, 0.46, 60)
    L, W = length / SCALE, width / SCALE
    side = np.vstack([np.column_stack([t * L, np.full(60, s * W / 2)]) for s in (1, -1)] +
                     [np.column_stack([np.full(60, s * L / 2), t * W]) for s in (1, -1)])
    normal = np.repeat([[0, 1], [0, 1], [1, 0], [1, 0]], 60, axis=0).astype(float)

    def score(cx, cy, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, s], [-s, c]])
        q, n = (side @ R + [cx, cy]).astype(np.float32), normal @ R
        at = lambda im: cv2.remap(im, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0]
        e = sum(np.abs(at(gx[i]) * n[:, 0] + at(gy[i]) * n[:, 1]) for i in range(3))
        return float(np.mean([np.minimum(k, 150).mean() for k in e.reshape(4, 60)]))

    best = (-1.0, x, y, math.radians(ang))
    for r, st, da in ((8, 2.0, 1.5), (2, 0.5, 0.5), (0.5, 0.125, 0.125)):
        _, x0, y0, a0 = best
        for d in np.radians(np.arange(-3, 3.1) * da):
            for i in np.arange(-r, r + 1e-6, st):
                for j in np.arange(-r, r + 1e-6, st):
                    k = score(x0 + i, y0 + j, a0 + d)
                    if k > best[0]:
                        best = (k, x0 + i, y0 + j, a0 + d)
    s, x, y, a = best
    strongest = float(np.percentile(np.minimum(sum(np.hypot(p, q) for p, q in zip(gx, gy)), 150)[cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0], 97))
    if s < 0.35 * strongest:
        raise VisionError("the brick's outline isn't clear enough from here")
    yaw = (a + math.pi / 2) % math.pi - math.pi / 2
    return Loose(np.asarray(rough, float) + (np.array([x, y]) - mid) * SCALE, yaw, s / strongest, colour, studs)


def loose_bricks(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, studs=(4, 2), colour: str = "blue") -> list[np.ndarray]:
    """Rough (x, y) of every brick of that size lying apart from others, from a camera far above the table."""
    return [s.xy for s in _from_above(image, optics, T_table_cam, studs, colour)]


def _from_above(image, optics, T_table_cam, studs, colour) -> list[Seen]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(colour_mask(hsv, colour), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    length, width = (n * PITCH for n in studs)
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 12:
            continue
        d = optics.rays(c.reshape(-1, 2).astype(float)) @ T_table_cam[:3, :3].T
        if np.any(d[:, 2] > -0.2):
            continue
        p = T_table_cam[:3, 3] + d * ((BRICK - T_table_cam[2, 3]) / d[:, 2])[:, None]
        (x, y), (a, b), turn = cv2.minAreaRect((p[:, :2] * 1000).astype(np.float32))
        turn, a, b = turn + (90 if a < b else 0), max(a, b) / 1000, min(a, b) / 1000
        if abs(a - length) < 0.008 and abs(b - width) < 0.008:
            out.append(Seen(np.array([x, y]) / 1000, colour, math.radians((turn + 90) % 180 - 90), studs))
    return out


def coloured_bricks(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, wanted=(None,), sizes=((4, 2),)) -> list[Seen]:
    """Every loose brick of those sizes. wanted: the colours a design asks for, None for any brick. White and
    black are only looked for if asked for: a lamp's reflection on the wood looks like a white brick (seen 2026-12-24).
    In the order of COLOURS: a place already taken isn't counted again."""
    out: list[Seen] = []
    for colour in [c for c in COLOURS if c in wanted or None in wanted and c not in ("white", "black")]:
        for s in (s for size in sorted(sizes, reverse=True) for s in _from_above(image, optics, T_table_cam, size, colour)):
            if all(np.linalg.norm(s.xy - o.xy) > 0.015 for o in out):
                out.append(s)
    return out
