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
# OpenCV hue (0-180), saturation, brightness; red wraps round. For the wrist cameras, measured through both 2026-12-25 (middle, and the
# range most of it lies in): wood hue 10-24, saturation up to 119; brown 10-17, 154-169, brightness 102-145; yellow through the right
# one 14-18, 229, brightness 158-204, so only brightness tells it from brown; red under the lamp down to saturation 134.
COLOURS = {
    "blue": (BLUE,),
    "red": (((0, 125, 55), (8, 255, 255)), ((170, 125, 55), (180, 255, 255))),
    "orange": (((7, 180, 120), (17, 255, 255)),),
    "yellow": (((13, 145, 152), (34, 255, 255)),),
    "brown": (((8, 124, 45), (20, 255, 151)),),           # deeper and darker than the wood, which is the same hue
    "green": (((36, 80, 35), (88, 255, 255)),),
    "white": (((0, 0, 170), (180, 38, 255)),),
    "black": (((0, 0, 0), (180, 255, 50)),),
}


# On the table, close up, a brick is told by how it differs from the wood right beside it: the logarithm of brick over wood, as
# (lightness, red minus green, blue minus green), from .. to. Fixed limits fail there: the wood differs from place to place, and the
# picture's brightness too. Measured on 98 pictures of both wrist cameras, 2026-12-25 (5% .. 95% of the pixels, red minus green):
# wood -0.04 .. 0.04, brown 0.15 .. 0.35, yellow 0.21 .. 0.33 (blue minus green -2.7 .. -1.1), red 0.93 .. 1.9, blue -3.6 .. -2.6.
BESIDE_WOOD = {
    "brown": ((-1.3, 0.095, -1.0), (-0.12, 0.46, 0.25)),
    "red": ((-2.2, 0.55, -1.2), (0.3, 3.0, 1.2)),
    "yellow": ((-1.6, 0.095, -4.0), (0.5, 0.60, -0.80)),
    "blue": ((-2.2, -5.0, 0.2), (0.3, -0.9, 2.0)),
}


def on_wood_mask(flat: np.ndarray, colour: str) -> np.ndarray:
    """Where a square of the table shows that colour. Most of the square has to be bare wood."""
    if colour not in BESIDE_WOOD:
        return colour_mask(cv2.cvtColor(flat, cv2.COLOR_BGR2HSV), colour)
    lg = np.log(cv2.GaussianBlur(flat, (0, 0), 1.5).astype(np.float32) + 4)
    f = np.dstack([lg.sum(2) / 3, lg[..., 2] - lg[..., 1], lg[..., 0] - lg[..., 1]])
    f -= np.median(f.reshape(-1, 3), axis=0).astype(np.float32)
    lo, hi = BESIDE_WOOD[colour]
    return cv2.inRange(f, lo, hi)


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
    seen = on_wood_mask(flat, colour) if z < BRICK / 4 else colour_mask(hsv, colour)            # higher up it stands on the plate
    mask = cv2.morphologyEx(seen, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))                 # over reflections
    blobs = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
             if cv2.contourArea(c) * SCALE ** 2 > 0.5 * length * width]
    mid = len(flat) // 2
    if not blobs:
        raise VisionError(f"no {colour} brick there")
    # seen from beside, the brick's own side shows too: it sticks out towards the camera's foot by this much
    foot = T_table_cam[:2, 3] - np.asarray(rough, float)
    side_seen = foot * BRICK / (T_table_cam[2, 3] - z) / SCALE
    (x, y), (a, b), ang = min((cv2.minAreaRect(c) for c in blobs), key=lambda r: math.hypot(*(np.array(r[0]) - side_seen / 2 - mid)))
    x, y, extra = x - side_seen[0] / 2, y - side_seen[1] / 2, float(np.linalg.norm(side_seen)) * SCALE
    if a < b:
        a, b, ang = b, a, ang + 90
    if not (0.75 * length < a * SCALE < 1.35 * length + extra and 0.75 * width < b * SCALE < 1.6 * width + extra):
        raise VisionError(f"that isn't a {studs[1]}x{studs[0]} brick: {a * SCALE * 1000:.0f} x {b * SCALE * 1000:.0f} mm")
    lab = cv2.cvtColor(cv2.GaussianBlur(flat, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    gx = [cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) for i in range(3)]
    gy = [cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) for i in range(3)]
    t = np.linspace(-0.46, 0.46, 60)
    L, W = length / SCALE, width / SCALE
    side = np.vstack([np.column_stack([t * L, np.full(60, s * W / 2)]) for s in (1, -1)] +
                     [np.column_stack([np.full(60, s * L / 2), t * W]) for s in (1, -1)])
    normal = np.repeat([[0, 1], [0, 1], [1, 0], [1, 0]], 60, axis=0).astype(float)

    maps = [cv2.merge([gx[i], gy[i]]) for i in range(3)]

    def scores(cx, cy, yaw):
        """For many places (cx, cy) at one angle."""
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, s], [-s, c]])
        q, n = side @ R, normal @ R
        u, v = (q[:, 0] + cx[:, None]).astype(np.float32), (q[:, 1] + cy[:, None]).astype(np.float32)
        e = 0
        for im in maps:
            g = cv2.remap(im, u, v, cv2.INTER_LINEAR)
            e = e + np.abs(g[..., 0] * n[:, 0] + g[..., 1] * n[:, 1])
        return np.minimum(e, 150).reshape(-1, 4, 60).mean(2).mean(1)

    best = (-1.0, x, y, math.radians(ang))
    for r, st, da in ((8, 2.0, 1.5), (2, 0.5, 0.5), (0.5, 0.125, 0.125)):
        _, x0, y0, a0 = best
        i, j = (k.ravel() for k in np.meshgrid(np.arange(-r, r + 1e-6, st), np.arange(-r, r + 1e-6, st), indexing="ij"))
        for d in np.radians(np.arange(-3, 3.1) * da):
            of = scores(x0 + i, y0 + j, a0 + d)
            k = int(np.argmax(of))
            if of[k] > best[0]:
                best = (float(of[k]), x0 + float(i[k]), y0 + float(j[k]), a0 + d)
    s, x, y, a = best
    strongest = float(np.percentile(np.minimum(sum(np.hypot(p, q) for p, q in zip(gx, gy)), 150)[cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0], 97))
    if s < 0.35 * strongest:
        raise VisionError("the brick's outline isn't clear enough from here")
    yaw = (a + math.pi / 2) % math.pi - math.pi / 2
    return Loose(np.asarray(rough, float) + (np.array([x, y]) - mid) * SCALE, yaw, s / strongest, colour, studs)


# ------------------------------------------------------------------------------------------- all bricks, from above

STEP = 0.001                 # m per pixel of the table seen from above
# A brick's colour is judged against the wood right around it, so lamps and exposure mostly cancel out: the logarithm of
# brick over wood, as (lightness, red minus green, blue minus green), and how far from it a pixel may be.
AGAINST_WOOD = {             # middle, and how far off either way. Measured 2026-12-25; red and blue go far
    # out because their dark channels are near black, where a little light changes a lot. Orange and green are only guesses
    "brown": ((-0.52, 0.29, -0.06), (0.26, 0.15, 0.22)),
    "red": ((-1.15, 1.85, 0.60), (0.85, 1.15, 1.20)),
    "blue": ((-0.95, -1.40, 1.00), (0.55, 1.00, 0.70)),
    "yellow": ((-0.20, 0.07, -1.20), (0.35, 0.24, 0.90)),
    "orange": ((-0.60, 0.60, -0.95), (0.55, 0.30, 0.65)),
    "green": ((-0.85, -1.10, -0.50), (0.60, 0.75, 0.42)),
}


def _around(mask: np.ndarray, optics: Optics, T_table_cam: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of the table plane (corners, m) with everything the mask shows, and enough around it that nothing in there changes if the
    rest is left out: the wood is averaged over 12 cm (_against_wood)."""
    rims = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not rims:
        return None
    rim = np.vstack([cv2.convexHull(r)[:, 0] for r in rims]).astype(float)
    d = optics.rays(rim) @ T_table_cam[:3, :3].T
    if d[:, 2].max() > -0.2:
        return None
    p = T_table_cam[:2, 3] + d[:, :2] * ((z - T_table_cam[2, 3]) / d[:, 2])[:, None]
    return p.min(0) - 0.20, p.max(0) + 0.20


def from_above(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, z: float = BRICK, part=None):
    """(picture, origin, sees): the whole table plane at height z seen square on, STEP per pixel. Pixel (0, 0) is at origin.
    sees(mask) does the same to a mask of the camera's picture. part: only between these two corners (m), pixel for pixel the same: the
    whole plane is 10 million pixels, the tabletop one."""
    h, w = image.shape[:2]
    edge = np.array([(u, v) for u in np.linspace(0, w - 1, 9) for v in np.linspace(0, h - 1, 9)])
    d = optics.rays(edge) @ T_table_cam[:3, :3].T
    d = d[d[:, 2] < -0.2]
    if not len(d):
        raise VisionError("this camera doesn't look down on the table")
    foot = T_table_cam[:2, 3]
    p = foot + d[:, :2] * ((z - T_table_cam[2, 3]) / d[:, 2])[:, None]
    lo, hi = np.maximum(p.min(0), foot - 1.6), np.minimum(p.max(0), foot + 1.6)
    n, st = np.ceil((hi - lo) / STEP).astype(int), 16
    if part is not None:                                  # on the same grid, also for what is shrunk to a quarter
        a, b = (np.floor((np.asarray(part[0]) - lo) / STEP / st).astype(int) * st).clip(0), np.ceil((np.asarray(part[1]) - lo) / STEP / st).astype(int) * st
        lo, n = lo + a * STEP, np.minimum(b, n) - a
    X, Y = np.meshgrid(lo[0] + np.arange(0, n[0] + st, st) * STEP, lo[1] + np.arange(0, n[1] + st, st) * STEP)
    q = (np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)]) - T_table_cam[:3, 3]) @ T_table_cam[:3, :3]
    want, f = q[:, :2] / np.maximum(q[:, 2:], 1e-3), np.array([optics.fx, optics.fy])
    uv = want * f + [optics.cx, optics.cy]
    for _ in range(25):                                   # undo the lens
        r = optics.rays(uv)
        uv = uv + (want - r[:, :2] / r[:, 2:]) * f
    a, b = np.meshgrid(np.arange(n[0], dtype=np.float32) / st, np.arange(n[1], dtype=np.float32) / st)
    m = cv2.remap(uv.reshape(*X.shape, 2).astype(np.float32), a, b, cv2.INTER_LINEAR)
    outside = (m[..., 0] < 0) | (m[..., 0] > w - 1) | (m[..., 1] < 0) | (m[..., 1] > h - 1)

    def sees(mask):
        out = cv2.remap(mask.astype(np.uint8), m[..., 0], m[..., 1], cv2.INTER_NEAREST) > 0
        return out & ~outside
    return cv2.remap(image, m[..., 0], m[..., 1], cv2.INTER_LINEAR), lo, sees


def _against_wood(flat: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(every pixel against the wood around it, as in AGAINST_WOOD; where there is wood around it at all)."""
    lg = np.log(cv2.GaussianBlur(flat, (0, 0), 0.8).astype(np.float32) + 4)
    warm = lg[..., 2] - lg[..., 0]                        # wood is redder than grey, though less than a red brick; blue isn't
    bright = float(np.percentile(lg[use].mean(1), 60)) if use.any() else 0.0
    wood = use & (warm > -0.06) & (warm < 0.75) & (flat.min(2) < 235) & (lg.sum(2) / 3 > bright - 0.9)
    small = lambda a: cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 0.030 / STEP / 4)
    size, bg = (flat.shape[1], flat.shape[0]), None
    for _ in range(3):
        w = wood.astype(np.float32)
        share = blur(small(w))
        bg = cv2.resize(blur(small(lg * w[..., None])) / (share[..., None] + 1e-4), size, interpolation=cv2.INTER_LINEAR)
        wood = wood & (np.abs((lg - bg).sum(2) / 3) < 0.25)     # without the bricks themselves
    near = cv2.resize(share, size, interpolation=cv2.INTER_LINEAR) > 0.2
    d = lg - bg
    return np.dstack([d.sum(2) / 3, d[..., 2] - d[..., 1], d[..., 0] - d[..., 1]]), near


def _is_colour(rel: np.ndarray, flat: np.ndarray, colour: str) -> np.ndarray:
    if colour in AGAINST_WOOD:
        mid, tol = (np.array(x, np.float32) for x in AGAINST_WOOD[colour])
        return cv2.inRange(rel, (mid - tol).astype(np.float64), (mid + tol).astype(np.float64)) > 0
    return colour_mask(cv2.cvtColor(flat, cv2.COLOR_BGR2HSV), colour) > 0


def _outline(studs, deg: float, sides: bool = False):
    """Weights that score a brick lying at that angle: 1 on it, against a thin band just outside. sides: the four bands apart."""
    a, b = studs[0] * PITCH / STEP, studs[1] * PITCH / STEP
    r = int(math.hypot(a, b) / 2) + 6
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    u, v = c * x + s * y, -s * x + c * y
    on = ((np.abs(u) < a / 2 - 0.5) & (np.abs(v) < b / 2 - 0.5)).astype(np.float32)
    ends = [((k * u > a / 2 + 1.5) & (k * u < a / 2 + 4.5) & (np.abs(v) < b / 2)).astype(np.float32) for k in (1, -1)]
    long = [((k * v > b / 2 + 1.5) & (k * v < b / 2 + 4.5) & (np.abs(u) < a / 2)).astype(np.float32) for k in (1, -1)]
    if sides:
        return on / on.sum(), [e / e.sum() for e in ends + long]
    band = sum(ends + long)
    return on / on.sum() - band / band.sum()


def _fit(m: np.ndarray, outlines, at=None) -> tuple[float, int, int, float]:
    """The best place for one of these outlines, (degrees, weights), in a map: (score, x, y, degrees). at: only within 4 px of there."""
    best = (-9.0, 0, 0, 0.0)
    for deg, w in outlines:
        k = cv2.filter2D(m, cv2.CV_32F, w, borderType=cv2.BORDER_CONSTANT)
        x0, y0 = 0, 0
        if at is not None:
            x0, y0 = max(at[0] - 4, 0), max(at[1] - 4, 0)
            k = k[y0:at[1] + 5, x0:at[0] + 5]
        y, x = np.unravel_index(int(np.argmax(k)), k.shape)
        if k[y, x] > best[0]:
            best = (float(k[y, x]), int(x) + x0, int(y) + y0, float(deg))
    return best


WHOLE = {(4, 2): 0.78, (2, 2): 0.70}       # least score of a brick in full view (seen: 0.84 and 0.83 up); half of one under an arm gets up to 0.75


def _like(rel: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """0 to 1: how much each pixel is of the colour found at the seeds rather than wood. The camera smears colour over a few
    pixels, so a fixed limit eats a brick's edge; halfway between brick and wood is where the edge really is."""
    core = cv2.erode(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    core = core if core.sum() > 20 else seed
    green = rel[..., 0] - (rel[..., 1] + rel[..., 2]) / 3
    lg = np.dstack([green + rel[..., 1], green, green + rel[..., 2]])
    if np.median(lg[core], 0).min() < -1.2:               # red and blue are nearly black in some channel: halfway in light is far
        lg = np.exp(np.minimum(lg, 1.0)) - 1              # from halfway in its logarithm, which would make the brick too small
    v = np.dstack([lg.sum(2) / 3, 2 * (lg[..., 0] - lg[..., 1]), 2 * (lg[..., 2] - lg[..., 1])])       # a shadow is no other colour: count colour double
    c = np.median(v[core], 0)
    t = (v @ c) / float(c @ c)
    off = np.linalg.norm(v - t[..., None] * c, axis=2) / float(np.linalg.norm(c))
    return (np.clip((t - 0.5) / 0.3 + 0.5, 0, 1) * (t < 2.0) * (off < 0.8)).astype(np.float32)


def _bricks_in(seeds: np.ndarray, rel: np.ndarray | None) -> list[tuple]:
    """((x, y) px, degrees, studs, score) of every separate 2x4 or 2x2 of one colour. seeds: pixels surely of that colour."""
    full, out, g = 4 * 2 * (PITCH / STEP) ** 2, [], 24
    k, labels, st, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    angles = {(4, 2): [(d, _outline((4, 2), d)) for d in range(0, 180, 6)], (2, 2): [(d, _outline((2, 2), d)) for d in range(0, 90, 6)]}
    for i in range(1, k):
        x, y, w, h, area = st[i]
        if area < 0.08 * full or max(w, h) > 100:
            continue
        x0, y0, x1, y1 = max(x - g, 0), max(y - g, 0), min(x + w + g, seeds.shape[1]), min(y + h + g, seeds.shape[0])
        at = (slice(y0, y1), slice(x0, x1))
        mine = labels[at] == i
        m = mine.astype(np.float32) if rel is None else _like(rel[at], mine)
        while m.sum() > 0.2 * full:
            tries = []
            for studs in angles:
                s = _fit(m, angles[studs])
                s = _fit(m, [(d, _outline(studs, d)) for d in np.arange(s[3] - 4, s[3] + 4.1, 2.0)], s[1:3])
                tries.append((*s, studs))
            score, cx, cy, deg, studs = max(tries)
            on, sides = _outline(studs, deg, True)
            share = lambda k: float(cv2.filter2D(m, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)[cy, cx])
            if score < WHOLE[studs] or max(map(share, sides)) > 0.6:      # not filled, or it goes on: no brick, or two that touch
                break
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            yy, xx = np.mgrid[:m.shape[0], :m.shape[1]].astype(np.float32)
            u, v = c * (xx - cx) + s * (yy - cy), -s * (xx - cx) + c * (yy - cy)
            under = (np.abs(u) < studs[0] * 4 + 4) & (np.abs(v) < studs[1] * 4 + 4)
            dark = rel is not None and max(float(cv2.filter2D((rel[at][..., 0] < -0.7).astype(np.float32), cv2.CV_32F, k,
                                                              borderType=cv2.BORDER_CONSTANT)[cy, cx]) for k in sides) > 0.6
            if (mine & under).any() and not dark:         # not a neighbour that has its own turn, nor one that goes on under something
                out.append(((cx + x0, cy + y0), deg, studs, score))
            m[under] = 0
    return out


def loose_bricks(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, studs=(4, 2), colour: str = "blue") -> list[np.ndarray]:
    """Rough (x, y) of every brick of that size lying apart from others, from a camera far above the table."""
    return [s.xy for s in coloured_bricks(image, optics, T_table_cam, (colour,), (tuple(studs),))]


def coloured_bricks(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, wanted=(None,), sizes=((4, 2),), look=None) -> list[Seen]:
    """Every loose brick of those sizes. wanted: the colours a design asks for, None for any brick. White and
    black are only looked for if asked for: a lamp's reflection on the wood looks like a white brick (seen 2026-12-24).
    look: a mask of the camera's picture, only there (urcell.stock makes one of the table without plate and arms).
    Bricks of one colour that touch each other are left out, and so is what isn't on wood. In the order of COLOURS."""
    flat, lo, sees = from_above(image, optics, T_table_cam, part=None if look is None else _around(look, optics, T_table_cam, BRICK))
    use = sees(np.ones(image.shape[:2], np.uint8) if look is None else look)
    rel, near = _against_wood(flat, use)
    edge = cv2.erode(use.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) > 0
    out: list[tuple[float, np.ndarray, Seen]] = []
    for colour in [c for c in COLOURS if c in wanted or None in wanted and c not in ("white", "black")]:
        for (x, y), deg, studs, score in _bricks_in(_is_colour(rel, flat, colour) & near & use, rel if colour in AGAINST_WOOD else None):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            a, b = studs[0] * PITCH / STEP / 2, studs[1] * PITCH / STEP / 2
            corners = np.rint([(x + i * a * c - j * b * s, y + i * a * s + j * b * c) for i in (-1, 1) for j in (-1, 1)]).astype(int)
            if any(not (0 <= u < use.shape[1] and 0 <= v < use.shape[0] and edge[v, u]) for u, v in corners):
                continue                                  # partly hidden
            half = 180 if studs[0] != studs[1] else 90
            yaw = math.radians((deg + half / 2) % half - half / 2)
            if colour in AGAINST_WOOD:                    # its middle as a whole must have the colour, not just some pixels
                r = 3 if studs == (2, 2) else 4
                if not _is_colour(np.median(rel[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0).reshape(1, 1, 3), flat, colour)[0, 0]:
                    continue
            out.append((score, corners, Seen(lo + np.array([x, y]) * STEP, colour, yaw, studs)))
    taken, keep = np.zeros(use.shape, np.uint8), set()
    for n in sorted(range(len(out)), key=lambda n: -out[n][0]):      # the clearest first: a red brick's edge looks a bit brown
        me = np.zeros_like(taken)
        cv2.fillConvexPoly(me, out[n][1][[0, 1, 3, 2]].astype(np.int32), 1)
        if (me & taken).sum() < 0.2 * me.sum():
            keep.add(n)
            taken |= me
    return [s for n, (_, _, s) in enumerate(out) if n in keep and s.studs in {tuple(k) for k in sizes}]
