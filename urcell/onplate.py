"""Find a brick on the plate, among others: one that didn't go on right, or fell there.

find_brick_2x4 (urcell.studs) needs a brick whose colour ends where the brick ends. On a model that isn't so: its neighbours are
often the same colour. But what is built is known, so everything the camera sees of that is left out of the judgement here, and
only the rest has to fit a brick.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from .studs import BRICK, PITCH, STUD, Loose, colour_mask, flatten
from .vision import Optics, VisionError

Box = tuple[np.ndarray, float, float]                     # four corners (table xy) in order round it, height of its underside and top

MM = 0.0005                  # m per pixel here
GOOD = 0.55                  # least score: the share of its colour on the brick, minus the share just beside it, plus how clear its edges are
SHOWN = 0.35                 # of the brick's top, at least, has to be visible beside what is built
PLATE_SATURATION = 75        # below it is plate; the same limit find_studs uses
SPECK = 0.15                 # of a 2x2's top: anything smaller on the plate is no brick


def _painted(hsv: np.ndarray, colour: str) -> np.ndarray:
    """colour_mask, but wider for brown: on the white plate there is no wood it could be mistaken for. Not so deep that dark red counts."""
    mask = colour_mask(hsv, colour)
    return mask | cv2.inRange(hsv, (2, 100, 50), (17, 180, 195)) if colour == "brown" else mask


def box(middle, yaw: float, studs, bottom: float, layers: int = 1, grow: float = 0.0) -> Box:
    a, b = studs[0] * PITCH / 2 + grow, studs[1] * PITCH / 2 + grow
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(middle, float) + np.array([(c * x - s * y, s * x + c * y) for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]), bottom, bottom + layers * BRICK


def pixels(optics: Optics, T_table_cam: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Where the camera sees points of the table frame."""
    d = (np.asarray(points, float) - T_table_cam[:3, 3]) @ T_table_cam[:3, :3]
    want, f = d[:, :2] / np.maximum(d[:, 2:], 0.02), np.array([optics.fx, optics.fy])
    uv = want * f + [optics.cx, optics.cy]
    for _ in range(25):                                   # undo the lens
        r = optics.rays(uv)
        uv = uv + (want - r[:, :2] / r[:, 2:]) * f
    return uv


def shadow(shape, optics: Optics, T_table_cam: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    """1 where one of these stands in the picture, studs included."""
    out = np.zeros(shape[:2], np.uint8)
    for corners, low, high in boxes:
        p = np.vstack([np.column_stack([corners, np.full(4, z)]) for z in (low, high + STUD)])
        cv2.fillConvexPoly(out, cv2.convexHull(np.rint(pixels(optics, T_table_cam, p)).astype(np.int32)), 1)
    return out


def _weights(studs, yaw: float, st: float, foot: np.ndarray, lean: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(on the brick, in a band 1 to 3.5 mm beside it, on its outline), as filters. foot: from the brick to the point below the camera. On the sides
    away from that the brick's own side shows, `lean` wide per m, so the band starts beyond it."""
    a, b = studs[0] * PITCH / 2, studs[1] * PITCH / 2
    r = int((math.hypot(a, b) + 0.010) / st) + 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) * st
    c, s = math.cos(yaw), math.sin(yaw)
    p, q = c * x + s * y, -s * x + c * y
    on = ((np.abs(p) < a - 0.0003) & (np.abs(q) < b - 0.0003)).astype(np.float32)
    beside = np.zeros_like(on)
    for along, across, end, wide, n in ((p, q, a, b, (c, s)), (-p, q, a, b, (-c, -s)), (q, p, b, a, (-s, c)), (-q, p, b, a, (s, -c))):
        side = max(0.0, -float(foot @ np.array(n))) * lean
        side += 0.0005 * (side > 0.0005)
        beside[(along > end + side + 0.001) & (along < end + side + 0.0035) & (np.abs(across) < wide)] = 1
    out = np.maximum(np.abs(p) - a, np.abs(q) - b)
    return on, beside, (np.abs(out) < 0.0006).astype(np.float32)


def find_among(image: np.ndarray, optics: Optics, T_table_cam: np.ndarray, rough, z: float, studs, colour: str,
               built: Sequence[Box], yaw: float = 0.0, reach: float = 0.016) -> Loose:
    """The brick of that colour with its middle within `reach` of rough and its underside at height z, wherever `built` lets it be
    seen. yaw: which way it should lie; it may lie any way. A lower brick of its colour right under an empty place looks just the
    same: only its height tells the two apart."""
    half = reach + math.hypot(*studs) * PITCH / 2 + 0.006
    flat, u, v = flatten(image, optics, T_table_cam, rough, z + BRICK, half, yaw)
    hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
    if (flat.min(axis=2) > 250).mean() > 0.5:
        raise VisionError("the picture is washed out there")
    has = cv2.morphologyEx(_painted(hsv, colour), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))          # over the studs' reflections
    clear = lambda boxes: cv2.remap(shadow(image.shape, optics, T_table_cam, boxes), u, v, cv2.INTER_NEAREST) == 0
    beyond = clear(built)                                 # nothing built there at all, for judging what is beside it
    known = clear([b for b in built if b[2] > z + BRICK / 2]) & (u > 2) & (u < image.shape[1] - 3) & (v > 2) & (v < 0.56 * image.shape[0])
    n = int(2 * half / MM)
    K = cv2.resize(known.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    C = cv2.resize((known & (has > 0)).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    K2 = cv2.resize((known & beyond).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    C2 = cv2.resize((known & beyond & (has > 0)).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    grey = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    e = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)) * (known & (has > 0))
    e = np.minimum(e / max(float(np.percentile(e[known & (has > 0)], 95)), 1.0), 1.0)
    E = cv2.resize(e, (n, n), interpolation=cv2.INTER_AREA)
    c, s = math.cos(yaw), math.sin(yaw)
    foot = np.array([[c, s], [-s, c]]) @ (T_table_cam[:2, 3] - np.asarray(rough, float))
    lean = BRICK / max(T_table_cam[2, 3] - z - BRICK, 0.05)
    if C.sum() * MM ** 2 < SPECK * 4 * PITCH ** 2:
        if K[n // 4:-n // 4, n // 4:-n // 4].mean() < SHOWN:
            raise VisionError("what is built hides that place")
        raise VisionError(f"no {colour} brick there")
    st, turn = half * 2 / n, math.pi / 2 if studs[0] == studs[1] else math.pi
    y, x = np.mgrid[:n, :n].astype(np.float32)
    far = np.hypot(x - (n - 1) / 2, y - (n - 1) / 2) * st

    def score(a: float) -> np.ndarray:
        on, beside, line = _weights(studs, a, st, foot, lean)
        f = lambda m, w: cv2.filter2D(m, cv2.CV_32F, w, borderType=cv2.BORDER_CONSTANT)
        k_on, k_by = f(K, on), f(K2, beside)
        s = f(C, on) / np.maximum(k_on, 1) - np.where(k_by > 0.1 * beside.sum(), f(C2, beside) / np.maximum(k_by, 1), 0.5)
        s += 0.5 * f(E * K, line) / np.maximum(f(K, line), 0.3 * line.sum())               # its edges, where its colour goes on beyond them
        s = s - 8.0 * far                                 # of near equals, the one nearest to its place
        s[(k_on < SHOWN * on.sum()) | (far > reach)] = -9
        return s
    best = (-9.0, 0, 0, 0.0)
    for step, angles in ((6, np.radians(np.arange(0, math.degrees(turn) - 1, 6))), (1, None)):
        for a in angles if angles is not None else best[3] + np.radians(np.arange(-5, 5.1)):
            s = score(float(a))
            j, i = np.unravel_index(int(np.argmax(s)), s.shape)
            if s[j, i] > best[0]:
                best = (float(s[j, i]), i, j, float(a))
    got, i, j, a = best
    if got < GOOD:
        raise VisionError(f"nothing there fits a {studs[1]}x{studs[0]} brick ({got:.2f})")
    c, s = math.cos(yaw), math.sin(yaw)
    d = (np.array([i, j]) - (n - 1) / 2) * st
    a = (a + yaw + turn / 2) % turn - turn / 2
    return Loose(np.asarray(rough, float) + [c * d[0] - s * d[1], s * d[0] + c * d[1]], a, got, colour, studs)


def strays(views: Sequence[tuple[np.ndarray, np.ndarray]], optics: Optics, middle, yaw: float, half: float, z: float,
           built: Sequence[Box]) -> tuple[list[np.ndarray], float]:
    """(where something lies on the plate that isn't built, how much of the free plate was seen). views: (picture, T_table_cam);
    half: half the plate's side; z: height of its studs. A place counts as covered only if every view that shows it says so."""
    n = int(2 * half / 0.001)
    seen, covered, clear = np.zeros((n, n), bool), np.ones((n, n), bool), None
    for image, T in views:
        flat, u, v = flatten(image, optics, T, middle, z, half, yaw)
        ok = (cv2.remap(shadow(image.shape, optics, T, built), u, v, cv2.INTER_NEAREST) == 0) & (u > 4) & (u < image.shape[1] - 5) & (v > 4) & (v < 0.56 * image.shape[0])
        ok &= flat.min(axis=2) < 251                      # washed out: it says nothing
        hsv = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)
        other = ((hsv[..., 1] >= PLATE_SATURATION) | (hsv[..., 2] < 50)).astype(np.uint8)
        small = lambda m: cv2.resize(m.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0.5
        ok, other = small(ok), small(other)
        seen |= ok
        covered &= other | ~ok
    y, x = np.mgrid[:n, :n]
    e = (np.column_stack([x.ravel(), y.ravel()]) - (n - 1) / 2) * (2 * half / n)
    c, s = math.cos(yaw), math.sin(yaw)
    at = np.asarray(middle, float) + e @ np.array([[c, s], [-s, c]])
    under = np.zeros(n * n, bool)
    for corners, _, _ in built:
        a, b, o = corners[1] - corners[0], corners[3] - corners[0], corners[0]
        p, q = (at - o) @ a / (a @ a), (at - o) @ b / (b @ b)
        under |= (p > -0.05) & (p < 1.05) & (q > -0.1) & (q < 1.1)
    free = ~under.reshape(n, n)
    m = cv2.morphologyEx((covered & seen & free).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k, _, st, mid = cv2.connectedComponentsWithStats(m)
    out = [np.asarray(middle, float) + np.array([[c, -s], [s, c]]) @ ((mid[i] - (n - 1) / 2) * (2 * half / n))
           for i in range(1, k) if st[i][4] * 1e-6 > SPECK * 4 * PITCH ** 2]
    return out, float((seen & free).sum() / max(free.sum(), 1))
