"""RealSense colour frames, the ChArUco board, and finding a coloured brick.

No depth images are used. The board gives the table plane and the brick's height
is known, so a pixel's ray meets the brick's top face at one point. That avoids
stereo depth noise, which on a 17 mm wide brick is as large as the brick.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .arm import ArmError
from .geometry import apply, transform


class VisionError(ArmError):
    pass


# --------------------------------------------------------------------------- lens


@dataclass(frozen=True)
class Optics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    coeffs: tuple[float, ...]      # k1, k2, p1, p2, k3 as the RealSense SDK reports them
    lens: str = "sdk"              # how to read coeffs: sdk | inverse | none. Calibration picks what fits

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> undistorted ray directions (N, 3) with z = 1."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        x0, y0 = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        x, y = x0, y0
        k1, k2, p1, p2, k3 = self.coeffs
        if self.lens == "inverse":             # the coefficients map pixel to ray directly
            r2 = x * x + y * y
            f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                    y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y))
        elif self.lens == "sdk":               # ray to pixel, inverted by iteration, as the SDK does
            for _ in range(20):
                r2 = x * x + y * y
                f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
                x, y = (x0 - dx) / f, (y0 - dy) / f
        return np.column_stack([x, y, np.ones(len(x))])

    def dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def load(d: dict) -> "Optics":
        return Optics(**{**d, "coeffs": tuple(d["coeffs"])})


def exposure_factor(image: np.ndarray, own: bool) -> float | None:
    """What to multiply the exposure by, or None if the image is fine. Judged on the part above the
    gripper: a black gripper fills the rest, and automatic exposure can wash out the table to show it.
    own: we already set the exposure, so too dark is ours to fix as well."""
    top = image[: int(0.54 * image.shape[0])].max(axis=2)
    high = float(np.percentile(top, 90))
    if float((image[: len(top)].min(axis=2) > 250).mean()) > 0.10:
        return 0.5
    if own and (high < 130 or high > 245):
        return float(np.clip(200 / max(high, 1.0), 0.6, 2.0))
    return None


WHITE = 3300                 # K, the wrist cameras' fixed white balance: every colour limit in studs.py goes with it


class Camera:
    """One RealSense colour stream. frame() always returns an image taken after the call."""

    SETTLE = 1.5      # s for automatic exposure

    def __init__(self, serial: str, width: int = 1280, height: int = 720, fps: int = 15):
        import pyrealsense2 as rs
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.serial, self._pipe, self._fps = serial, rs.pipeline(), fps
        try:
            profile = self._pipe.start(cfg)
        except RuntimeError as e:
            raise VisionError(f"camera {serial} won't start ({e}). Is another program using it?") from None
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        if i.model not in (rs.distortion.inverse_brown_conrady, rs.distortion.none):
            self.close()
            raise VisionError(f"camera {serial}: unexpected lens model {i.model}")
        self.optics = Optics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy, tuple(i.coeffs))
        # a D405 has no separate colour sensor: its colour image is exposed by the stereo module
        d = profile.get_device()
        self._sensor = d.first_depth_sensor() if "D405" in d.get_info(rs.camera_info.name) else None
        self._opt, self._own = rs.option, False
        if self._sensor:
            self._sensor.set_option(self._opt.enable_auto_exposure, 1)
            # Left to itself the white balance turns wood and brown bricks grey within 3 s of opening (measured 2026-12-25; the
            # build failed twice on it). Two values, because one it already has is ignored.
            self._sensor.set_option(self._opt.enable_auto_white_balance, 0)
            for kelvin in (WHITE + 400, WHITE):
                self._sensor.set_option(self._opt.white_balance, kelvin)
                self.latest()
        end = time.monotonic() + self.SETTLE
        while time.monotonic() < end:          # the first frames are overexposed, which thins coloured objects
            self.latest()

    def latest(self) -> np.ndarray:
        """The newest image, possibly one already waiting (for previews)."""
        try:
            f = self._pipe.wait_for_frames(3000).get_color_frame()
        except RuntimeError as e:
            raise VisionError(f"camera {self.serial}: {e}") from None
        return np.asanyarray(f.get_data()).copy()

    def frame(self) -> np.ndarray:
        """An image exposed after this call, with the exposure corrected first if the table is washed out."""
        im = self._fresh()
        for _ in range(8 if self._sensor else 0):
            k = exposure_factor(im, self._own)
            if k is None:
                break
            now = self._sensor.get_option(self._opt.exposure)
            new = float(np.clip(now * k, 100, 33000))
            if self._own and abs(new - now) < 50:
                break
            self._sensor.set_option(self._opt.enable_auto_exposure, 0)
            self._sensor.set_option(self._opt.exposure, round(new))
            self._own = True
            for _ in range(3):                  # the change takes a few frames to show
                self.latest()
            im = self._fresh()
        return im

    def _fresh(self) -> np.ndarray:
        """Drop what was queued, then two whole periods."""
        t0 = time.monotonic()
        while True:
            t = time.monotonic()
            im = self.latest()
            if time.monotonic() - t0 > 2.5 / self._fps and time.monotonic() - t > 0.2 / self._fps:
                return im

    def close(self) -> None:
        try:
            if getattr(self, "_own", False):
                self._sensor.set_option(self._opt.enable_auto_exposure, 1)
            if getattr(self, "_sensor", None):
                self._sensor.set_option(self._opt.enable_auto_white_balance, 1)
            self._pipe.stop()
        except RuntimeError:
            pass

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- board


@dataclass(frozen=True)
class Board:
    """The printed 9 x 6 board. Its frame: origin at a corner, z = 0 on the paper."""
    across: int = 9
    down: int = 6
    square: float = 0.050
    marker: float = 0.037

    def cv(self) -> cv2.aruco.CharucoBoard:
        return cv2.aruco.CharucoBoard((self.across, self.down), self.square, self.marker,
                                      cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))

    @property
    def corners(self) -> np.ndarray:
        """Inner chessboard corners (40, 3), indexed by id."""
        return self.cv().getChessboardCorners().astype(float)

    @property
    def pages(self) -> np.ndarray:
        """Which of the four taped-together sheets each corner is printed on: 0 (top left) to 3."""
        i = np.arange((self.across - 1) * (self.down - 1))
        return (i % (self.across - 1) >= 5) + 2 * (i // (self.across - 1) >= 3)


BOARD = Board()


@dataclass
class Sighting:
    ids: np.ndarray       # (N,)
    uv: np.ndarray        # (N, 2) pixels
    T_cam_board: np.ndarray
    rms_px: float


def find_board(image: np.ndarray, optics: Optics, min_corners: int = 12, board: Board = BOARD,
               corners: np.ndarray | None = None) -> Sighting:
    """corners: where the corners really are on the paper, if calibration has measured it."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board.cv(), detectorParams=params)
    best = (0, None, None)
    for up in (1, 2, 3) if gray.shape[1] < 900 else (1, 2):     # small markers decode better enlarged
        big = gray if up == 1 else cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        uv, ids, _, _ = detector.detectBoard(big)
        n = 0 if ids is None else len(ids)
        if n > best[0]:
            best = (n, (uv.reshape(-1, 2) + 0.5) / up - 0.5, ids.ravel())
        if n >= 36:
            break
    n, uv, ids = best
    if n < min_corners:
        raise VisionError(f"only {n} board corners visible (need {min_corners})")
    return locate_board(ids, uv, optics, board.corners if corners is None else corners)


def locate_board(ids: np.ndarray, uv: np.ndarray, optics: Optics, corners: np.ndarray) -> Sighting:
    X, rays = corners[ids], optics.rays(uv)
    ok, rv, t = cv2.solvePnP(X, rays[:, :2].copy(), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if ok:
        rv, t = cv2.solvePnPRefineLM(X, rays[:, :2].copy(), np.eye(3), None, rv, t)
    if not ok or t[2, 0] <= 0:
        raise VisionError("board pose is ambiguous")
    T = transform(cv2.Rodrigues(rv)[0], t)
    p = apply(T, X)
    err = (p[:, :2] / p[:, 2:] - rays[:, :2]) * [optics.fx, optics.fy]
    rms = float(np.sqrt((err ** 2).sum(1).mean()))
    off = 1000 * rms / optics.fx * float(p[:, 2].mean())
    if off > 2.5:                       # in mm: sheets taped 2-3 mm out of line are normal and solved for later
        raise VisionError(f"board fits badly ({off:.1f} mm): blurred, bent or partly covered")
    return Sighting(ids, uv, T, rms)


def find_board_steady(camera: Camera, corners: np.ndarray, frames: int = 15) -> Sighting:
    """Average the corners over several frames; for a camera and board that both stand still."""
    seen: dict[int, list] = {}
    for _ in range(frames):
        try:
            s = find_board(camera.latest(), camera.optics, min_corners=8, corners=corners)
        except VisionError:
            continue
        for i, uv in zip(s.ids, s.uv):
            seen.setdefault(int(i), []).append(uv)
    ids = [i for i, v in sorted(seen.items()) if len(v) >= frames // 3]
    if len(ids) < 8:
        raise VisionError(f"only {len(ids)} board corners seen reliably (need 8)")
    return locate_board(np.array(ids), np.array([np.median(seen[i], axis=0) for i in ids]), camera.optics, corners)


# --------------------------------------------------------------------------- brick


@dataclass(frozen=True)
class Brick:
    length: float = 0.192
    width: float = 0.017
    body_height: float = 0.019     # without studs
    height: float = 0.021
    hsv_low: tuple[int, int, int] = (92, 90, 40)       # blue; the edges mix with white paper
    hsv_high: tuple[int, int, int] = (125, 255, 255)


BLUE_BRICK = Brick()


@dataclass
class BrickPose:
    center: np.ndarray     # (x, y) in the plane frame, m
    yaw: float             # long axis, rad, in (-pi/2, pi/2]
    length: float          # as measured, m
    width: float
    outline: np.ndarray    # pixels, for drawing


def trim_to_core(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Each blob cut back to pixels at least half as strong as its middle. The paper's black squares look faintly
    blue beside the brick; half strength is also where the brick's own edge lies, against white or black."""
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 40:
            continue
        box = np.s_[y:y + h, x:x + w]
        blob = np.pad((label[box] == i).astype(np.uint8), 1)
        depth = cv2.distanceTransform(blob, cv2.DIST_L2, 3)[1:-1, 1:-1]
        on = depth > 0
        px = hsv[box].astype(float)
        core = px[depth >= 0.6 * depth.max()]
        # the strong half of the middle: shallow blobs have weak pixels there too
        s, v = np.percentile(core[:, 1], 70), np.percentile(core[:, 2], 70)
        hue = np.median(core[core[:, 1] >= np.median(core[:, 1])][:, 0])
        keep = on & (px[..., 1] >= 0.5 * s) & (px[..., 2] >= 0.5 * v) & (np.abs(px[..., 0] - hue) <= 10)
        out[box][keep] = 255
    return out


def regain_glare(hsv: np.ndarray, mask: np.ndarray, reach: float = 0.15) -> np.ndarray:
    """Give a long blob back the ends that a lamp's reflection washed out: they keep the brick's hue and stay less
    grey than white paper. Looks only straight along the blob, within its width, up to `reach` of its length."""
    out = mask.copy()
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < 40:
            continue
        middle, (a, b), ang = cv2.minAreaRect(c)
        if max(a, b) < 3 * min(a, b):
            continue
        size = (a * (1 + 2 * reach), b) if a > b else (a, b * (1 + 2 * reach))
        strip, blob = np.zeros_like(mask), np.zeros_like(mask)
        cv2.fillPoly(strip, [np.round(cv2.boxPoints((middle, size, ang))).astype(np.int32)], 255)
        cv2.drawContours(blob, [c], -1, 255, -1)
        hue, sat, val = np.median(hsv[blob > 0], axis=0)
        px = hsv.astype(float)
        pale = (np.abs(px[..., 0] - hue) <= 8) & (px[..., 1] >= 0.2 * sat) & (px[..., 2] >= 0.8 * val)
        grown = blob | (strip & (pale * np.uint8(255)))
        label = cv2.connectedComponents(grown)[1]
        out[np.isin(label, np.unique(label[blob > 0]))] = 255
    return out


def brick_line(image: np.ndarray, optics: Optics, T_level_cam: np.ndarray, start: np.ndarray, out: np.ndarray,
               reach: tuple[float, float], brick: Brick = BLUE_BRICK, even: float = 0.003) -> tuple[np.ndarray, float]:
    """The brick's middle line: (unit direction, how far it passes to the left of start). The plane frame's z = 0 is the
    brick's top; start and out say where it should be. Only slices from reach[0] to reach[1] m along it that show its
    whole width count, so an end that a reflection, a cable or the arm hides does no harm."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v, u = np.nonzero(cv2.inRange(hsv, np.array(brick.hsv_low), np.array(brick.hsv_high)))
    d = optics.rays(np.column_stack([u, v]).astype(float)) @ T_level_cam[:3, :3].T
    d, n = d[d[:, 2] < -0.2], np.array([-out[1], out[0]])
    p = T_level_cam[:2, 3] - (T_level_cam[2, 3] / d[:, 2])[:, None] * d[:, :2] - start
    along, across = p @ out, p @ n
    near = np.abs(across) < 0.03
    along, across = along[near], across[near]
    x, mid, wide = [], [], []
    for a in np.arange(reach[0], reach[1], 0.008):
        y = across[np.abs(along - a) < 0.006]
        if len(y) > 4:
            x.append(a), mid.append((y.min() + y.max()) / 2), wide.append(np.ptp(y))
    x, mid, wide = map(np.array, (x, mid, wide))
    if len(x):
        good = (wide > 0.7 * brick.width) & (wide < 1.6 * brick.width) & (np.abs(wide - np.median(wide)) < even)
        x, mid = x[good], mid[good]
    if len(x) < 6 or np.ptp(x) < 0.05:
        raise VisionError("can't see enough of the brick's whole width")
    slope, at0 = np.polyfit(x, mid, 1)
    if np.abs(mid - slope * x - at0).max() > 0.003:
        raise VisionError("the brick doesn't look straight")
    t = out + slope * n
    return t / np.linalg.norm(t), float(at0)


def bridge_glare(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Join two blobs that a lamp's reflection in the middle of the brick has split: in one line, equally wide, and
    everything between them pale and at least as bright. The caller still checks the size of the whole."""
    out = mask.copy()
    blobs = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) >= 40]
    for i, a in enumerate(blobs[:40]):
        for b in blobs[i + 1:40]:
            both = np.vstack([a, b])
            middle, size, ang = cv2.minAreaRect(both)
            wa, wb = (min(cv2.minAreaRect(c)[1]) for c in (a, b))
            if min(size) > 1.25 * max(wa, wb) or min(wa, wb) < 0.6 * max(wa, wb) or max(size) < 3 * min(size):
                continue
            ends, whole = np.zeros_like(mask), np.zeros_like(mask)
            cv2.drawContours(ends, [a, b], -1, 255, -1)
            cv2.fillPoly(whole, [cv2.convexHull(both)], 255)
            gap = (whole > 0) & (cv2.dilate(ends, np.ones((3, 3), np.uint8)) == 0)
            sat, val = np.median(hsv[ends > 0], axis=0)[1:]
            px = hsv[gap].astype(float)
            if not len(px) or np.mean((px[:, 1] <= sat) & (px[:, 2] >= 0.9 * val)) >= 0.85:
                out |= whole
    return out


def find_brick(image: np.ndarray, optics: Optics, T_plane_cam: np.ndarray, brick: Brick = BLUE_BRICK,
               length_tol: float = 0.06, width_max: float = 0.030, on_table=None,
               glare: bool = True, cut_ok: bool = False) -> BrickPose:
    """Find the brick lying on z = 0 of the plane frame. Refuses unless exactly one blob has its size.
    on_table: says whether a centre (x, y) is on the table; anything elsewhere is ignored.
    glare: recover washed-out ends; off for far views, where the brick's edges blur into white paper.
    cut_ok: the brick may run out of the picture."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(brick.hsv_low), np.array(brick.hsv_high))
    k = 3 if image.shape[1] < 900 else 5
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))      # drop colour fringes along cables
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(trim_to_core(hsv, mask), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if glare:
        mask = regain_glare(hsv, bridge_glare(hsv, mask))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found, near = [], []
    h, w = mask.shape
    for c in contours:
        if cv2.contourArea(c) < 40:
            continue
        uv = c.reshape(-1, 2).astype(float)
        d = optics.rays(uv) @ T_plane_cam[:3, :3].T
        s = (brick.body_height - T_plane_cam[2, 3]) / d[:, 2]
        if np.any(d[:, 2] > -0.2) or np.any(s <= 0):
            continue                                   # looks past the table
        p = T_plane_cam[:2, 3] + s[:, None] * d[:, :2]
        (cx, cy), (a, b), ang = cv2.minAreaRect(p.astype(np.float32) * 1000)
        if a < b:
            a, b, ang = b, a, ang + 90
        yaw = (math.radians(ang) + math.pi / 2) % math.pi - math.pi / 2
        pose = BrickPose(np.array([cx, cy]) / 1000, yaw, a / 1000, b / 1000, c)
        if on_table and not on_table(pose.center):
            continue
        cut = uv.min() <= 1 or uv[:, 0].max() >= w - 2 or uv[:, 1].max() >= h - 2
        near.append((abs(pose.length - brick.length), pose))
        if (cut_ok or not cut) and abs(pose.length / brick.length - 1) <= length_tol and pose.width <= width_max:
            found.append(pose)
    if len(found) == 1:
        return found[0]
    if found:
        raise VisionError(f"{len(found)} blobs look like the brick; clear the others away")
    hint = ""
    if near:
        p = min(near, key=lambda x: x[0])[1]
        hint = f" (closest blob: {p.length * 1000:.0f} x {p.width * 1000:.0f} mm)"
    raise VisionError(f"the {brick.length * 1000:.0f} mm brick isn't fully in view{hint}")
