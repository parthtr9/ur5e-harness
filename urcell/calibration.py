"""Where the wrist camera sits on the flange, and where the table is.

You hand-guide the arm (freedrive button on the pendant) so the wrist camera
sees the board from many angles. Nothing here commands the arm. From the views:

    T_base_flange(i) @ T_flange_cam @ T_cam_board(i) = T_base_board    for every i

T_flange_cam and T_base_board are solved together by minimising the pixel error
of every board corner in every view, plus a small shift and turn for each of the
board's taped-together sheets. The number that matters is table_error:
fit without some views, then use those views to locate board corners on the
table, and compare in mm. That is the error a pick would see.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .arm import ArmError
from .config import REPO_ROOT
from .geometry import angle_between, apply, inverse, transform
from .vision import BOARD, Optics, VisionError, find_board

DIR = REPO_ROOT / "calibration"
MIN_VIEWS = 10
GOOD_MM = 3.0                    # table_error (95th percentile) a pick accepts


class CalibrationError(ArmError):
    pass


@dataclass
class View:
    T_base_flange: np.ndarray
    ids: np.ndarray
    uv: np.ndarray


@dataclass
class Solution:
    T_flange_cam: np.ndarray
    T_base_board: np.ndarray
    lens: str
    rms_px: float
    table_error_mm: float        # 95th percentile over held-out views
    camera_std_mm: float         # uncertainty of the camera's position on the flange
    board_scale: float           # printed size / nominal size, as the arm's own motion measures it
    corners: np.ndarray          # (40, 3) where the corners really are, taped seams included
    used: list[int] = field(default_factory=list)


def _pack(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def _unpack(x):
    return transform(cv2.Rodrigues(np.asarray(x[:3], float))[0], x[3:6])


SHEET_PRIOR = np.tile([0.004, 0.004, 0.03], 3)      # m, m, rad: how far out of line taped sheets usually are
N = 21                                              # camera (6), board (6), sheets 1-3 relative to sheet 0 (3 each)


def sheet_corners(shifts: np.ndarray) -> np.ndarray:
    """Board corners with sheets 1..3 each moved by (dx, dy, turn) about its own centre."""
    P, pages = BOARD.corners, BOARD.pages
    for k in range(3):
        m = pages == k + 1
        dx, dy, a = shifts[3 * k:3 * k + 3]
        c = P[m, :2].mean(0)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        P[m, :2] = (P[m, :2] - c) @ R.T + c + [dx, dy]
    return P


def _residuals(x, views, rays, optics, scale=False):
    X_inv, B = inverse(_unpack(x[:6])), _unpack(x[6:12])
    corners = sheet_corners(x[12:N]) * (x[N] if scale else 1.0)
    out = []
    for v, r in zip(views, rays):
        p = apply(X_inv @ inverse(v.T_base_flange) @ B, corners[v.ids])
        out.append(((p[:, :2] / p[:, 2:] - r[:, :2]) * [optics.fx, optics.fy]).ravel())
    return np.concatenate(out + [x[12:N] / SHEET_PRIOR])


def _initial(views, rays):
    A, C = [], []
    for v, r in zip(views, rays):
        ok, rv, t = cv2.solvePnP(BOARD.corners[v.ids], r[:, :2].copy(), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            A.append(v.T_base_flange)
            C.append(transform(cv2.Rodrigues(rv)[0], t))
    best = None
    for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_DANIILIDIS, cv2.CALIB_HAND_EYE_TSAI):
        try:
            R, t = cv2.calibrateHandEye([a[:3, :3] for a in A], [a[:3, 3] for a in A],
                                        [c[:3, :3] for c in C], [c[:3, 3] for c in C], method=method)
        except cv2.error:
            continue
        if not np.isfinite(R).all() or not np.isfinite(t).all():
            continue
        X = transform(R, t)
        Bs = np.array([a @ X @ c for a, c in zip(A, C)])
        u, _, vt = np.linalg.svd(Bs[:, :3, :3].mean(0))
        B = transform(u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt, np.median(Bs[:, :3, 3], axis=0))
        spread = np.linalg.norm(Bs[:, :3, 3] - B[:3, 3], axis=1).mean()
        if best is None or spread < best[0]:
            best = (spread, np.r_[_pack(X), _pack(B), np.zeros(9)])
    if best is None:
        raise CalibrationError("no starting solution: the views are too alike. Tilt the wrist more between views")
    return best[1]


def _fit(views, rays, optics, x0, scale=False):
    from scipy.optimize import least_squares
    x0 = np.r_[x0[:N], 1.0] if scale else x0[:N]
    return least_squares(_residuals, x0, args=(views, rays, optics, scale), loss="soft_l1", f_scale=1.0,
                         x_scale="jac", max_nfev=200)


def on_plane(rays: np.ndarray, T_plane_cam: np.ndarray, height: float = 0.0) -> np.ndarray:
    """Where rays meet z = height of the plane frame, (N, 2)."""
    d = rays @ T_plane_cam[:3, :3].T
    return T_plane_cam[:2, 3] + ((height - T_plane_cam[2, 3]) / d[:, 2])[:, None] * d[:, :2]


def _held_out_mm(views, rays, optics, x0, folds=4) -> np.ndarray:
    errors = []
    for f in range(folds):
        train = [i for i in range(len(views)) if i % folds != f]
        s = _fit([views[i] for i in train], [rays[i] for i in train], optics, x0).x
        X, B_inv = _unpack(s[:6]), inverse(_unpack(s[6:12]))
        corners = sheet_corners(s[12:])
        for i in range(f, len(views), folds):
            p = on_plane(rays[i], B_inv @ views[i].T_base_flange @ X)
            errors.append(1000 * np.linalg.norm(p - corners[views[i].ids, :2], axis=1))
    return np.concatenate(errors)


def solve(views: list[View], optics: Optics) -> Solution:
    if len(views) < MIN_VIEWS:
        raise CalibrationError(f"{len(views)} views; at least {MIN_VIEWS} are needed")
    fits = []
    for lens in ("sdk", "inverse", "none"):       # the documented reading first; keep it unless another is clearly better
        o = replace(optics, lens=lens)
        rays = [o.rays(v.uv) for v in views]
        r = _fit(views, rays, o, _initial(views, rays))
        fits.append((float(np.sqrt(2 * np.mean(r.fun ** 2))), o, rays, r))
    best = min(fits, key=lambda f: f[0])
    rms, o, rays, r = best if best[0] < 0.9 * fits[0][0] else fits[0]
    if rms > 3.0:
        raise CalibrationError(f"the views don't fit together ({rms:.1f} px). Did the board move, or was the arm "
                               "still moving during a capture?")
    dof = max(1, len(r.fun) - N)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * (r.fun @ r.fun) / dof
    err = _held_out_mm(views, rays, o, r.x)
    scale = _fit(views, rays, o, r.x, scale=True).x[N]
    return Solution(_unpack(r.x[:6]), _unpack(r.x[6:12]), o.lens, rms, float(np.percentile(err, 95)),
                    float(1000 * np.sqrt(np.trace(cov[3:6, 3:6]))), float(scale), sheet_corners(r.x[12:]),
                    list(range(len(views))))


def is_new_view(T: np.ndarray, seen: list[np.ndarray], deg: float = 8.0, dist: float = 0.07) -> bool:
    return all(np.degrees(angle_between(T, s)) >= deg or np.linalg.norm(T[:3, 3] - s[:3, 3]) >= dist for s in seen)


def table_frame(T_base_board: np.ndarray) -> np.ndarray:
    """T_base_table: origin at the board's origin, z up out of the table, x along the base's x."""
    n = T_base_board[:3, 2] * np.sign(T_base_board[2, 2])
    x = np.array([1.0, 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    return transform(np.column_stack([x, np.cross(n, x), n]), T_base_board[:3, 3])


def jaw_axis(T_flange_cam: np.ndarray) -> np.ndarray:
    """Unit vector the jaws close along, in the flange's xy plane.

    In the wrist image the fingers sit left and right at the same height, so it is
    the camera's x axis seen along the tool. Snapped to 90 deg steps when within
    3 deg, since the bracket and gripper bolt to the same pattern.
    """
    a = float(np.degrees(np.arctan2(T_flange_cam[1, 0], T_flange_cam[0, 0])))
    s = 90.0 * round(a / 90.0)
    a = np.radians(s if abs(a - s) <= 3.0 else a)
    return np.array([np.cos(a), np.sin(a), 0.0])


# --------------------------------------------------------------------------- saved result


def away_from_camera(T_flange_cam: np.ndarray) -> np.ndarray:
    """Unit direction in the flange frame, square to the jaws and pointing away from the wrist camera.
    A brick gripped across its width lies along it."""
    x = T_flange_cam[:3, 0] * [1, 1, 0]                # the jaws open along the camera's x
    d = np.cross([0, 0, 1.0], x / np.linalg.norm(x))
    return d if d @ T_flange_cam[:3, 3] < 0 else -d


@dataclass
class Calibration:
    arm: str
    arm_serial: str
    camera: str
    optics: Optics
    T_flange_cam: np.ndarray
    T_base_board: np.ndarray
    table_error_mm: float
    tip: np.ndarray | None = None                 # fingertip centre in the flange frame, m
    overhead: dict | None = None                  # {"camera", "optics", "T_base_cam"}
    corners: np.ndarray | None = None             # the board's corners as measured, its taped sheets included, m

    @property
    def T_base_table(self) -> np.ndarray:
        return table_frame(self.T_base_board)

    def save(self, root: Path = DIR) -> Path:
        d = {k: getattr(self, k) for k in ("arm", "arm_serial", "camera", "table_error_mm")}
        d.update(optics=self.optics.dict(), T_flange_cam=self.T_flange_cam.tolist(),
                 T_base_board=self.T_base_board.tolist(), tip=None if self.tip is None else list(map(float, self.tip)))
        if self.overhead:
            o = self.overhead
            d["overhead"] = dict(camera=o["camera"], optics=o["optics"].dict(), T_base_cam=np.asarray(o["T_base_cam"]).tolist())
        if self.corners is not None:
            d["corners"] = np.asarray(self.corners).round(6).tolist()
        root.mkdir(parents=True, exist_ok=True)
        p = root / f"{self.arm}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        return p

    @staticmethod
    def load(arm: str, root: Path = DIR) -> "Calibration":
        p = root / f"{arm}.json"
        if not p.exists():
            raise CalibrationError(f"{arm} is not calibrated yet. Run: ur calibrate {arm}")
        d = json.loads(p.read_text(encoding="utf-8"))
        o = d.get("overhead")
        return Calibration(d["arm"], d["arm_serial"], d["camera"], Optics.load(d["optics"]), np.array(d["T_flange_cam"]),
                           np.array(d["T_base_board"]), d["table_error_mm"],
                           None if d["tip"] is None else np.array(d["tip"]),
                           o and dict(camera=o["camera"], optics=Optics.load(o["optics"]), T_base_cam=np.array(o["T_base_cam"])),
                           np.array(d["corners"]) if d.get("corners") else None)


def save_view(folder: Path, n: int, image: np.ndarray, T_base_flange: np.ndarray, q) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", image)
    (folder / f"{n:02d}.png").write_bytes(png.tobytes())
    (folder / f"{n:02d}.json").write_text(json.dumps(dict(T_base_flange=T_base_flange.tolist(), q=list(map(float, q)))),
                                          encoding="utf-8")


def load_views(folder: Path, optics: Optics) -> list[View]:
    views = []
    for p in sorted(folder.glob("[0-9][0-9].png")):
        im = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        try:
            s = find_board(im, optics)
        except VisionError:
            continue
        T = np.array(json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["T_base_flange"])
        views.append(View(T, s.ids, s.uv))
    return views
