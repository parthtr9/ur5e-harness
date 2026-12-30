"""Calibration, brick finding and the pick sequence, against rendered images and a kinematic fake arm."""
from types import SimpleNamespace
import contextlib
import functools
import math
from dataclasses import replace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from urcell import calibration as C
from urcell import gripper as G
from urcell import pick as P
from urcell.arm import LimitError, NotReady, Arm
from urcell.config import load_config
from urcell.geometry import angle_between, apply, from_pose, inverse, to_pose, transform
from urcell.kinematics import flange_pose, lowest_point
from urcell.vision import BLUE_BRICK, BOARD, Optics, VisionError, find_board, find_brick

OPT = Optics(1280, 720, 655.0, 654.0, 640.4, 348.8, (-0.055, 0.0615, 0.00034, -0.00005, -0.0213))


def rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(deg))[0]


# Camera tilted 38 deg on a bracket beside the gripper; board on the table, z into the paper.
X_TRUE = transform(rot([0, 0, 1], 1.0) @ rot([1, 0, 0], -38), [0.004, -0.085, 0.045])
B_TRUE = transform(rot([0, 0, 1], 25) @ np.diag([1.0, -1, -1]), [0.35, -0.45, 0.002])
BRICK_BASE = np.array([0.42, -0.60])
BRICK_YAW = math.radians(33)


def project(T_cam, pts, o=OPT):
    p = apply(T_cam, np.asarray(pts, float))
    x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    k1, k2, p1, p2, k3 = o.coeffs
    r2 = x * x + y * y
    f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.column_stack([(x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) * o.fx + o.cx,
                            (y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)) * o.fy + o.cy])


def make_views(n=18, noise=0.15, pose_noise=0.0002, seed=0, corners=None):
    corners = BOARD.corners if corners is None else corners
    rng, views = np.random.default_rng(seed), []
    centre = apply(B_TRUE, np.array([[0.225, 0.15, 0]]))[0]
    while len(views) < n:
        tilt = rot([*rng.normal(size=2), 0], rng.uniform(0, 38))
        R = tilt @ rot([0, 0, 1], rng.uniform(-80, 80)) @ np.diag([1.0, -1, -1])
        cam = transform(R, centre - R[:, 2] * rng.uniform(0.35, 0.6) + rng.normal(size=3) * 0.03)
        uv = project(inverse(cam) @ B_TRUE, corners)
        ids = np.flatnonzero((uv > 8).all(1) & (uv < [1272, 712]).all(1))
        if len(ids) < 16:
            continue
        T = cam @ inverse(X_TRUE)
        T[:3, 3] += rng.normal(size=3) * pose_noise
        views.append(C.View(T, ids, uv[ids] + rng.normal(size=(len(ids), 2)) * noise))
    return views


def test_rays_invert_the_lens():
    uv = np.array([[5.0, 5], [640, 349], [1270, 700], [300, 600]])
    r = OPT.rays(uv)
    assert np.allclose(project(np.eye(4), r), uv, atol=1e-3)


def test_calibration_recovers_camera_and_table():
    s = C.solve(make_views(), OPT)
    assert s.lens == "sdk"
    assert np.linalg.norm(s.T_flange_cam[:3, 3] - X_TRUE[:3, 3]) < 0.0007
    assert math.degrees(angle_between(s.T_flange_cam, X_TRUE)) < 0.1
    assert np.linalg.norm(s.T_base_board[:3, 3] - B_TRUE[:3, 3]) < 0.001
    assert s.table_error_mm < 1.0
    assert abs(s.board_scale - 1) < 0.003


def test_calibration_reports_a_wrong_board_size_and_a_moved_board():
    views = make_views()
    small = [C.View(v.T_base_flange, v.ids, project(inverse(v.T_base_flange @ X_TRUE) @ B_TRUE, 0.98 * BOARD.corners[v.ids]))
             for v in views]
    assert C.solve(small, OPT).board_scale == pytest.approx(0.98, abs=0.002)
    for v in views[9:]:
        v.T_base_flange = transform(np.eye(3), [0.03, 0, 0]) @ v.T_base_flange
    try:
        assert C.solve(views, OPT).table_error_mm > C.GOOD_MM
    except C.CalibrationError:
        pass


def test_misaligned_taped_sheets_are_solved_for():
    """The real board, measured 2026-12-23: sheets 2-3 mm out of line and one turned 1.1 deg."""
    real = C.sheet_corners(np.array([0.0005, -0.0021, -0.019, 0.0004, -0.0030, -0.003, -0.0010, -0.0023, -0.002]))
    s = C.solve(make_views(corners=real), OPT)
    assert np.linalg.norm(s.corners - real, axis=1).max() < 0.0006
    assert np.linalg.norm(s.T_flange_cam[:3, 3] - X_TRUE[:3, 3]) < 0.001
    assert s.table_error_mm < 1.0


def test_too_few_or_identical_views_are_refused():
    v = make_views(12)
    with pytest.raises(C.CalibrationError):
        C.solve(v[:5], OPT)
    assert not C.is_new_view(v[0].T_base_flange, [v[0].T_base_flange])


# --------------------------------------------------------------------------- rendering


@functools.lru_cache(maxsize=2)
def pixel_rays(o, ss):
    """Ray of every pixel of the enlarged image. The lens is smooth, so solve it once at 1:4 and interpolate."""
    n = 4
    u, v = np.meshgrid(np.arange(0, o.width + n, n), np.arange(0, o.height + n, n))
    coarse = o.rays(np.column_stack([u.ravel(), v.ravel()]))[:, :2].reshape(*u.shape, 2).astype(np.float32)
    x, y = np.meshgrid(np.arange(o.width * ss, dtype=np.float32) / ss / n, np.arange(o.height * ss, dtype=np.float32) / ss / n)
    fine = cv2.remap(coarse, x, y, cv2.INTER_LINEAR)
    return np.concatenate([fine, np.ones((*fine.shape[:2], 1), np.float32)], axis=2).reshape(-1, 3)


def render(T_base_cam, brick_xy=BRICK_BASE, yaw=BRICK_YAW, board=True, o=OPT, ss=2):
    """The table, board and a 3D brick (sides included) through the distorted lens."""
    im = np.full((o.height * ss, o.width * ss, 3), (120, 160, 190), np.uint8)
    cam = inverse(T_base_cam)

    def poly(pts, colour):
        uv = (project(cam, pts, o) + 0.5) * ss - 0.5
        cv2.fillPoly(im, [np.round(uv * 16).astype(np.int32)], colour, cv2.LINE_AA, 4)

    table = C.table_frame(B_TRUE)
    if board:
        cb = BOARD.cv()
        poly(apply(B_TRUE, np.array([[-.02, -.02, 0], [.47, -.02, 0], [.47, .32, 0], [-.02, .32, 0]])), (245, 245, 245))
        flat = cb.generateImage((9 * 48, 6 * 48))
        shape = im.shape[:2]
        p = C.on_plane(pixel_rays(o, ss), inverse(B_TRUE) @ T_base_cam) / 0.05 * 48 - 0.5
        warped = cv2.remap(flat, p[:, 0].reshape(shape).astype(np.float32), p[:, 1].reshape(shape).astype(np.float32),
                           cv2.INTER_AREA, borderValue=255)
        inside = ((p > 0) & (p < [431, 287])).all(1).reshape(shape)
        im[inside] = warped[inside][:, None]
    z0 = B_TRUE[2, 3]
    l, w = BLUE_BRICK.length / 2, BLUE_BRICK.width / 2
    a, b = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    ring = [brick_xy + s * l * a + t * w * b for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    low = [np.r_[p, z0] for p in ring]
    top = [np.r_[p, z0 + BLUE_BRICK.body_height] for p in ring]
    for i in range(4):
        j = (i + 1) % 4
        poly([low[i], low[j], top[j], top[i]], (140, 70, 10))
    poly(top, (190, 100, 20))
    return cv2.resize(im, (o.width, o.height), interpolation=cv2.INTER_AREA)


def calib(**kw):
    return replace(C.Calibration("left", "1", "cam", OPT, X_TRUE, B_TRUE, 0.8, tip=np.array([0, 0, 0.19])), **kw)


def base_to_table(xy):
    return (inverse(C.table_frame(B_TRUE)) @ np.r_[xy, B_TRUE[2, 3], 1])[:2]


START = transform(np.diag([1.0, -1, -1]), [0.35, -0.50, 0.45])


def test_board_and_brick_in_a_rendered_image():
    cam = look = P.look_flange(calib(), type("B", (), dict(center=base_to_table(BRICK_BASE), yaw=BRICK_YAW)), START)[0] @ X_TRUE
    im = render(cam)
    b = find_brick(im, OPT, inverse(C.table_frame(B_TRUE)) @ look)
    across = np.array([-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
    assert abs((b.center - base_to_table(BRICK_BASE)) @ across) < 0.0008      # across the jaws: this is what must be right
    assert np.linalg.norm(b.center - base_to_table(BRICK_BASE)) < 0.004
    assert math.degrees(abs(b.yaw - BRICK_YAW)) < 0.5
    centre = apply(B_TRUE, np.array([[0.225, 0.15, 0]]))[0]
    view = transform(np.diag([1.0, -1, -1]), centre + [0, 0, 0.5])
    s = find_board(render(view), OPT)
    assert len(s.ids) >= 30
    assert np.linalg.norm((view @ s.T_cam_board)[:3, 3] - B_TRUE[:3, 3]) < 0.0015


@pytest.mark.parametrize("tilt", P.LOOK_TILTS)
@pytest.mark.parametrize("distance", P.LOOK_DISTANCES)
def test_tilted_looks_stay_exact_across_the_jaws(tilt, distance):
    want = base_to_table(BRICK_BASE)
    for T in P.look_flange(calib(), type("B", (), dict(center=want, yaw=BRICK_YAW)), START, distance, tilt):
        cam = T @ X_TRUE
        b = find_brick(render(cam, board=False), OPT, inverse(C.table_frame(B_TRUE)) @ cam)
        assert abs((b.center - want) @ [-math.sin(BRICK_YAW), math.cos(BRICK_YAW)]) < 0.0008
        assert abs((b.center - want) @ [math.cos(BRICK_YAW), math.sin(BRICK_YAW)]) < 0.008
        assert math.degrees(abs(b.yaw - BRICK_YAW)) < 0.5


def test_an_end_washed_out_by_a_lamp_still_counts():
    """Seen live: the light on one end cut the brick to 180 mm. The paper's white next to it must not be added."""
    want = base_to_table(BRICK_BASE)
    cam = P.look_flange(calib(), type("B", (), dict(center=want, yaw=BRICK_YAW)), START)[0] @ X_TRUE
    T = inverse(C.table_frame(B_TRUE)) @ cam
    im = render(cam)
    a, b = np.array([math.cos(BRICK_YAW), math.sin(BRICK_YAW)]), np.array([-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
    l, w, z = BLUE_BRICK.length / 2, BLUE_BRICK.width / 2 - 0.001, B_TRUE[2, 3] + BLUE_BRICK.body_height
    shine = np.array([np.r_[BRICK_BASE + s * a + t * b, z] for s, t in ((l, w), (l, -w), (l - .018, -w), (l - .018, w))])
    cv2.fillPoly(im, [np.round(project(inverse(cam), shine, OPT)).astype(np.int32)], (200, 160, 130))
    with pytest.raises(VisionError):
        find_brick(im, OPT, T, glare=False)
    got = find_brick(im, OPT, T)
    assert abs(got.length - BLUE_BRICK.length) < 0.005
    assert np.linalg.norm(got.center - want) < 0.004


@pytest.mark.parametrize("colour,ok", (((235, 225, 240), True), ((60, 90, 110), False)))
def test_a_reflection_in_the_middle_is_bridged_but_a_dark_gap_is_not(colour, ok):
    want = base_to_table(BRICK_BASE)
    cam = P.look_flange(calib(), type("B", (), dict(center=want, yaw=BRICK_YAW)), START)[0] @ X_TRUE
    T, im = inverse(C.table_frame(B_TRUE)) @ cam, render(cam, board=False)
    a, b = np.array([math.cos(BRICK_YAW), math.sin(BRICK_YAW)]), np.array([-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
    w, z = BLUE_BRICK.width / 2 + 0.002, B_TRUE[2, 3] + BLUE_BRICK.body_height
    patch = np.array([np.r_[BRICK_BASE + s * a + t * b, z] for s, t in ((.07, w), (.07, -w), (-.04, -w), (-.04, w))])
    cv2.fillPoly(im, [np.round(project(inverse(cam), patch, OPT)).astype(np.int32)], colour)
    if not ok:
        with pytest.raises(VisionError):
            find_brick(im, OPT, T)
        return
    got = find_brick(im, OPT, T)
    assert abs(got.length - BLUE_BRICK.length) < 0.005
    assert abs((got.center - want) @ b) < 0.0008 and math.degrees(abs(got.yaw - BRICK_YAW)) < 0.5


def test_no_brick_or_two_bricks_are_refused():
    cam = P.look_flange(calib(), type("B", (), dict(center=base_to_table(BRICK_BASE), yaw=BRICK_YAW)), START)[0] @ X_TRUE
    T = inverse(C.table_frame(B_TRUE)) @ cam
    with pytest.raises(VisionError, match="isn't fully in view"):
        find_brick(render(cam, brick_xy=BRICK_BASE + [2, 2], board=False), OPT, T)
    one, two = (render(cam, brick_xy=BRICK_BASE + d, board=False) for d in ([0, 0], [0.05, -0.07]))
    hsv = cv2.cvtColor(two, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array(BLUE_BRICK.hsv_low), np.array(BLUE_BRICK.hsv_high)) > 0
    one[blue] = two[blue]
    with pytest.raises(VisionError, match="2 blobs"):
        find_brick(one, OPT, T)


# --------------------------------------------------------------------------- the pick, on a fake arm


class FakeArm:
    """Moves instantly to what it's told; 'joints' stand for the TCP pose, scaled so a wrapped rotation is no big move."""
    K = 0.2

    def __init__(self, T_ft, contact_at=None):
        self.T_ft, self.T, self.path, self.contact_at = T_ft, START.copy(), [], contact_at
        self.ctl, self.rx, self._left, self.force = self, self, 0, 0.0

    def tcp_pose(self): return to_pose(self.T @ self.T_ft)
    def joints(self): return self.tcp_pose() * self.K
    def getInverseKinematics(self, pose, near): return [] if self.contact_at == "noik" else [x * self.K for x in pose]
    def check_move(self, q, v): pass
    def getActualTCPForce(self): return [0, 0, self.force, 0, 0, 0]

    def getTimestamp(self):
        self.clock = getattr(self, "clock", 0) + 1
        return self.clock

    def _to(self, pose):
        self.T = from_pose(pose) @ inverse(self.T_ft)
        self.path.append(self.T.copy())

    def move_joints(self, q, v): self._to(np.asarray(q) / self.K)

    def move_linear(self, pose, v, wait=True):
        self._to(pose)
        self._left = 0 if wait else 3

    def poll(self):
        self._left -= 1
        if self.contact_at == "descent" and self._left == 1:
            self.force = 40.0
        return self._left > 0

    def stop(self): self.force = 0.0


class FakeJaws:
    def __init__(self, arm, cal, brick_there=True):
        self.arm, self.cal, self.there, self.held, self.log = arm, cal, brick_there, False, []

    def _s(self): return G.GripperState(True, G.HOLDING, 650 if self.held else 30, 0)   # "holding" even when empty, as the real one does

    def open(self):
        self.held = False
        self.log.append("open")

    def grasp(self):
        self.log.append("grasp")
        tip = self.arm.T @ np.r_[self.cal.tip, 1]
        d = tip[:2] - BRICK_BASE
        across = abs(d @ [-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
        self.held = self.there and across < 0.0035 and np.linalg.norm(d) < 0.02 and 0 < tip[2] - B_TRUE[2, 3] < 0.012
        return self._s()

    def state(self): return self._s()


class FakeCam:
    def __init__(self, pose): self.pose, self.n = pose, 0

    def frame(self):
        self.n += 1
        return render(self.pose(), board=False, ss=1)


def picker(contact_at=None, there=True, confirm=lambda s: True, cal=None):
    cal = cal or calib()
    over = START.copy()
    over = transform(np.diag([1.0, -1, -1]), [0.35, -0.5, 1.6])
    cal.overhead = dict(camera="o", optics=OPT, T_base_cam=over)
    T_ft = transform(np.eye(3), [0, 0, 0.1514])          # a TCP setting that differs from the real tip
    arm = FakeArm(T_ft, contact_at)
    jaws = FakeJaws(arm, cal, there)
    return P.Picker(arm, FakeCam(lambda: arm.T @ X_TRUE), jaws, cal, T_ft, confirm, overhead=FakeCam(lambda: over),
                    log=lambda s: None, sleep=lambda s: None), arm, jaws


def test_pick_lands_on_the_brick_and_lifts():
    p, arm, jaws = picker()
    r = p.pick()
    assert r.lifted and jaws.log == ["open", "grasp"]
    grasp = arm.path[-2]
    tip = (grasp @ np.r_[p.cal.tip, 1])[:3]
    assert tip[2] - B_TRUE[2, 3] == pytest.approx(P.TIP_CLEARANCE, abs=1e-6)
    assert np.linalg.norm(tip[:2] - BRICK_BASE) < 0.004
    assert grasp[2, 2] < -0.9999                                   # straight down
    jaw = grasp[:3, :3] @ C.jaw_axis(X_TRUE)
    assert abs(jaw[:2] @ [math.cos(BRICK_YAW), math.sin(BRICK_YAW)]) < 0.02   # closes across the width
    assert arm.path[-1][2, 3] - grasp[2, 3] == pytest.approx(P.HOVER, abs=1e-6)
    p.place((0.05, 0.0))
    assert jaws.log[-1] == "open"


@pytest.mark.parametrize("keeps_moving", (False, True))
def test_a_brick_that_moves_after_the_close_look_is_followed_or_refused(keeps_moving):
    """Seen live: a cable dragged the sheet under the brick 6 cm between the close look and the grip."""
    p, arm, jaws = picker()
    across = np.array([-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
    looks = []

    def frame():
        looks.append(1)
        n = len(looks) - 1                                  # 0 is the close look
        d = 0.0 if n == 0 else 0.02 * n if keeps_moving else 0.02
        return render(arm.T @ X_TRUE, brick_xy=BRICK_BASE + d * across, board=False, ss=1)

    p.camera.frame = frame
    if keeps_moving:
        with pytest.raises(P.PickError, match="keeps moving"):
            p.pick()
        assert "grasp" not in jaws.log
        return
    with pytest.raises(P.PickError, match="nothing in the jaws"):     # the fake jaws only know the old place
        p.pick()
    tip = (arm.path[-2] @ np.r_[p.cal.tip, 1])[:2]
    assert abs((tip - BRICK_BASE) @ across - 0.02) < 0.002


@pytest.mark.parametrize("length", (0.192, 0.256, 0.320))
@pytest.mark.parametrize("offset", (0.0, 0.075))
def test_a_washed_out_end_does_not_stop_or_shift_the_pick(monkeypatch, length, offset):
    """Seen live three times: the ceiling light whites out part of the brick in the close look."""
    p, arm, jaws = picker()
    monkeypatch.setitem(globals(), "BLUE_BRICK", replace(BLUE_BRICK, length=length))
    a, b = np.array([math.cos(BRICK_YAW), math.sin(BRICK_YAW)]), np.array([-math.sin(BRICK_YAW), math.cos(BRICK_YAW)])
    z = B_TRUE[2, 3] + BLUE_BRICK.body_height

    def frame():
        cam = arm.T @ X_TRUE
        im = render(cam, board=False, ss=1)
        # a slanting edge, so that part of the glare covers only one side of the brick
        shine = [np.r_[BRICK_BASE + u * a + t * b, z] for u, t in ((length / 2 + .01, .012), (length / 2 + .01, -.012), (.03, -.012), (.01, .012))]
        cv2.fillPoly(im, [np.round(project(inverse(cam), np.array(shine), OPT)).astype(np.int32)], (225, 225, 235))
        return im

    p.camera.frame = frame
    p.measure()
    with contextlib.suppress(P.PickError):
        p.pick(offset)
    assert "grasp" in jaws.log
    d = (min(arm.path, key=lambda T: T[2, 3]) @ np.r_[p.cal.tip, 1])[:2] - BRICK_BASE
    assert abs(d @ b) < 0.002 and abs(abs(d @ a) - offset) < 0.006


@pytest.mark.parametrize("length", (0.192, 0.256, 0.320))
@pytest.mark.parametrize("offset", (0.0, 0.075))
def test_a_brick_of_another_length_is_measured_and_gripped(monkeypatch, length, offset):
    p, arm, jaws = picker()
    monkeypatch.setitem(globals(), "BLUE_BRICK", replace(BLUE_BRICK, length=length))
    p.measure()
    with contextlib.suppress(P.PickError):                 # the fake jaws only close on the middle
        p.pick(offset)
    assert "grasp" in jaws.log and abs(p.spec.length - length) < 0.010
    grasp = min(arm.path, key=lambda T: T[2, 3])
    d = (grasp @ np.r_[p.cal.tip, 1])[:2] - BRICK_BASE
    assert abs(d @ [-math.sin(BRICK_YAW), math.cos(BRICK_YAW)]) < 0.002
    assert abs(abs(d @ [math.cos(BRICK_YAW), math.sin(BRICK_YAW)]) - offset) < 0.006


def test_contact_on_the_way_down_backs_off():
    p, arm, jaws = picker(contact_at="descent")
    with pytest.raises(P.PickError, match="touched something"):
        p.pick()
    assert "grasp" not in jaws.log
    assert np.allclose(arm.path[-1], arm.path[-3], atol=1e-6)


def test_empty_jaws_open_and_back_off():
    p, arm, jaws = picker(there=False)
    with pytest.raises(P.PickError, match="nothing in the jaws"):
        p.pick()
    assert jaws.log == ["open", "grasp", "open"]


def test_pick_refuses_without_ok_calibration_tip_reach_or_consent():
    with pytest.raises(C.CalibrationError, match="calibration error"):
        picker(cal=calib(table_error_mm=6.0))
    with pytest.raises(C.CalibrationError, match="fingertip"):
        picker(cal=calib(tip=None))[0].pick()
    with pytest.raises(LimitError, match="no joint solution"):
        picker(contact_at="noik")[0].pick()
    p, arm, _ = picker(confirm=lambda s: False)
    with pytest.raises(P.PickError, match="cancelled"):
        p.pick()
    assert arm.path == []


# --------------------------------------------------------------------------- gripper, files, identity


class FakePort:
    def __init__(self): self.reg, self.writes, self.grip = {}, [], [1, 0, 0, 2, 2, 2, 2]

    def reset_input_buffer(self): pass
    def close(self): pass

    def write(self, b):
        self.b = b
        if b[1] == 6:
            self.writes.append((int.from_bytes(b[2:4], "big"), int.from_bytes(b[4:6], "big")))

    def read(self, n):
        if self.b[1] == 6:
            return self.b
        g = self.grip.pop(0) if len(self.writes) >= 3 and self.grip else 1
        return G.crc(bytes([1, 3, 12]) + b"".join(v.to_bytes(2, "big") for v in (1, g, 640, 0, 0, 0)))


def test_gripper_waits_through_a_stale_state():
    port = FakePort()
    s = G.Gripper("x", port=port).grasp()
    assert s.holding
    assert port.writes == [(0x101, 30), (0x104, 30), (0x103, 0)]
    with pytest.raises(G.GripperError):
        G.Gripper("x", port=FakePort()).move(1200)


def test_the_gripper_does_not_wait_for_what_is_so_already():
    port = FakePort()
    port.read = lambda n: port.b if port.b[1] == 6 else G.crc(bytes([1, 3, 12]) + b"".join(v.to_bytes(2, "big") for v in (1, 1, port.at.pop(0), 0, 0, 0)))
    port.at = [990]
    assert G.Gripper("x", port=port).open(speed=100).position == 990 and port.writes == []
    port.at = [612, 640, 700, 760, 900]
    assert G.Gripper("x", port=port).open(speed=40, passed=740).position == 760          # on its way, wide enough
    assert port.writes[-1] == (0x103, 1000) and port.at == [900]
    port.at = [1000, 1000, 1000, 800, 612, 612]                                          # twice the same, but from before it moved
    assert G.Gripper("x", port=port).move(0).position == 612


def test_a_brisk_arm_uses_the_highest_acceleration_allowed():
    from urcell.arm import Arm
    arm = Arm.__new__(Arm)
    arm.cfg, arm.brisk = SimpleNamespace(motion=SimpleNamespace(max_joint_accel=2.0, max_linear_accel=1.5)), False
    assert arm._accel("joint", None) is None and arm._accel("linear", 0.4) == 0.4
    arm.brisk = True
    assert arm._accel("joint", None) == 2.0 and arm._accel("linear", None) == 1.5 and arm._accel("linear", 0.4) == 0.4


def test_calibration_file_round_trip(tmp_path):
    c = calib(overhead=dict(camera="o", optics=OPT, T_base_cam=np.eye(4)))
    c.save(tmp_path)
    d = C.Calibration.load("left", tmp_path)
    assert np.allclose(d.T_flange_cam, X_TRUE) and np.allclose(d.tip, c.tip)
    assert d.optics == OPT and d.overhead["optics"] == OPT


def test_swapped_controller_is_refused(repo_config):
    arm = Arm.__new__(Arm)
    arm.cfg, arm.name, arm.host, arm.sim = load_config(repo_config).arm("left"), "left", "x", False
    arm.dash = type("D", (), dict(serial=lambda self: "20220000002"))()
    with pytest.raises(NotReady, match="swapped"):
        arm._check_identity()


def test_floor_check_includes_the_tool():
    q = np.radians([90, -90, 90, -90, -90, 0])                      # tool straight down
    assert flange_pose(q)[2, 2] < -0.99
    bare, _ = lowest_point(q)
    h, name = lowest_point(q, 0.2)
    assert name == "tool tip" and h < bare - 0.1


def test_exposure_is_judged_above_the_gripper():
    from urcell.vision import exposure_factor
    im = np.full((720, 1280, 3), 20, np.uint8)
    im[:390] = 255
    assert exposure_factor(im, False) == 0.5             # washed-out table, black gripper
    im[:390] = 200
    assert exposure_factor(im, True) is None
    im[:390] = 60
    assert exposure_factor(im, False) is None and exposure_factor(im, True) > 1


def test_blue_things_off_the_table_are_ignored():
    T = transform(np.diag([1.0, -1, -1]), [0, 0, 0.6])
    im = np.full((720, 1280, 3), 235, np.uint8)
    f = OPT.fx / (0.6 - 0.019)
    for x in (-0.15, 0.15):
        a = (int(OPT.cx + x * f - 0.0085 * f), int(OPT.cy - 0.096 * f))
        cv2.rectangle(im, a, (int(a[0] + 0.017 * f), int(a[1] + 0.192 * f)), (190, 110, 0), -1)
    with pytest.raises(VisionError, match="2 blobs"):
        find_brick(im, OPT, T)
    assert find_brick(im, OPT, T, on_table=lambda p: p[0] > 0).center[0] == pytest.approx(0.15, abs=0.003)


def test_the_controller_is_never_asked_for_an_unreachable_pose():
    """It killed the control script on 2026-12-23, and with it every later option."""
    from types import SimpleNamespace
    from urcell.kinematics import flange_pose
    from urcell.pick import Picker
    q0 = np.radians([-72.1, -101.8, -60.5, -96.6, 90.4, -234.2])
    asked = []

    def solve(pose, near):
        asked.append(pose)
        return near
    p = Picker.__new__(Picker)
    p.arm = SimpleNamespace(joints=lambda: q0, ctl=SimpleNamespace(getInverseKinematics=solve), check_move=lambda q, v: None)
    p.T_ft, p.v, p.ws = np.eye(4), 0.25, SimpleNamespace(connect=lambda a, b: [b], start=q0, problem=lambda a, b: None)
    far, near = flange_pose(q0), flange_pose(q0 + 0.05)
    far[:3, 3] = [1.5, 0, 0.3]
    with pytest.raises(LimitError, match="out of reach"):
        p._way(far, "look")
    assert not asked
    assert np.allclose(p._way(near, "look")[-1], q0 + 0.05, atol=0.01) and len(asked) == 1
