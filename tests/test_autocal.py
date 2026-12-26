"""The self-driven calibration, on a kinematic arm starting from the left arm's real pose and scene."""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

import test_manip as M
from urcell import autocal as A
from urcell import calibration as C
from urcell.arm import MotionError
from urcell.geometry import angle_between, inverse, to_pose, transform
from urcell.kinematics import flange_pose
from urcell.vision import find_board

START = np.radians([71.08, -69.91, 10.91, -66.41, -87.90, 90.22])       # 2026-12-23
X = transform(M.rot([0, 0, 1], -90) @ M.rot([1, 0, 0], -38), [-0.10, 0.0, 0.05])
POLE = np.array([0.28, -0.575])
# The board as the real wrist camera saw it from START, on a table made exactly level.
_seen = transform(M.cv2.Rodrigues(np.array([-0.005, -0.0078, 1.2627]))[0], [0.1567, -0.3954, 0.8647])
_b = flange_pose(START) @ X @ _seen
B = transform(M.rot([0, 0, 1], math.degrees(math.atan2(_b[1, 0], _b[0, 0]))) @ np.diag([1.0, -1, -1]), [*_b[:2, 3], 0.0])


def test_bench_frame_matches_the_room():
    """Left arm's base at the board's +x end, pole on the -y side (from the overhead image)."""
    base = inverse(A.bench_frame(B))[:3, 3]
    assert 0.7 < base[0] < 1.1 and -0.5 < base[1] < -0.1 and abs(base[2]) < 1e-9


class Arm:
    def __init__(self, bump_at=None):
        self.q, self.path, self.rx, self.moving, self.n, self.bump_at = START.copy(), [START.copy()], self, False, 0, bump_at
        self.has_control = True

    def joints(self): return self.q.copy()
    def tcp_pose(self): return to_pose(flange_pose(self.q))
    def check_move(self, q, v=None, a=None): pass
    def getActualTCPForce(self): return [0, 0, 60.0 if self.moving and self.n == self.bump_at else 0, 0, 0, 0]

    def move_joints(self, q, v, a, wait=True):
        self.q, self.moving, self.n, self.left = np.array(q), True, self.n + 1, 2
        self.path.append(self.q)

    def poll(self):
        self.left -= 1
        self.moving = self.left > 0
        return self.moving

    def stop(self): self.moving = False


class Cam:
    optics = M.OPT

    def __init__(self, arm): self.arm = arm

    def frame(self):
        old, M.B_TRUE = M.B_TRUE, B
        try:
            im = M.render(flange_pose(self.arm.q) @ X, brick_xy=np.array([5.0, 5.0]), ss=1)
        finally:
            M.B_TRUE = old
        return im


def auto(arm):
    got = []
    return A.AutoViews(arm, Cam(arm), np.eye(4), lambda im, v, q: got.append(v), log=lambda s: None, sleep=lambda s: None)


def test_ik():
    q = A.inverse_kinematics(flange_pose(START + 0.2), START)
    assert np.allclose(flange_pose(q), flange_pose(START + 0.2), atol=1e-3)


def test_wiggle_then_views_calibrates_without_prior_geometry():
    arm = Arm()
    a = auto(arm)
    w = a.wiggle()
    assert len(w) >= C.MIN_VIEWS
    assert np.abs(np.array(arm.path) - START).max() <= math.radians(15.01)
    assert np.allclose(arm.q, START)
    first = C.solve(w, M.OPT)
    assert np.linalg.norm(first.T_flange_cam[:3, 3] - X[:3, 3]) < 0.02
    ws = A.Workspace(first.T_flange_cam, first.T_base_board, A.Zones(POLE), START, 0.2)
    assert ws.problem(START, START) is None
    route = A.choose_route(ws, A.candidates(ws, M.OPT), 18, START)
    assert len(route) >= 12
    arm.path.clear()
    v = a.run(ws, route)
    assert np.allclose(arm.q, START)                 # back out of the overhead camera's way
    s = C.solve(w + v, M.OPT)
    assert np.linalg.norm(s.T_flange_cam[:3, 3] - X[:3, 3]) < 0.0015
    assert s.table_error_mm < 1.5
    # the true geometry, not the estimate it planned with, stays clear along every path
    truth = A.Workspace(X, B, A.Zones(POLE, pole_radius=0.10, clearance=0.10, other_arm_x=-0.12, other_arm_high_x=0.20,
                                      people_y=0.27, ceiling=1.22), START, 0.2)
    stops = [START, *arm.path]
    assert all(truth.problem(p, q) is None for p, q in zip(stops, stops[1:]))
    tilts = [angle_between(p.T_base_flange, q.T_base_flange) for p in v for q in v]
    assert math.degrees(max(tilts)) > 45


def test_zones_refuse_the_pole_table_and_other_arm():
    T = inverse(A.bench_frame(B))
    tool = A.tool_spheres(X, 0.2)
    here = (T @ flange_pose(START))[:2, 3]
    assert "pole" in A.Zones(here).violation(START, T, tool)
    assert "table" in A.Zones(POLE, clearance=0.9).violation(START, T, tool)
    assert "other arm" in A.Zones(POLE, other_arm_x=here[0]).violation(START, T, tool)
    assert "high" in A.Zones(POLE, ceiling=0.8).violation(START, T, tool)


def test_a_bump_stops_everything():
    arm = Arm(bump_at=3)
    with pytest.raises(MotionError, match="felt"):
        auto(arm).wiggle()


def test_a_dropped_link_stops_then_finishes_the_same_move():
    from urcell.arm import LinkDropped

    class Dropping(Arm):
        drops = 1

        def poll(self):
            if self.drops:
                self.drops -= 1
                self.stop()
                raise LinkDropped("dropped")
            return super().poll()
    goal = START + 0.1
    arm = Dropping()
    auto(arm).move(goal)
    assert np.allclose(arm.q, goal) and arm.n == 2
    arm.drops = 9
    with pytest.raises(MotionError, match="keeps dropping"):
        auto(arm).move(START)
