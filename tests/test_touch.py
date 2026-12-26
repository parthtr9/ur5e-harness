"""The fingertip touches, on a kinematic arm whose fingers meet a stiff table."""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

import test_autocal as TA
import test_manip as M
from urcell import autocal as A
from urcell import touch as U
from urcell.arm import MotionError
from urcell.calibration import Calibration, CalibrationError
from urcell.geometry import from_pose, inverse, to_pose, transform
from urcell.kinematics import flange_pose

LENGTH = 0.1837
T_FT = transform(np.eye(3), [0, 0, 0.1514])


class Arm:
    """Lines advance 0.2 mm per poll; pressing into the table gives 40 N/mm."""

    def __init__(self, cal, length=LENGTH):
        self.q, self.T, self.rx, self.cal, self.length = TA.START.copy(), flange_pose(TA.START), self, cal, length
        self.goal, self.peak, self.lowest = None, 0.0, 9.0

    def joints(self): return self.q.copy()
    def tcp_pose(self): return to_pose(self.T @ T_FT)

    def press(self):
        up, o = self.cal.T_base_table[:3, 2], self.cal.T_base_table[:3, 3]
        return max(0.0, -float((self.T[:3, 3] + self.T[:3, 2] * self.length - o) @ up))

    def getTimestamp(self):
        self.clock = getattr(self, "clock", 0) + 1
        return self.clock

    def getActualTCPForce(self):
        f = 40_000 * self.press()
        self.peak = max(self.peak, f)
        return [0.3, -2.0, -4.0 + f, 0, 0, 0]

    def move_joints(self, q, v, a, wait=True):
        self.q, self.T, self.goal = np.array(q), flange_pose(q), None

    def move_linear(self, pose, v, wait=True):
        self.goal = (from_pose(pose) @ inverse(T_FT))[:3, 3]
        if wait:
            self.T[:3, 3], self.goal = self.goal, None

    def poll(self):
        if self.goal is None:
            return False
        d = self.goal - self.T[:3, 3]
        n = np.linalg.norm(d)
        if n < 2e-4:
            self.T[:3, 3], self.goal = self.goal, None
            return False
        self.T[:3, 3] += d / n * 2e-4
        return True

    def stop(self): self.goal = None


@pytest.fixture(scope="module")
def scene():
    cal = Calibration("left", "1", "c", M.OPT, TA.X, TA.B, 1.0)
    ws = A.Workspace(TA.X, TA.B, A.Zones(TA.POLE), TA.START, 0.2, U.LIMITS, math.radians(100))
    return cal, ws, U.plan(ws, cal)


def run(cal, ws, route, **kw):
    arm = Arm(cal, **kw)
    return arm, U.Toucher(arm, cal, T_FT, log=lambda s: None, sleep=lambda s: None).run(ws, route)


def test_touches_measure_the_fingers_gently(scene):
    cal, ws, route = scene
    arm, lengths = run(*scene)
    assert U.accept(lengths) == pytest.approx(LENGTH, abs=0.0006)
    assert arm.peak < 30
    assert np.allclose(arm.q, TA.START)
    stops = [TA.START] + [q for s in route for q in s]
    assert all(ws.problem(a, b) is None for a, b in zip(stops, stops[1:]))
    for s in route:
        assert flange_pose(s[-1])[:3, 2] @ cal.T_base_table[:3, 2] < -0.9999


def test_no_table_backs_off(scene):
    cal, ws, route = scene
    arm = Arm(cal, length=0.05)
    with pytest.raises(MotionError, match="without feeling"):
        U.Toucher(arm, cal, T_FT, log=lambda s: None, sleep=lambda s: None).run(ws, route)
    assert (arm.T[:3, 3] - cal.T_base_table[:3, 3]) @ cal.T_base_table[:3, 2] == pytest.approx(U.HOVER, abs=0.002)


def test_disagreeing_touches_are_not_saved():
    with pytest.raises(CalibrationError):
        U.accept([0.183, 0.184, 0.187])
