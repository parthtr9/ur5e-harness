"""The standard calibration routine: its checks, its order, and what it does when a step fails."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

import test_autocal as TA
import test_manip as M
from urcell import routine as R
from urcell.arm import ArmError
from urcell.autocal import bench_frame
from urcell.calibration import Calibration
from urcell.geometry import apply, inverse, transform
from urcell.vision import BOARD

CAM = transform(np.diag([1.0, -1, -1]), [0.25, -0.4, 1.4])        # overhead camera in the bench frame


def cal(name, turn=0.0, shift=(0, 0, 0), error=1.5):
    """An arm somewhere around the board; shift is a calibration mistake."""
    B = transform(M.rot([0, 0, 1], turn), [0.1, 0.2, 0]) @ TA.B
    cam = bench_frame(B) @ transform(np.eye(3), shift) @ CAM
    return Calibration(name, name, "c", M.OPT, TA.X, B, error, tip=np.array([0, 0, 0.15]),
                       overhead=dict(camera="o", optics=M.OPT, T_base_cam=cam))


def seen(shift=(0, 0, 0)):
    p = apply(inverse(CAM), BOARD.corners * [1, -1, 1] + shift)
    class Straight:                                               # a lens whose pixels are its rays
        @staticmethod
        def rays(uv): return np.column_stack([uv, np.ones(len(uv))])
    return Straight(), np.arange(len(p)), p[:, :2] / p[:, 2:]


def test_arms_that_agree_pass_and_a_shifted_one_fails():
    a, b = cal("left"), cal("right", 180)
    assert R.disagreement_mm(a, b) < 0.01
    assert R.judge({"left": a, "right": b})[0]
    off = cal("right", 180, (0.007, 0, 0))
    assert R.disagreement_mm(a, off) == pytest.approx(7, abs=0.1)
    ok, lines = R.judge({"left": a, "right": off})
    assert not ok and "FAIL" in lines[-1] and "agree" in lines[-1]
    assert not R.judge({"left": cal("left", error=3.5)})[0]


def test_a_moved_board_is_mentioned():
    c = cal("left")
    for shift, expect in (((0, 0, 0), 0), ((0.02, 0, 0), 20)):
        c.overhead["optics"], ids, uv = seen(shift)
        assert R.moved_mm(c, ids, uv) == pytest.approx(expect, abs=0.1)
        ok, lines = R.judge({"left": c}, ids, uv)
        assert ok and any("note" in x for x in lines) is (expect > 0)            # a moved board alone is harmless


def test_a_bumped_overhead_camera_is_noticed_but_a_moved_brick_is_not():
    import cv2
    rng = np.random.default_rng(0)
    wood = cv2.GaussianBlur(rng.integers(60, 220, (720, 1280, 3), np.uint8), (5, 5), 0)
    before = wood.copy()
    before[:200] = 0                                                              # blank outside the table
    brick = wood.copy()
    brick[400:420, 300:500] = (200, 80, 0)
    assert R.table_shift_px(before, brick) < 0.2
    bumped = cv2.warpAffine(wood, np.float32([[1, 0, 3], [0, 1, 0]]), (1280, 720))
    d = R.table_shift_px(before, bumped)
    assert d == pytest.approx(3, abs=0.3)
    assert not R.judge({"left": cal("left")}, shift_px=d)[0]
    assert R.table_shift_px(before, np.zeros_like(wood)) is None


def test_the_boards_taped_sheets_are_not_mistaken_for_a_move(tmp_path):
    c = cal("left")
    c.overhead["optics"], ids, uv = seen((0.005, 0, 0))
    c.corners = BOARD.corners + [0.005, 0, 0]
    assert R.moved_mm(c, ids, uv) == pytest.approx(0, abs=0.01)
    c.overhead["optics"] = M.OPT
    c.save(tmp_path)
    assert np.allclose(Calibration.load("left", tmp_path).corners, c.corners)


@pytest.fixture
def steps(monkeypatch, tmp_path):
    log, results = [], {"views": [0, 0], "touch": None}
    from urcell import gripper, manip_cli

    class Grip:
        def __init__(self, *_): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def state(self): return SimpleNamespace(initialized=False)
        def initialize(self): log.append("init")
        def open(self): log.append("open")

    def auto(cfg, a, c):
        log.append(a.auto)
        if a.auto == "views":
            (tmp_path / f"{a.arm}.json").write_text("new")
            return results["views"].pop(0)

    def touch(cfg, a):
        log.append("touch")
        if results["touch"]:
            raise results["touch"]
    monkeypatch.setattr(gripper, "Gripper", Grip)
    monkeypatch.setattr(manip_cli, "_auto", auto)
    monkeypatch.setattr(manip_cli, "_auto_touch", touch)
    monkeypatch.setattr(R, "DIR", tmp_path)
    monkeypatch.setattr(R, "transit", lambda cfg, name, pose, v: log.append(pose))
    monkeypatch.setattr(R, "Calibration", SimpleNamespace(load=lambda name: SimpleNamespace(overhead=True)))
    (tmp_path / "left.json").write_text("old")
    return SimpleNamespace(log=log, results=results, file=tmp_path / "left.json",
                           cfg=SimpleNamespace(arm=lambda n: SimpleNamespace(gripper="g")))


def test_every_step_in_order_ending_at_home(steps):
    R.one_arm(steps.cfg, "left", 0.25)
    assert steps.log == ["init", "open", "cal_start", "wiggle", "views", "touch", "home"]
    assert steps.file.read_text() == "new"


def test_poor_views_get_one_more_round(steps):
    steps.results["views"] = [1, 0]
    R.one_arm(steps.cfg, "left", 0.25)
    assert steps.log.count("views") == 2 and steps.log[-1] == "home"
    steps.results["views"] = [1, 1]
    with pytest.raises(ArmError, match="two rounds"):
        R.one_arm(steps.cfg, "left", 0.25)


def test_a_failed_step_keeps_the_old_calibration(steps):
    steps.results["touch"] = ArmError("felt nothing")
    with pytest.raises(ArmError, match="felt nothing"):
        R.one_arm(steps.cfg, "left", 0.25)
    assert steps.file.read_text() == "old" and steps.log[-1] == "touch"        # and no further motion
