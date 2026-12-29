"""The collision map and its guard, on the two arms as they stand in the room."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from urcell import collision as C
from urcell.arm import Arm, LimitError, MotionError
from urcell.kinematics import flange_pose
from urcell.stream import Streamer, limit_step


def base(x, y, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:2, :2], T[:2, 3] = [[c, -s], [s, c]], [x, y]
    return T


HOME = {"left": np.radians([-3.5, -90, 0, -90, 0, 90]), "right": np.radians([-17.57, -90.06, 0.07, -90.61, -0.02, -180.69])}
START = {"left": np.radians([71.08, -69.91, 10.91, -66.41, -87.90, 90.22]), "right": np.radians([-72.1, -101.8, -60.5, -96.6, 90.4, -234.2])}


@pytest.fixture
def scene():
    tools = {"left": C.Tool(0.1506, np.array([-0.084, 0.009, 0.064])),
             "right": C.Tool(0.1482, np.array([0.010, 0.084, 0.060]))}
    pole = ("the camera pole", np.array([[0.25, -0.60, -0.7], [0.24, -0.54, 1.55]]), 0.055)
    return C.Scene({"left": base(0.942, -0.296, -90.9), "right": base(-0.442, -0.330, 108)}, tools, [pole])


def toward(scene, name, target, q, steps=60):
    """Joints that bring this arm's fingertips to a point in the room, however they get there."""
    q = q.copy()
    tip = lambda k: (scene.bases[name] @ flange_pose(k) @ [0, 0, scene.tools[name].tip, 1])[:3]
    for _ in range(steps):
        e = np.asarray(target) - tip(q)
        J = np.column_stack([(tip(q + d) - tip(q)) / 1e-5 for d in 1e-5 * np.eye(6)])
        q += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e), -0.1, 0.1)
    return q


def test_the_distance_between_lines_matches_brute_force():
    a, b = np.random.default_rng(0).normal(size=(2, 200, 2, 3))
    a[0, 1] = a[0, 0]                                    # a point
    b[1] = a[1] + [0, 0, 1]                              # parallel
    s = np.linspace(0, 1, 60)[:, None]
    p, q = (x[:, :1] + s * (x[:, 1:] - x[:, :1]) for x in (a, b))
    brute = np.linalg.norm(p[:, :, None] - q[:, None], axis=3).min((1, 2))
    d = C.segment_distance(a, b)
    assert np.all(d <= brute + 1e-9) and np.all(brute - d < 0.06)


def test_joints_match_the_kinematics(scene):
    for q in (HOME["left"], START["right"]):
        c = C.capsules(q, C.Tool(0.15, np.zeros(3)), np.eye(4))[0]
        assert np.allclose(c[8, 0], flange_pose(q)[:3, 3])
        assert np.allclose(c[9, 1], (flange_pose(q) @ [0, 0, 0.14, 1])[:3])


def test_homes_and_the_way_to_work_are_clear(scene):
    for n in HOME:
        other = "left" if n == "right" else "right"
        assert scene.trouble({n: C.line(HOME[n], START[n]), other: HOME[other]}, C.PLAN_GAP, every=True) is None


def test_two_grippers_meeting_are_refused(scene):
    meet = {n: toward(scene, n, [0.25, -0.15, 0.3], START[n]) for n in HOME}
    paths = {n: C.line(HOME[n], meet[n]) for n in HOME}
    near = scene.trouble(paths, C.PLAN_GAP, every=True)
    assert near and "left" in near.what and "right" in near.what
    # one at a time: fine while the other stays home, refused once it is in the way
    assert scene.trouble({"left": paths["left"], "right": HOME["right"]}, C.PLAN_GAP, every=True) is None
    assert scene.trouble({"left": paths["left"], "right": meet["right"]}, C.PLAN_GAP, every=True)


def test_timing_does_not_matter(scene):
    """Arms that only miss because one happens to leave first are refused all the same."""
    here = {n: toward(scene, n, [0.25, -0.15, 0.3], START[n]) for n in HOME}
    paths = {"left": C.line(here["left"], HOME["left"]), "right": C.line(HOME["right"], here["right"])}
    n = 50
    timed = {"left": np.vstack([C.line(here["left"], HOME["left"]), np.repeat(HOME["left"][None], n, 0)])[:n],
             "right": np.vstack([np.repeat(HOME["right"][None], n, 0), C.line(HOME["right"], here["right"])])[:n]}
    assert scene.trouble(timed, C.PLAN_GAP) is None
    assert scene.trouble(paths, C.PLAN_GAP, every=True)


def test_the_pole_is_refused(scene):
    q = toward(scene, "right", [0.24, -0.50, 0.5], START["right"])
    near = scene.trouble({"right": C.line(START["right"], q), "left": HOME["left"]}, C.PLAN_GAP, every=True)
    assert near and "pole" in near.what


def test_an_arm_already_too_close_can_back_out_but_not_go_closer(scene):
    q = toward(scene, "right", [0.24, -0.46, 0.5], START["right"])
    out = {"right": C.line(q, START["right"]), "left": HOME["left"]}
    assert scene.nearest({"right": q, "left": HOME["left"]}).gap < C.PLAN_GAP
    assert scene.trouble(out, C.PLAN_GAP, every=True) is None
    closer = toward(scene, "right", [0.24, -0.50, 0.5], q)
    assert scene.trouble({"right": C.line(q, closer), "left": HOME["left"]}, C.PLAN_GAP, every=True)


def test_a_held_brick_counts(scene):
    q = {n: START[n] for n in HOME}
    before = scene.gaps(q)[0].shape[1]
    scene.tools["left"].held = np.array([[-0.1, 0, 0.15], [0.1, 0, 0.15]])
    assert scene.gaps(q)[0].shape[1] > before


class Driven:
    """An arm the guard can read, obeying its commands exactly."""

    def __init__(self, name, q):
        self.name, self.q, self.v, self.rx = name, q.copy(), np.zeros(6), self

    def joints(self): return self.q.copy()
    def getActualQd(self): return self.v
    def isConnected(self): return True


@pytest.mark.parametrize("speed", [0.2, 0.5, 1.0])
def test_a_policy_driving_the_arms_together_is_stopped_in_time(scene, speed):
    """Both arms sent at the same point at full tilt. After the guard trips they brake as the real ones do; they must not touch."""
    arms = {n: Driven(n, START[n]) for n in HOME}
    goal = {n: toward(scene, n, [0.25, -0.15, 0.3], START[n]) for n in HOME}
    guard, dt, tripped, low = C.Guard(scene, arms.values(), None), 0.008, None, 9.0
    for tick in range(4000):
        for n, a in arms.items():
            if tripped is None:
                a.q, a.v = limit_step(a.q, a.v, goal[n], dt, speed, 2.0)
            else:                                        # LATENCY of carrying on, then braking
                late = (tick - tripped) * dt < C.LATENCY
                a.v = a.v if late else np.sign(a.v) * np.maximum(np.abs(a.v) - C.BRAKE * dt, 0)
                a.q = a.q + a.v * dt
        low = min(low, scene.nearest({n: a.q for n, a in arms.items()}).gap)
        if tripped is None:
            try:
                guard.watch()
            except MotionError:
                tripped = tick
        elif all(not a.v.any() for a in arms.values()):
            break
    assert tripped is not None and low > 0.015


def test_moving_apart_never_trips(scene):
    meet = {n: toward(scene, n, [0.25, -0.15, 0.3], START[n]) for n in HOME}
    back = ({n: meet[n] + s * (START[n] - meet[n]) for n in HOME} for s in np.linspace(0, 1, 200))
    close = next(q for q in back if scene.nearest(q).gap > 0.01)           # just clear of each other
    assert scene.nearest(close).gap < C.STOP_GAP
    arms = {n: Driven(n, close[n]) for n in HOME}
    guard = C.Guard(scene, arms.values(), None)
    for _ in range(300):
        for n, a in arms.items():
            a.q, a.v = limit_step(a.q, a.v, START[n], 0.008, 0.5, 2.0)
        guard.watch()


class Raises:
    def __init__(self): self.calls = []
    def watch(self, commanded=None):
        self.calls.append(commanded)
        raise MotionError("stopped to avoid a collision")
    def check_paths(self, paths): raise LimitError("refused")


def test_a_stream_never_sends_the_command_that_trips_the_guard():
    sent = []
    ctl = SimpleNamespace(isProgramRunning=lambda: True, servoJ=lambda *a: sent.append(a) or True)
    m = SimpleNamespace(max_joint_speed=1.0, max_joint_accel=2.0)
    arm = SimpleNamespace(name="left", ctl=ctl, guard=Raises(), joints=lambda: START["left"].copy(), safety_mode=lambda: "NORMAL",
                          cfg=SimpleNamespace(motion=m, min_height=None, tool_length=0.16))
    s = Streamer(arm, 125)
    with pytest.raises(MotionError, match="collision"):
        s.send(START["left"] + 0.1)
    assert not sent and "left" in arm.guard.calls[0]


def test_a_move_in_progress_is_stopped():
    arm = Arm.__new__(Arm)
    stopped = []
    arm.name, arm.sim, arm._moving, arm._deadline, arm.guard = "left", False, "joint", 1e18, Raises()
    arm._ctl = SimpleNamespace(isProgramRunning=lambda: True, stopJ=lambda: stopped.append(1),
                               getAsyncOperationProgressEx=lambda: SimpleNamespace(isAsyncOperationRunning=lambda: True))
    arm.safety_mode = lambda: "NORMAL"
    with pytest.raises(MotionError, match="collision"):
        arm.poll()
    assert stopped and not arm.moving


def test_two_calls_at_the_same_clock_reading_send_no_nonsense(monkeypatch):
    """Windows' clock sent NaN to the left arm on 2026-12-23."""
    from urcell import stream
    clock = [0.0]
    monkeypatch.setattr(stream.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(stream.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + max(s, 1e-4)))
    sent = []
    ctl = SimpleNamespace(isProgramRunning=lambda: True, servoJ=lambda *a: sent.append(a[0]) or True)
    m = SimpleNamespace(max_joint_speed=1.0, max_joint_accel=2.0)
    arm = SimpleNamespace(name="left", ctl=ctl, guard=None, joints=lambda: START["left"].copy(), safety_mode=lambda: "NORMAL",
                          cfg=SimpleNamespace(motion=m, min_height=None, tool_length=0.16))
    s = Streamer(arm, 125)
    goal = START["left"] + [0, 0.05, 0, 0, 0, 0]                # the other joints are already there: 0/0
    for i in range(50):
        s._next = min(s._next, clock[0]) if i % 3 == 0 else s._next         # a tick due with no time passed
        s.send(goal)
    assert np.isfinite(sent).all() and sent[-1][1] > sent[0][1]


def test_unknown_positions_count_as_unsafe(scene):
    q = {n: START[n].copy() for n in HOME}
    q["left"][2] = np.nan
    near = scene.trouble(q, C.STOP_GAP)
    assert near is not None and "isn't known" in str(near)


def test_losing_sight_of_the_waiting_arm_stops_the_moving_one(scene):
    from urcell.arm import LinkDropped
    arms = {n: Driven(n, HOME[n]) for n in HOME}
    link = [False]
    arms["right"].isConnected = lambda: link[0]
    arms["right"].joints = lambda: link.__setitem__(0, True) or HOME["right"].copy()
    guard = C.Guard(scene, arms.values(), None)
    with pytest.raises(LinkDropped, match="right"):
        guard.watch()
    guard.watch()                                              # back again
    link[0] = False
    guard.check_paths({"left": C.line(HOME["left"], START["left"])})        # before a move it just looks twice


def test_an_arm_never_folds_onto_itself():
    """The left arm pressed on itself in this pose on 2026-12-25, with 69 mm to spare on the map: the old rule asked for 15."""
    from urcell import collision as C
    from urcell.config import load_config
    scene = C.Scene.load(load_config())
    if scene is None:
        pytest.skip("this cell isn't calibrated")
    hit, before = np.radians([-13.72, -129.77, 161.12, -140.29, -62.56, 37.23]), np.radians([3.31, -129.02, 157.74, -119.44, -53.68, 2.41])
    out = np.radians([-3.5, -90, 0, -90, 0, 90])
    alone = scene.alone("left")
    assert alone(hit) and alone(before) and C.folds(np.array([out, hit])) and not C.folds(np.array([hit, out]))

    near = scene.trouble({"left": np.array([out, hit])}, C.PLAN_GAP)
    assert near and "its own" in near.what and scene.trouble({"left": C.line(hit, out)}, C.PLAN_GAP) is None
