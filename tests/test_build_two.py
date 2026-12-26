"""Two arms on one plate: a whole build by two fake arms sharing one world, faults, going on afterwards, and the real layout."""
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from test_build import YAW, World
from test_manip import calib
from urcell import build as U
from urcell import build_two as W
from urcell.arm import LimitError, LinkDropped, MotionError
from urcell.config import REPO_ROOT
from urcell.geometry import inverse, transform
from urcell.kinematics import flange_pose
from urcell.pick import TIP_CLEARANCE, Picker
from urcell.studs import STUD, Grid, Loose, Seen

DESIGN = REPO_ROOT / "designs" / "pyramid_two.yaml"
HOME = {"left": np.array([0.45, 0.05]), "right": np.array([-0.25, 0.05])}       # loose bricks, table frame


class FreeScene:
    """Nothing is ever in the way: here the turns alone have to keep the hands apart."""

    def __init__(self):
        self.tools = {n: SimpleNamespace(held=None) for n in HOME}

    def trouble(self, *a, **kw): return None
    def braking(self, state): return state


class Hand(World):
    """One of two arms in the same world: the same plate, the same placed bricks."""

    def __init__(self, name, shared, **kw):
        super().__init__(calib(), transform(np.eye(3), [0, 0, 0.1514]), **kw)
        self.name, self.shared, self.guard, self.there, self.layer = name, shared, None, True, 0
        self.target, self.held, self.mode = np.zeros(2), dict(sunk=0.0), "NORMAL"
        self.placed = shared["placed"]
        shared["arms"][name] = self
        self.T = transform(np.eye(3), self.cal.T_base_table[:3, :3] @ (np.r_[HOME[name], 0.10] - self.tip())) @ self.T

    def over(self): return bool(np.abs(self.cell(self.tip()[:2]) - 15.5).max() < 19)
    def isConnected(self): return True
    def getActualQ(self): return self.joints()
    def getActualQd(self): return np.zeros(6)
    def safety_mode(self): return self.mode
    def _finish(self): self.goal = None

    def where(self):
        if self.over() and any(a.over() for a in self.shared["arms"].values() if a is not self):
            self.shared["both over"].append(self.name)

    def move_joints(self, q, v):
        self.guard.check_paths({self.name: np.array([self.joints(), q])})
        super().move_joints(q, v)
        self.where()
        self._finish()

    def move_linear(self, pose, v, wait=True):
        self.guard.check_paths({self.name: self.joints()})
        super().move_linear(pose, v, wait)
        self.where()
        if wait:
            self._finish()

    def poll(self):
        busy = super().poll()
        if not busy:
            self._finish()
            return False
        self.guard.watch()
        return True

    def stop(self): self._finish()

    def grasp(self, force=30, speed=30):
        x, y, z = self.tip()
        self.closed = True
        self.holding = np.linalg.norm([x, y] - HOME[self.name]) < 0.004 and abs(z - TIP_CLEARANCE) < 0.001
        self.held = dict(sunk=0.0)
        self.shared["log"].append((self.name, self.shared["turns"].plate))
        return self._s()


class HandBuilder(W.TurnBuilder):
    def put(self, brick, T_place):
        self.p.arm.layer, self.p.arm.target = brick.layer, np.array(brick.middle)
        return super().put(brick, T_place)


def world(error=(0.0004, -0.0003)):
    shared = {"placed": [], "arms": {}, "both over": [], "log": [], "looks": []}
    for n in HOME:
        Hand(n, shared, error=error)
    return shared


def crew(shared, folder, resume=False):
    """Everything for one run: (go, builders, notes)."""
    design, who = W.load_shared(DESIGN)
    arms = shared["arms"]
    for a in arms.values():
        a.__dict__.pop("_finish", None)                              # an earlier guard's hook
    guard = W.TwoGuard(FreeScene(), arms.values(), sleep=lambda s: time.sleep(0.0005))
    notes = W.TwoNotes({n: a.cal for n, a in arms.items()}, design, folder / "two.json")
    assert notes.load() == resume
    steps = [k for k in range(6) if k not in notes.done]
    turns = shared["turns"] = W.Turns(design, set(notes.done), steps, guard, lambda n: arms[n].over(), list(arms))
    builders, jobs = {}, {}
    for n, a in arms.items():
        a.guard = guard
        p = Picker(a, None, a, a.cal, a.T_ft, lambda s: True, log=lambda s: None, sleep=lambda s: None)
        b = builders[n] = HandBuilder(p, a.grid, 0.0006)
        b.turns, b.order, b.built = turns, {d: k for k, d in enumerate(design)}, [design[k] for k in sorted(notes.done)]
        b.see_studs, b.nudging = lambda near, a=a: a.grid, a.nudging
        b.see_brick = lambda rough, n=n: shared["looks"].append(n) or Loose(HOME[n], YAW + 0.02, 0.8)
        mine = [k for k in steps if who[k] == n]

        def job(n=n, b=b, mine=mine):
            W.work(b, mine, None if resume else [HOME[n] + 0.002] * len(mine), notes, lambda n, **kw: None, lambda s: None)
            b.look(HOME[n], b.plate.yaw, 0, 0.21, "Away from the plate")
        if mine:
            jobs[n] = job
    return lambda: W.together(jobs, guard), builders, notes


def finished(shared, notes):
    design, _ = W.load_shared(DESIGN)
    assert not shared["both over"] and notes.done == set(range(6))
    assert [tuple(b["mid"]) for b in shared["placed"]] == [b.middle for b in design]                 # in the design's order
    assert all(b["sunk"] == pytest.approx(STUD, abs=1e-5) for b in shared["placed"])
    assert all(a.worst < U.HARD_LIMIT for a in shared["arms"].values())


def failing(b, k, how):
    """Brick k goes wrong at that step of this arm's routine."""
    real, brick = getattr(b, how), b.turns.design[k]

    def step(*a):
        if b.p.arm.layer == brick.layer and np.array_equal(b.p.arm.target, brick.middle):
            raise U.BuildError("made to fail")
        return real(*a)
    setattr(b, how, step)


def test_two_arms_build_the_pyramid(tmp_path):
    shared = world()
    go, _, notes = crew(shared, tmp_path)
    go()
    finished(shared, notes)
    assert sorted(shared["looks"]) == ["left"] * 3 + ["right"] * 3   # every brick looked at once, at the start
    assert len(shared["log"]) == 6                                   # and gripped once


def test_one_fetches_while_the_other_presses(tmp_path):
    shared = world()
    go, b, notes = crew(shared, tmp_path)
    fetched, seen, real, grasp = threading.Event(), [], b["left"].press_top, shared["arms"]["right"].grasp

    def press_top(brick, *a):
        if b["left"].order[brick] == 2:
            seen.append(fetched.wait(10))                            # right gets its second brick meanwhile
        return real(brick, *a)

    def grasps(**kw):
        out = grasp(**kw)
        if sum(n == "right" for n, _ in shared["log"]) == 2:
            fetched.set()
        return out
    b["left"].press_top, shared["arms"]["right"].grasp = press_top, grasps
    go()
    finished(shared, notes)
    assert seen == [True]                                            # it had it before that press was over


@pytest.mark.parametrize("name, k, how, state", [("right", 3, "press_top", "let go"), ("left", 2, "press_top", "let go"),
                                                 ("right", 1, "search", "held")])
def test_one_fails_both_stop_and_the_next_run_goes_on(tmp_path, name, k, how, state):
    shared = world()
    go, b, _ = crew(shared, tmp_path)
    failing(b[name], k, how)
    with pytest.raises(U.BuildError, match="made to fail"):
        go()
    assert not [t for t in threading.enumerate() if t.name in HOME]                                  # both are out
    looks = len(shared["looks"])
    go, b, notes = crew(shared, tmp_path, resume=True)
    assert notes.done == set(range(k)) and notes.arms[name]["hand"][0::2] == (state, k)
    for n, a in shared["arms"].items():
        if a.holding and not notes.arms[n]["hand"]:                  # stopped between gripping and writing it down
            with pytest.raises(U.BuildError, match="nobody wrote down"):
                W.check_hand(b[n], notes)
            a.holding = False                                        # taken out and put back, as it asks
        W.check_hand(b[n], notes)
    go()
    finished(shared, notes)
    assert len(shared["looks"]) == looks                             # nothing is looked at again


def test_an_arm_stopped_while_waiting_stops_the_other(tmp_path):
    shared = world()
    go, b, notes = crew(shared, tmp_path)
    real, right = b["left"].press_top, shared["arms"]["right"]

    def press_top(brick, *a):
        if b["left"].order[brick] == 2:
            for _ in range(2000):
                if right.holding:
                    break
                time.sleep(0.005)
            right.mode = "PROTECTIVE_STOP"
            for _ in range(2000):                                    # it notices on its own, though nothing of it moves
                if b["left"].turns.guard.halt.is_set():
                    break
                time.sleep(0.005)
        return real(brick, *a)
    b["left"].press_top = press_top
    with pytest.raises(MotionError, match="right was stopped while it waited: PROTECTIVE_STOP"):
        go()
    assert notes.done == {0, 1} and notes.arms["left"]["hand"][0] == "let go" and notes.arms["right"]["hand"][0] == "held"


def test_a_cable_plug_is_replaced_by_a_spare(tmp_path):
    from urcell.vision import VisionError
    shared = world()
    _, b, _ = crew(shared, tmp_path)
    right, plug, design = b["right"], HOME["right"] + [-0.10, 0], b["right"].turns.design
    b["right"].turns.guard.drive("right")
    see = right.see_brick

    def look(rough):
        if np.allclose(rough, plug):
            raise VisionError("no brick there")
        return see(rough)
    right.see_brick = look
    assert len(right.look_round(design[1], [plug], [HOME["right"]])) == 1
    with pytest.raises(U.BuildError, match="only 0 of 1"):
        right.look_round(design[1], [plug])


# ------------------------------------------------------------------------------------------- the guard by itself


class LineScene(FreeScene):
    """Arms are points on a line: joint 0."""

    def trouble(self, paths, gap, every=False, slack=0.0):
        if len(paths) < 2:
            return None
        a, b = (np.atleast_2d(p)[:, 0] for p in paths.values())
        d = np.abs(a[:, None] - b[None])
        return "them together" if d.min() < gap and d.min() < d[0, 0] - slack else None


class Dot:
    def __init__(self, name, x):
        self.name, self.q, self.stamp, self.frozen, self.up = name, np.r_[x, np.zeros(5)], 0, False, True
        self.rx = self

    def joints(self): return self.q
    def getActualQ(self): return self.q
    def getActualQd(self): return np.zeros(6)
    def isConnected(self): return self.up
    def _finish(self): pass

    def getTimestamp(self):
        self.stamp += not self.frozen
        return self.stamp


def way(a, b):
    """As dense as the paths real moves are checked on."""
    x = np.linspace(a, b, 60)
    return np.column_stack([x, np.zeros((60, 5))])


def dots():
    a, b = Dot("left", 1.0), Dot("right", 0.0)
    guard = W.TwoGuard(LineScene(), [a, b], sleep=lambda s: time.sleep(0.002))
    guard.drive("left")
    return a, b, guard


def in_thread(guard, name, call):
    out = []

    def run():
        guard.drive(name)
        try:
            out.append(call())
        except Exception as e:
            out.append(e)
    t = threading.Thread(target=run)
    t.start()
    return t, out


def test_a_path_stays_reserved_until_the_move_ends():
    a, b, guard = dots()
    guard.check_paths({"left": way(1.0, 0.5)})
    t, out = in_thread(guard, "right", lambda: guard.check_paths({"right": way(0.0, 0.6)}))
    time.sleep(0.1)
    assert t.is_alive()                                              # left is only on its way to 0.5
    a.q = np.r_[0.9, np.zeros(5)]
    a._finish()                                                      # it stopped early
    t.join(5)
    assert out == [None]


def test_two_that_block_each_other_give_up(monkeypatch):
    monkeypatch.setattr(W, "STUCK", 0.1)
    a, b, guard = dots()
    end = []

    def go(name, *x):                                                # whoever gives up first stops the other, as `together` does
        guard.drive(name)
        try:
            guard.check_paths({name: way(*x)})
            end.append(None)
        except (LimitError, W.Halted) as e:
            guard.fault(f"{name} gave up")
            end.append(e)
    t = threading.Thread(target=go, args=("right", 0.0, 1.2))
    t.start()
    go("left", 1.0, -0.2)
    t.join(5)
    assert len(end) == 2 and any(isinstance(e, LimitError) and "block each other" in str(e) for e in end) and None not in end


def test_an_arm_that_went_quiet_is_not_trusted(monkeypatch):
    monkeypatch.setattr(W, "STALE", 0.05)
    a, b, guard = dots()
    guard.look("right")
    b.frozen = True
    with pytest.raises(LinkDropped, match="stand still"):
        for _ in range(100):
            guard.look("right")
            time.sleep(0.005)
    b.frozen, b.up = False, False
    with pytest.raises(LinkDropped, match="lost sight"):
        guard.look("right")


# ------------------------------------------------------------------------------------------- on paper


def test_the_shared_design_is_the_same_pyramid():
    design, who = W.load_shared(DESIGN)
    assert set(design) == set(U.load_design(REPO_ROOT / "designs" / "pyramid.yaml"))
    assert who == ["left", "right"] * 3
    for k, b in enumerate(design):                                   # never down between two others
        ends = {o.col - b.col for o in design[:k] if o.layer == b.layer and abs(o.col - b.col) == 4}
        assert len(ends) < 2
    with pytest.raises(U.BuildError, match="needs arm"):
        W.load_shared(REPO_ROOT / "designs" / "pyramid.yaml")


def test_bricks_are_shared_out_by_side():
    middle = np.array([0.257, -0.175])
    seen = [np.array(p) for p in ((0.64, -0.09), (0.45, -0.05), (-0.43, -0.14), (-0.10, -0.10), (0.30, -0.10), (0.57, -0.05))]
    out = W.share_out(seen, middle, {"left": 2, "right": 1})
    assert [p[0] for p in out["left"]] == [0.45, 0.57, 0.64] and [p[0] for p in out["right"]] == [-0.10, -0.43]
    with pytest.raises(U.BuildError, match="right needs 3 loose bricks on its side and sees 2"):
        W.share_out(seen, middle, {"right": 3})


def test_notes_bring_both_arms_back(tmp_path):
    cal = lambda s: SimpleNamespace(T_base_table=np.eye(4) * s, T_flange_cam=np.eye(4), tip=np.zeros(3))
    cals, design, f = {"left": cal(1), "right": cal(2)}, [U.Brick(14, 15), U.Brick(18, 15)], tmp_path / "n.json"
    a = W.TwoNotes(cals, design, f)
    assert not a.load()
    a.done = {0}
    a.arms["right"] = dict(grid=Grid(np.array([0.1, 0.2]), 0.3, 90, 0.0002, 1.0), plate_z=0.003,
                           loose=[Loose(np.array([0.5, 0.6]), 0.1, 0.8)], hand=("held", np.eye(4) * 2, 1))
    a.save()
    b = W.TwoNotes(cals, design, f)
    assert b.load() and b.done == {0} and list(b.arms) == ["right"]
    state, T, k = b.arms["right"]["hand"]
    assert state == "held" and k == 1 and np.array_equal(T, np.eye(4) * 2)
    assert np.allclose(b.arms["right"]["grid"].at(3, 4), a.arms["right"]["grid"].at(3, 4))
    assert not W.TwoNotes({**cals, "left": cal(3)}, design, f).load() and not W.TwoNotes(cals, design[:1], f).load()
    f.write_text(json.dumps({**json.loads(f.read_text()), "time": 0}))
    assert not b.load()


@pytest.fixture(scope="module")
def bench():
    """The real calibrations, no arms."""
    from urcell.calibration import Calibration, CalibrationError
    from urcell.collision import Scene
    from urcell.config import load_config
    from urcell.manip_cli import _pick_workspace
    from urcell.poses import REAL_FILE, PoseStore
    try:
        cals = {n: Calibration.load(n) for n in HOME}
        scene, poses = Scene.load(load_config()), PoseStore(REAL_FILE)
        starts = {n: U.build_start(poses, n) for n in HOME}
        grids = {n: U.plate_grid(c) for n, c in cals.items()}
    except (CalibrationError, U.BuildError, KeyError, OSError) as e:
        pytest.skip(f"this bench isn't calibrated: {e}")
    if scene is None:
        pytest.skip("no collision map")
    builders = {}
    for n in HOME:
        p = Picker(None, None, None, cals[n], np.eye(4), lambda s: True, workspace=_pick_workspace(cals[n], starts[n]), log=lambda s: None)
        p.ws.own = scene.alone(n)
        p.flange = lambda q=starts[n]: flange_pose(q)
        builders[n] = U.Builder(p, *grids[n])
    design, who = W.load_shared(DESIGN)
    table = lambda n, s: (W.T_table_bench(cals[n]) @ np.r_[s, 0, 1])[:2]
    return builders, scene, design, list(enumerate(who)), table


@pytest.mark.parametrize("name", ["left", "right"])
def test_the_recommended_places_work(bench, name):
    builders, scene, design, steps, table = bench
    b, spots = builders[name], [table(name, s) for s in W.BRICK_SPOTS[name]]
    todo = [design[k] for k, n in steps if n == name]
    assert sorted(U.rehearse(b, todo, spots)) == [0, 1, 2]
    assert all(W.out_of_the_way(builders, scene, design, steps, name, s) for s in spots)
    assert b.one_view(todo[0], spots)[2]                             # one camera angle for everything


def test_the_arms_have_room_with_the_bricks_there(bench):
    builders, scene, design, steps, table = bench
    room = W.check_together(builders, scene, design, steps, {n: [table(n, s) for s in W.BRICK_SPOTS[n]] for n in builders})
    assert min(room.values()) >= W.PLAN_GAP + W.ROOM and np.isfinite(room["working"])


def test_bricks_next_to_the_plate_are_refused(bench):
    builders, scene, design, steps, table = bench
    near = table("left", (0.45, -0.11))
    assert not W.out_of_the_way(builders, scene, design, steps, "left", near)
    with pytest.raises(LimitError, match="farther from the plate"):
        W.check_together(builders, scene, design, steps, {"left": [near] * 3, "right": [table("right", s) for s in W.BRICK_SPOTS["right"]]})


@pytest.mark.parametrize("spot", [(0.64, -0.12), (0.70, -0.05), (0.67, -0.30), (0.61, 0.03)])
def test_the_left_arm_reaches_its_own_side_of_the_table(bench, spot):
    builders, scene, design, steps, table = bench
    b, s = builders["left"], table("left", spot)
    assert U.rehearse(b, [design[0]], [s]) == [0] and b.choose_view(s)
    assert W.out_of_the_way(builders, scene, design, steps, "left", s)


def test_each_brick_gets_its_colour(bench):
    builders, scene, design, steps, table = bench
    b, spots = builders["left"], [table("left", s) for s in W.BRICK_SPOTS["left"]]
    b.seen = [Seen(s, c, b.plate.yaw) for s, c in zip(spots, ("red", "green", "blue"))]
    todo = [replace(design[k], colour=c) for (k, n), c in zip([s for s in steps if s[1] == "left"], ("blue", None, "red"))]
    assert U.rehearse(b, todo, spots) == [2, 1, 0]                    # the brick of any colour leaves the red one alone
    with pytest.raises(LimitError, match="no loose yellow brick"):
        U.rehearse(b, [replace(todo[0], colour="yellow")], spots)


def test_a_plan_never_turns_a_joint_past_its_range(bench):
    ws = bench[0]["right"].p.ws                           # its last joint starts at -234 degrees and may turn 170 more
    q = ws.start.copy()
    q[5] = np.radians(-366)
    assert "360" in ws.problem(q, q)


def test_what_was_planned_from_the_working_pose_is_reached_from_anywhere(bench):
    from urcell.autocal import inverse_kinematics
    b = bench[0]["right"]
    p, ws = b.p, b.p.ws
    spot = b.plate.at(17.5, 15.5)
    T = b.views(spot, b.plate.yaw, *b.choose_view(spot))
    T = next(t for t in T if (q := inverse_kinematics(t, ws.start)) is not None and ws.problem(q, q) is None)
    far = ws.start.copy()
    far[5] = np.radians(-355)                             # from here the nearest solution runs into the joint's end
    p.arm = SimpleNamespace(joints=lambda: far, check_move=lambda *a: None,
                            ctl=SimpleNamespace(getInverseKinematics=lambda pose, near: near))
    p.T_ft = np.eye(4)
    try:
        assert ws.problem(p._way(T, "look")[-1], p._way(T, "look")[-1]) is None
    finally:
        p.arm = None


def test_the_plan_keeps_the_hand_off_its_own_shoulder(bench):
    """The guard refused this on the way (rehearsal, 2026-12-24); the plan has to know before."""
    builders, scene, *_ = bench
    b, seen = builders["left"], set()
    for x in np.arange(0.60, 0.82, 0.04):
        for y in np.arange(-0.4, 0.05, 0.08):
            s = bench[4]("left", (x, y))
            for q in W.hovers(b, s, TIP_CLEARANCE):
                if q is not None:
                    path = W.straight_down(b, q, W.HOVER)
                    seen.add(scene.trouble({"left": path}, W.PLAN_GAP) is None and scene.alone("left", W.PLAN_GAP)(path[-1]) is None)
    assert seen == {True}


def test_an_arm_waiting_for_its_turn_makes_way(tmp_path):
    """Rehearsal, 2026-12-24: one stood over its brick waiting for the plate, the other couldn't leave the plate past it."""
    shared = world()
    _, builders, _ = crew(shared, tmp_path)
    b, went = builders["right"], []
    guard, turns = b.turns.guard, b.turns
    turns.plate = "left"
    guard._blocked["left"] = True

    def aside():
        went.append("aside")
        guard._blocked["left"] = False                    # now the other one gets out
        turns.leave("left", 0)
    b.aside, b.back = aside, lambda: went.append("back")
    turns.over = lambda n: False
    b._at_plate(turns.design[1])
    assert went == ["aside", "back"] and turns.plate == "right"
