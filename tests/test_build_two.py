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


def test_one_gives_up_and_the_other_ends_cleanly(tmp_path):
    shared = world()
    go, b, notes = crew(shared, tmp_path)
    aside = []
    for n, x in b.items():
        x.home = lambda n=n, x=x: aside.append(n) or x.look(HOME[n], x.plate.yaw, 0, 0.21, "Away from the plate")
        x.mends = 1
    b["left"].press_top = lambda *a: b["left"].rise() or (_ for _ in ()).throw(U.Astray("made to fail", 0.0017))
    b["left"].see_on = lambda *a: (_ for _ in ()).throw(U.Missing("there is no brick there"))
    with pytest.raises(U.GaveUp, match="brick 1: made to fail.*something is there"):
        go()
    assert not b["left"].turns.guard.halt.is_set() and sorted(aside) == ["left", "right"]          # no alarm: both went home
    assert not shared["both over"] and notes.tries == {} and 1 <= b["left"].turns.tries[0] <= W.MENDS + 1
    again = crew(shared, tmp_path, resume=True)[2]
    assert again.arms["left"]["hand"][0::2] == ("astray", 0) and again.arms["left"]["used"] and len(again.arms["left"]["loose"]) == 2


def test_a_moved_plate_or_camera_ends_it():
    assert "where it should be" in W.check_plate((0.001, 0.002), False) and "can't check" in W.check_plate(None, True)
    for shift, built, why in (((0.012, 0.0), True, "12 mm"), ((0.001, 0.035), False, "2.0 deg"), (None, False, "whole plate")):
        with pytest.raises(U.BuildError, match=why):
            W.check_plate(shift, built)


def test_which_loose_brick_is_for_which(tmp_path):
    a, b = Loose(np.zeros(2), 0.0, 1.0, "red"), Loose(np.ones(2), 0.0, 1.0, "blue")
    notes = SimpleNamespace(arms={"left": dict(loose=[a, b], hand=None, used=False)}, redo=set())
    assert W.fetched(notes, "left", [3, 5]) == [a, b] and len(W.fetched(notes, "left", [3, 5, 7])) == 2
    notes.arms["left"].update(hand=("astray", None, 3), used=True)
    assert W.fetched(notes, "left", [3, 5, 7]) == [None, a, b]
    notes.arms["left"].update(hand=None, used=False)
    notes.redo = {3, 5}
    assert W.fetched(notes, "left", [3, 5, 7]) == [None, None, a]


def test_going_over_the_model(tmp_path):
    from urcell.vision import VisionError
    shared = world()
    go, b, notes = crew(shared, tmp_path)
    go()
    left, design = b["left"], b["left"].turns.design
    assert W.on_top(design, set(range(6))) == [5] and W.on_top(design, {0, 1, 2, 3}) == [2, 3]
    left.turns.guard.drive("left")
    at = lambda brick, d=(0, 0), colour=None: Loose(left.grid.at(*brick.middle) + d, YAW, 0.9, colour)
    left.see_on = lambda brick, want, top: at(brick)
    left.p.arm.layer = 0
    assert W.go_over(left, [5]) == {5: (W.FINE, "")}
    left.see_on = lambda brick, want, top: at(brick, (0.008, 0))
    assert W.go_over(left, [5])[5][0] == W.WRONG and "8 mm beside" in W.go_over(left, [5])[5][1]
    left.see_on = lambda *a: (_ for _ in ()).throw(VisionError("that isn't a 2x4 brick"))
    assert W.go_over(left, [5])[5][0] == W.UNSURE                    # felt at the right height all the same
    shared["placed"][5]["sunk"] = 0.0
    assert W.go_over(left, [5])[5] == (W.WRONG, "the camera can't tell: that isn't a 2x4 brick") or "top is" in W.go_over(left, [5])[5][1]
    shared["placed"].pop()
    assert W.go_over(left, [5])[5] == (W.WRONG, "there is nothing to feel at its height")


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
                           loose=[Loose(np.array([0.5, 0.6]), 0.1, 0.8)], hand=("held", np.eye(4) * 2, 1), used=True,
                           spare=[Seen(np.array([0.1, 0.1]), "red", None, (2, 2))])
    a.arms["right"]["from"], a.tries, a.redo = {1: Loose(np.array([0.7, 0.6]), 0.1, 0.8, "red")}, {1: 2}, {1}
    a.save()
    b = W.TwoNotes(cals, design, f)
    assert b.load() and b.done == {0} and list(b.arms) == ["right"]
    state, T, k = b.arms["right"]["hand"]
    assert state == "held" and k == 1 and np.array_equal(T, np.eye(4) * 2)
    me = b.arms["right"]
    assert me["used"] and me["from"][1].center[0] == 0.7 and me["spare"][0][1:] == ("red", None, (2, 2)) and b.tries == {1: 2} and b.redo == {1}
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


@pytest.mark.parametrize("spot", [(0.64, -0.12), (0.70, -0.05), (0.60, -0.25), (0.61, 0.03)])
def test_the_left_arm_reaches_its_own_side_of_the_table(bench, spot):
    builders, scene, design, steps, table = bench
    b, s = builders["left"], table("left", spot)
    assert U.rehearse(b, [design[0]], [s]) == [0] and b.sight(s)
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


@pytest.mark.parametrize("looks", [0, 2])
def test_only_looking_stays_only_looking(monkeypatch, looks):
    """The program runs itself again as a worker: if that didn't hear of --looks-only, it would build."""
    from urcell import build_two as W, keep_going
    told = []
    monkeypatch.delenv("URCELL_WORKER", raising=False)
    monkeypatch.setattr(keep_going, "run", lambda command, hosts: told.append(command) or 0)
    assert W.main([str(W.REPO_ROOT / "designs" / "house.yaml"), "--on", "1", "--look", "-y", *(["--looks-only", str(looks)] if looks else [])]) == 0
    assert ("--looks-only" in told[0]) == bool(looks) and (not looks or told[0][told[0].index("--looks-only") + 1] == "2")


@pytest.mark.parametrize("text, want", [("", set()), ("1,2,3", {0, 1, 2}), ("1-3,6", {0, 1, 2, 5}), ("1 2 3", {0, 1, 2})])
def test_brick_numbers(text, want):
    assert W.numbers(text) == want


@pytest.mark.parametrize("text", ["0", "-3", "3-", "a", "1.5", "19-1"])
def test_what_is_no_brick_number_is_refused(text):
    with pytest.raises(W.BuildError):
        W.numbers(text)


def test_a_real_fault_counts_more_than_giving_up():
    """The keeper starts again after giving up; not when the other arm stands somewhere with a fault."""
    guard = SimpleNamespace(drive=lambda n: None, fault=lambda why: None, driven={n: SimpleNamespace(stop=lambda: None) for n in ("left", "right")})

    def gives_up():
        raise U.GaveUp("brick 3")

    def breaks():
        time.sleep(0.1)
        raise MotionError("too close")
    with pytest.raises(MotionError):
        W.together({"left": gives_up, "right": breaks}, guard)


def test_a_brick_seen_in_any_picture_counts_once():
    a, b, c = (Seen(np.array(xy), "yellow", 0.0, (4, 2)) for xy in ([0.0, 0.0], [0.05, 0.0], [0.001, 0.001]))
    assert W.merged([[a], [c, b], []]) == [a, b]


def test_it_knows_which_way_crosses_the_other_arm():
    a, b, guard = dots()                                             # left stands at 1.0, right at 0.0
    assert guard.crossing("left", way(1.0, 0.0))
    assert guard.crossing("left", way(1.0, 0.9)) is None
    assert not guard._way                                            # asking reserves nothing


def test_blocked_while_making_way_is_tried_again(monkeypatch):
    """2026-12-28: the only detour home passed the other arm at 42 mm; a build with six good bricks ended there."""
    tries, clock = [], [0.0]
    monkeypatch.setattr(W.time, "monotonic", lambda: clock[0])

    def aside():
        tries.append(clock[0])
        if len(tries) == 1:
            raise LimitError("the arms block each other")
    b = SimpleNamespace(p=SimpleNamespace(arm=SimpleNamespace(name="left", safety_mode=lambda: W.CAN_MOVE[0]), log=lambda s: None),
                        turns=SimpleNamespace(guard=SimpleNamespace(blocks=lambda n: True)), _away=False, _since=None, aside=aside)
    for _ in range(80):
        clock[0] += 0.1
        W.TurnBuilder.alive(b)
    assert len(tries) == 2 and tries[1] - tries[0] >= 1.0 and b._away


def test_the_way_home_goes_round_the_other_arm(monkeypatch):
    """The real poses of that day: straight home was refused and the first detour came too near."""
    from urcell import autocal
    from urcell.calibration import Calibration
    from urcell.collision import PLAN_GAP, Scene
    from urcell.config import load_config
    from urcell.poses import REAL_FILE, PoseStore
    cfg = load_config()
    try:
        scene, home, cal = Scene.load(cfg), PoseStore(REAL_FILE).get("left", "home"), Calibration.load("left")
    except (OSError, KeyError, ValueError) as e:
        pytest.skip(f"needs this bench's own files: {e}")
    left = np.radians([39.8, -81.2, 115.9, -125.6, -89.5, 124.7])
    right = np.radians([-88.4, -122.9, -82.3, -64.9, 90.8, -337.4])
    stops = []
    monkeypatch.setattr(autocal, "AutoViews", lambda *a, **k: SimpleNamespace(move=stops.append))

    def crossing(name, path):
        return scene.trouble({name: np.atleast_2d(path), "right": right[None]}, PLAN_GAP + 0.005)
    arm = SimpleNamespace(name="left", joints=lambda: left, guard=SimpleNamespace(crossing=crossing))
    b = SimpleNamespace(p=SimpleNamespace(arm=arm, cal=cal, log=print), tower=lambda path: None)
    W.travel(cfg, b, home, 0.8)
    assert np.allclose(stops[-1], home)
    for x, y in zip([left, *stops], stops):
        assert scene.trouble({"left": np.linspace(x, y, 60), "right": right[None]}, PLAN_GAP) is None


def test_going_on_with_a_lost_brick_outlasts_the_others_patience(tmp_path, monkeypatch):
    """2026-12-28: the left arm was looking for brick 26 on the table; after 90 s the right one ended the build."""
    monkeypatch.setattr(W, "PATIENCE", 0.3)
    shared = world()
    b = crew(shared, tmp_path)[1]["left"]
    turns, design, slow = b.turns, b.turns.design, []

    def search(self, brick, hand, loose=None):
        slow.append(turns.mending)
        time.sleep(0.8)
        return "on"
    monkeypatch.setattr(U.Builder, "go_on", search)
    monkeypatch.setattr(turns, "_others_off", lambda n: turns.plate in (None, n))
    b.p.gripper.state = lambda: SimpleNamespace(holding=False, position=0)
    t = threading.Thread(target=lambda: b.go_on(design[0], ("astray", None)))
    t.start()
    time.sleep(0.1)
    turns.enter("right", 1)                                          # must not raise
    t.join()
    assert slow == [True] and not turns.mending


def test_what_was_found_out_is_still_known_after_a_restart(tmp_path):
    shared = world()
    _, builders, notes = crew(shared, tmp_path)
    notes.known["14,15,5"], notes.strays[:] = "searched", [[17.5, 21.0]]
    notes.save()
    again = W.TwoNotes({n: a.cal for n, a in shared["arms"].items()}, W.load_shared(DESIGN)[0], tmp_path / "two.json")
    assert again.load() and again.known == {"14,15,5": "searched"} and again.strays == [[17.5, 21.0]]


def test_of_two_that_block_each_other_the_one_not_at_the_plate_makes_way(monkeypatch):
    """2026-12-28, in rehearsal: both were about to start a move, nobody waited for a turn, and the build ended after 3 s."""
    monkeypatch.setattr(W, "GIVE_WAY", 0.05)
    a, b, guard = dots()

    def right():                                                     # its own way crosses left's: it leaves, and left gets through
        try:
            with guard.can_yield("right", (True, "right")):
                guard.check_paths({"right": way(0.0, 1.2)})
        except W.InTheWay:
            b.q = np.r_[-2.0, np.zeros(5)]
            return "made way"
    t, out = in_thread(guard, "right", right)
    with guard.can_yield("left", (False, "left")):
        guard.check_paths({"left": way(1.0, -0.2)})                  # must not raise
    t.join(5)
    assert out == ["made way"] and "left" in guard._way and not guard._yields


@pytest.fixture
def blocked_mover(monkeypatch):
    """A TurnPicker whose moves are blocked as often as told."""
    a, b, guard = dots()
    a.guard, said, ranks, blocks = guard, [], [], []

    def joint_move(self, options, what):
        ranks.append(guard._yields.get("left"))
        if blocks:
            blocks.pop()
            raise W.InTheWay("the arms block each other")
        return options[0]
    monkeypatch.setattr(W.Picker, "joint_move", joint_move)
    p = object.__new__(W.TurnPicker)
    p.arm, p.log = a, said.append
    return p, blocks, ranks


def test_after_making_way_the_move_is_planned_again(blocked_mover):
    p, blocks, ranks = blocked_mover
    way_made = []
    p.make_way, p.at_plate = lambda: way_made.append(1), lambda: False
    blocks[:] = [1, 1]
    assert p.joint_move(["there"], "x") == "there" and len(way_made) == 2 and ranks == [(True, "left")] * 3
    blocks[:] = [1] * 9
    with pytest.raises(LimitError, match="block each other"):        # not for ever
        p.joint_move(["there"], "x")


def test_one_that_cannot_get_away_leaves_it_to_the_other(blocked_mover):
    p, blocks, ranks = blocked_mover

    def stuck():
        raise LimitError("no clear path")
    p.make_way = stuck
    blocks[:] = [1]
    assert p.joint_move(["there"], "x") == "there" and ranks == [(True, "left"), None]


def test_making_way_takes_the_plate_and_looking_round_gives_it_back(tmp_path, monkeypatch):
    b = crew(world(), tmp_path)[1]["right"]
    did = []
    monkeypatch.setattr(b.turns, "_others_off", lambda n: True)
    monkeypatch.setattr(b, "rise", lambda: did.append("up"))
    b.aside, b.back = lambda: did.append("home"), lambda: did.append("back")
    b.make_way()
    assert did == ["up", "home", "back"] and b.turns.plate == "right"
    monkeypatch.setattr(b, "one_view", lambda *x: (0.0, 0.2, True))
    monkeypatch.setattr(b, "look_all", lambda *x: ["brick"])
    monkeypatch.setattr(U.Builder, "survey", lambda *x: None)
    first = b.turns.design[[k for k in b.turns.doing][1]]
    assert b.look_round(first, [], []) == ["brick"] and b.turns.plate is None


def test_an_arm_that_went_home_while_waiting_to_look_comes_back_first(tmp_path, monkeypatch):
    """From home no look at the plate can be planned: 'too high' ended a rehearsal on 2026-12-28."""
    b = crew(world(), tmp_path)[1]["right"]
    did = []
    b.back = lambda: did.append("back")
    monkeypatch.setattr(b, "_enter", lambda name, k: setattr(b, "_away", True))
    monkeypatch.setattr(U.Builder, "survey", lambda *x: did.append("look"))
    b.survey()
    assert did == ["back", "look"] and not b._away


@pytest.mark.parametrize("seen, high, state", [
    ("nothing", None, "wrong"),                                      # said MATCHES with a brick missing until 2026-12-28
    ("nothing", 0.0, "unsure"),                                      # a reflection hid it, but it is felt
    ("nothing", U.Missing("nothing there"), "wrong"),
    ("glare", None, "unsure"),                                       # something is there, it just can't be measured
    ("between", 0.0, "unsure"),                                      # no brick can be on there: the camera is wrong
    ("between", 0.004, "wrong"),
    ("between", None, "wrong"),                                      # nothing says that the camera is wrong
    ("next stud", 0.0, "wrong"),
])
def test_the_final_check_never_passes_what_nothing_confirmed(tmp_path, monkeypatch, seen, high, state):
    from urcell.vision import VisionError
    b = crew(world(), tmp_path)[1]["left"]
    brick = b.turns.design[5]
    b.known, b.sure = {}, True

    def look_on(_):
        if seen in ("nothing", "glare"):
            raise (U.Missing if seen == "nothing" else VisionError)("can't see it")
        return "it"

    def touch(_):
        if isinstance(high, Exception):
            raise high
        return high
    for name, f in dict(rise=lambda: None, look_on=look_on, touch=touch, other_colour=lambda *x: None,
                        off=lambda *x: "it is beside its place", between_studs=lambda *x: seen == "between").items():
        monkeypatch.setattr(b, name, f)
    assert W.go_over(b, [5])[5][0] == state
    assert (b.known == {U.place_of(brick): "empty"}) == isinstance(high, Exception)


# ------------------------------------------------------------------------------------------- stepping aside, not home


def test_what_lies_behind_a_moving_arm_is_free_again():
    a, b, guard = dots()
    guard.check_paths({"left": way(0.5, 1.5)})                       # away from the right arm
    a.q = np.r_[1.0, np.zeros(5)]                                    # half way, and still moving
    assert guard.heading("left")[0] == 1.5 and guard.heading("right")[0] == 0.0
    guard.drive("right")
    guard.check_paths({"right": way(0.0, 0.8)})                      # must not wait: until 2026-12-29 the whole of left's path was taken till it ended
    with pytest.raises(W.Halted):                                    # but what it still has to do is
        threading.Timer(0.1, guard.fault, ["enough"]).start()
        guard.check_paths({"right": way(0.0, 1.2)})


def dodger(monkeypatch, parks, at=0.3):
    """The right arm on a line at `at`, holding a brick, the left one working at 1.0 on its way out to 1.5."""
    a, b, guard = dots()
    b.q, gone = np.r_[at, np.zeros(5)], []
    monkeypatch.setattr(W, "apart", lambda scene, paths: float(np.abs(np.subtract.outer(*(np.atleast_2d(p)[:, 0] for p in paths.values()))).min()))
    x = object.__new__(HandBuilder)
    x.parks = [np.r_[p, np.zeros(5)] for p in parks]

    def move(q, v):
        guard.check_paths({"right": np.linspace(b.q, q, 40)})
        b.q = np.array(q)
        gone.append(round(float(q[0]), 2))
    b.move_joints, b.safety_mode = move, lambda: W.CAN_MOVE[0]
    x.p = SimpleNamespace(arm=b, ws=SimpleNamespace(problem=lambda p, q: None), v=0.8, _again=lambda f: f(), log=lambda s: None)
    x.home, x.back, x.rise = lambda: gone.append("home"), lambda: gone.append("back"), lambda: None
    x.turns = SimpleNamespace(guard=guard, others_work=lambda n: [("left", way(1.0, 1.0), way(1.0, 1.5))])
    guard.drive("right")
    return x, a, b, guard, gone


def test_an_arm_in_the_way_steps_aside_only_as_far_as_it_takes(monkeypatch):
    x, a, b, guard, gone = dodger(monkeypatch, [-1.0, 0.1, -0.2, 0.98])
    guard._blocked["left"], guard._wants["left"] = True, way(1.0, 0.12)          # what the left arm wants to do next
    x.aside()
    assert gone == [-0.2] and not x._away                            # 0.1 is nearer, but in the way of that; never home
    x._goal = np.r_[-2.0, np.zeros(5)]
    assert x.scoot(W.WORTH) and gone[-1] == -1.0                     # nearer to where it goes next
    assert not x.scoot(W.WORTH)                                      # nothing to gain any more


def test_a_waiting_place_does_not_block_the_other_ones_way_out(monkeypatch):
    x, a, b, guard, gone = dodger(monkeypatch, [1.4, 0.1], at=1.3)
    x.turns.others_work = lambda n: [("left", way(0.5, 0.5), way(0.5, 1.5))]
    a.q = np.r_[0.5, np.zeros(5)]
    monkeypatch.setattr(guard, "crossing", lambda *a: None)
    monkeypatch.setattr(guard, "check_paths", lambda p: None)
    x.aside()
    assert gone == [0.1]                                             # 1.4 is ten times nearer, but there the left arm wants to go next
    x.parks, b.q = x.parks[:1], np.r_[1.3, np.zeros(5)]
    x.aside()
    assert gone == [0.1, 1.4]                                        # better than home: once it does want out, this arm steps aside again


def test_a_waiting_hand_over_the_plate_makes_room_for_the_one_whose_turn_it_is():
    """2026-12-29, rehearsal: the right arm waited for brick 15 with its hand over the plate's edge, the left one for the plate to place it."""
    over = {"left": False, "right": True}
    t = W.Turns([None] * 3, set(), [0, 1, 2], SimpleNamespace(check_halt=lambda: None), over.get, ["left", "right"])
    t.queue.update(right=1)
    assert not t.in_the_way("right")                                 # nobody needs the plate
    t.queue.update(left=0)
    assert t.in_the_way("right") and not t.in_the_way("left") and not t.free("left", 0)
    over["right"] = False
    assert not t.in_the_way("right") and t.free("left", 0)
    over["right"], t.plate = True, "right"
    assert not t.in_the_way("right")                                 # it is working there


def test_an_arm_at_the_plate_gives_way_on_a_straight_line_too(tmp_path, monkeypatch):
    """2026-12-29, rehearsal: left on its way down to feel the plate, right lifting its first brick: neither could go on."""
    b = crew(world(), tmp_path)[1]["left"]
    done, guard, rank = [], b.turns.guard, []

    def survey(self, *a, **kw):
        rank.append(guard._yields.get("left"))
        with guard.can_yield("left", (False, "left")):
            pass                                                     # a joint move on the way must not forget the rest
        assert guard._yields.get("left") == rank[-1]
        done.append("look")
        if len(done) == 1:
            raise W.InTheWay("the arms block each other")
    monkeypatch.setattr(U.Builder, "survey", survey)
    monkeypatch.setattr(b, "make_way", lambda: done.append("way"))
    b.survey()
    assert done == ["look", "way", "look"] and rank[0] == (True, "left") and not guard._yields and b.turns.plate is None


def test_two_arms_do_not_dodge_each_other_for_ever(monkeypatch):
    x, a, b, guard, gone = dodger(monkeypatch, [0.0, 0.2, 0.4])
    clock = [0.0]
    monkeypatch.setattr(W.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(guard, "check_paths", lambda p: None)
    monkeypatch.setattr(guard, "blocks", lambda n: True)             # wherever it goes, the other one still can't start
    for _ in range(200):
        clock[0] += 0.1
        x.alive()
    assert len(gone) == W.SCOOTS + 1 and gone[-1] == "home" and "home" not in gone[:-1]          # then it stays there
    x._return()
    assert gone[-1] == "back" and not x._away


def test_if_the_other_arm_sets_off_meanwhile_it_goes_home_instead(monkeypatch):
    x, a, b, guard, gone = dodger(monkeypatch, [0.0])
    monkeypatch.setattr(guard, "check_paths", lambda p: (_ for _ in ()).throw(W.InTheWay("the arms block each other")))
    x.aside()
    assert gone == ["home"] and x._away and not guard._yields


def test_each_brick_is_fetched_from_where_the_other_arm_does_not_get_in_the_way(bench):
    builders, scene, design, steps, table = bench
    for b in builders.values():
        b.seen, b.built = [], []
    work = W.on_the_plate(builders, design, steps)
    assert sorted(work) == list(range(6)) and W.meanwhile(steps, 0) == [next(k for k, n in steps if n != steps[0][1])] and W.meanwhile(steps, 3) == [2]
    near = table("left", (0.45, -0.11))                              # in the right arm's way at some of its bricks
    spots = [near, *(table("left", s) for s in W.BRICK_SPOTS["left"])]
    pick = W.pick_bricks(builders, scene, design, steps, "left", spots, work)
    assert len(set(pick)) == 3 and 0 not in pick[1:]                 # if at all, for its first one, while the right arm does nothing
    loose = {"left": [spots[1], near, spots[2]], "right": [table("right", s) for s in W.BRICK_SPOTS["right"]]}
    room = W.plan_together(builders, scene, design, steps, loose)
    assert [np.allclose(t, near) for t in builders["left"].tight] == [True] and builders["right"].tight == []           # only that one has to wait
    assert min(room.values()) >= W.PLAN_GAP + W.ROOM


def test_the_waiting_places_are_beside_the_plate_and_clear_of_the_other_arm(bench):
    builders, scene, design, steps, table = bench
    work = W.on_the_plate(builders, design, steps)
    for n, other in (("left", "right"), ("right", "left")):
        b = builders[n]
        places = W.waiting_places(b, n == "left")
        assert len(places) > 20
        cells = [(inverse(b.p.cal.T_base_table) @ flange_pose(q) @ np.r_[b.p.cal.tip, 1])[:2] - b.plate.at(15.5, 15.5) for q in places]
        assert min(np.linalg.norm(c) for c in cells) > W.PLATE_STUDS / 2 * U.PITCH + W.OVER - 0.001           # it doesn't count as over the plate there
        theirs = [work[k] for k, w in steps if w == other]
        assert all(any(W.apart(scene, {n: q, other: x}) >= W.PLAN_GAP + W.ROOM for q in places) for x in theirs)


def test_the_tries_start_again_without_stopping(tmp_path):
    """Brick 8, 2026-12-28: both arms went home and started afresh, 74 s, for what the arm could do where it stood."""
    b = crew(world(), tmp_path)[1]["left"]
    brick, said, gone = b.turns.design[0], [], []
    b.mends, b.anew, b.p.log, b.home = 3, 1, said.append, lambda: gone.append(1)
    b.reseated.add(brick)
    for _ in range(4):
        assert not gone
        b.count(brick, "1.4 mm too high")
    assert b.turns.tries == {0: 1} and not b.reseated and sum("without stopping" in s for s in said) == 1
    b.count(brick, "1.4 mm too high")
    b.count(brick, "1.4 mm too high")
    with pytest.raises(U.GaveUp):                                    # once, then it is given up as before
        b.count(brick, "1.4 mm too high")
    assert gone == [1]


def test_a_spare_checked_on_paper_is_fetched_without_clearing_the_table(tmp_path):
    b = crew(world(), tmp_path)[1]["left"]
    brick, trips = b.turns.design[0], []
    b.aside, b._at_plate, b.back = lambda: trips.append("aside"), lambda x: trips.append("turn"), lambda: trips.append("back")
    b.claim(brick, np.array([0.4, 0.1]))                             # nobody knows (after a restart): its turn at the plate first
    assert trips == ["turn"]                                          # stepping aside is up to alive()
    trips.clear()
    b.close = [np.array([0.3, 0.1])]
    b.claim(brick, np.array([0.4, 0.1]))
    assert not trips
    b.claim(brick, np.array([0.305, 0.1]))                           # close to the plate
    b.claim(brick)                                                   # to look for a lost one
    assert trips == ["turn"] * 2


def test_the_overhead_picture_needs_the_arm_all_the_way_home(tmp_path):
    b = crew(world(), tmp_path)[1]["left"]
    trips = []
    b.aside, b.home, b.back = lambda: trips.append("aside"), lambda: trips.append("home"), lambda: trips.append("back")
    assert b.hunt() == [] and trips == ["home", "back"]
