"""The brick-pressing routine against a fake arm that feels studs, and the design rules."""
import contextlib
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from test_manip import B_TRUE, OPT, START, FakeArm, X_TRUE, calib
from urcell import build as U
from urcell import gripper as G
from urcell.arm import LinkDropped
from urcell.config import REPO_ROOT
from urcell.geometry import from_pose, inverse, to_pose, transform
from urcell.pick import TIP_CLEARANCE, Picker
from urcell.studs import BRICK, PITCH, STUD, Grid, Loose, coloured_bricks, find_brick_2x4, loose_bricks

STIFF = 80e3          # N/m
YAW = math.radians(4)
LOOSE_AT = np.array([0.20, 0.05])


class World(FakeArm):
    """Table frame. `error`: where the held brick really is against where the cameras put it. Closed fingertips and a held
    brick push back like springs; studs let a brick in only when it is lined up, and then against `clutch` newtons."""

    def __init__(self, cal, T_ft, error=(0.0, 0.0), clutch=8.0, seat=25.0, plate_top=0.0033, blocked=False):
        super().__init__(T_ft)
        self.cal, self.error, self.clutch, self.seat = cal, np.asarray(error, float), clutch, seat
        self.top, self.blocked = plate_top, blocked
        self.grid = Grid(np.array([0.0, -0.10]), YAW, 100, 0.0002, 1.0)
        self.closed = self.holding = False
        self.placed, self.sunk, self.goal, self.worst, self.log, self.trace = [], 0.0, None, 0.0, [], []

    name = "left"

    def tip(self, T=None):
        return (inverse(self.cal.T_base_table) @ (self.T if T is None else T) @ np.r_[self.cal.tip, 1])[:3]

    def cell(self, xy):
        d = xy - self.grid.origin
        c, s = math.cos(YAW), math.sin(YAW)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) / PITCH

    def surface(self, xy):
        """Height the closed fingertips meet, and the brick there that isn't fully on."""
        c = self.cell(xy)
        for b in reversed(self.placed):
            if np.all(np.abs(c - b["mid"]) <= [2.2, 1.2]):
                return b["under"] + BRICK + STUD - b["sunk"], b
        return self.top, None

    def push_back(self):
        x, y, z = self.tip()
        if self.holding:
            b = self.held
            at = self.cell(np.array([x, y]) + self.error)
            goal = np.round(at * 2) / 2
            off = np.linalg.norm(at - self.target) * PITCH
            under = z - TIP_CLEARANCE
            floor = self.level() - b["sunk"]
            deep = floor - under
            if deep <= 0:
                return 0.0
            f = deep * STIFF
            # once a little way in, the studs hold it there
            if off < (0.0008 if b["sunk"] > 0.0001 else 0.0003) and not self.blocked and f > self.clutch and b["sunk"] < 0.0017:
                b["sunk"] = min(STUD, b["sunk"] + deep)                # it goes in as far as it's pushed
                f = self.clutch
            return f
        if self.closed:
            h, b = self.surface(np.array([x, y]))
            f = max(0.0, (h - z) * STIFF)
            if b and f > self.seat and b["sunk"] < STUD and not self.blocked:
                b["sunk"] = min(STUD, b["sunk"] + h - z)
                f = self.seat
            return f
        return 0.0

    def level(self):
        return self.top + BRICK * self.layer

    def getActualTCPForce(self):
        f = self.push_back()
        self.worst = max(self.worst, f)
        side = np.zeros(3)
        if self.holding and self.held["sunk"] > 0.0001:                             # the studs push back sideways
            x, y, _ = self.tip()
            off = (self.cell(np.array([x, y]) + self.error) - self.target) * PITCH
            side[:2] = -25e3 * np.array([math.cos(YAW) * off[0] - math.sin(YAW) * off[1], math.sin(YAW) * off[0] + math.cos(YAW) * off[1]])
        return [*(self.cal.T_base_table[:3, :3] @ side + self.cal.T_base_table[:3, 2] * f + self.cal.T_base_table[:3, :3] @ [0.7, -0.4, -1.5]), 0, 0, 0]

    def move_linear(self, pose, v, wait=True):
        goal = from_pose(pose) @ inverse(self.T_ft)
        if wait:
            self.T = goal
            assert self.push_back() < 1.0 or self.tip()[2] > 0, "drove into something without watching the force"
            return
        self.goal, self.step, self.way = goal, v * 0.004, self.T.copy()
        self.moved, self.dist = 0.0, np.linalg.norm(goal[:3, 3] - self.T[:3, 3])

    def poll(self):
        if self.goal is None:
            return False
        self.moved = min(self.dist, self.moved + self.step)
        self.T = self.goal.copy()
        self.T[:3, 3] = self.way[:3, 3] + (self.goal[:3, 3] - self.way[:3, 3]) * (self.moved / self.dist if self.dist else 1)
        if self.moved >= self.dist:
            self.goal = None
            return False
        return True

    def stop(self): self.goal = None

    # the gripper
    def _s(self): return G.GripperState(True, G.HOLDING, 612 if self.holding else 20, 0)
    state = _s

    def open(self, **kw):
        if self.holding:
            self.placed.append({**self.held, "mid": np.array(self.target), "under": self.level()})
        self.closed = self.holding = False
        self.log.append("open")

    def move(self, position, **kw):
        assert position == 0
        self.closed = True
        return self._s()

    def begin(self, position, force=30, speed=100):
        assert not self.holding
        self.closed = position == 0

    @contextlib.contextmanager
    def nudging(self):
        """The arm trails what it's told by about 0.08 s, like servoJ."""
        T0, at = self.T.copy(), np.zeros(3)

        def send(offset):
            at[:] += (offset - at) * (0.008 / 0.08)
            self.T = T0.copy()
            self.T[:3, 3] += self.cal.T_base_table[:3, :3] @ at
            self.trace.append((self.push_back(), *at))
        yield send

    def grasp(self, force=30, speed=30):
        x, y, z = self.tip()
        self.closed = True
        self.holding = self.there and np.linalg.norm([x, y] - LOOSE_AT) < 0.004 and abs(z - TIP_CLEARANCE) < 0.001
        self.held = dict(sunk=0.0)
        self.log.append(f"grasp {force}")
        return self._s()


def builder(there=True, **kw):
    cal = calib()
    T_ft = transform(np.eye(3), [0, 0, 0.1514])
    w = World(cal, T_ft, **kw)
    w.there, w.layer = there, 0
    p = Picker(w, None, w, cal, T_ft, lambda s: True, log=lambda s: None, sleep=lambda s: None)
    b = U.Builder(p, w.grid, 0.0006)
    b.see_studs, b.nudging = lambda near: w.grid, w.nudging
    b.see_brick = lambda rough: Loose(LOOSE_AT, YAW + 0.02, 0.8)

    def place(brick):
        w.layer, w.target = brick.layer, np.array(brick.middle)
        if b.grid is None:
            b.loose = b.look_round(brick, [LOOSE_AT + 0.002])[0]
        return b.place(brick, b.loose)
    return b, w, place


def test_a_brick_aimed_right_goes_on_first_time():
    b, w, place = builder()
    r = place(U.Brick(14, 15))
    assert r.searched < 1.5 and abs(r.height_error) < 0.0004 and abs(r.tilt) < 0.0004
    assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5) and w.worst < U.HARD_LIMIT
    assert b.plate_z == pytest.approx(0.0033, abs=3e-4)              # the felt height replaced the guess


@pytest.mark.parametrize("error", [(0.0009, -0.0005), (-0.0012, 0.0004), (0.0, 0.0014)])
def test_the_studs_are_found_by_feel_and_the_offset_is_remembered(error):
    b, w, place = builder(error=error)
    r = place(U.Brick(14, 15))
    assert np.linalg.norm(r.found + error) < 0.0004 and w.worst < U.HARD_LIMIT
    steps = np.array(w.trace)
    assert np.abs(np.diff(steps[:, 1:3], axis=0)).max() < 0.00003                # it glides: no jumps, never lifted off
    sliding = steps[(np.arange(len(steps)) > 40) & (steps[:, 3] > steps[60, 3] - 0.0001)]
    assert sliding[:-20, 0].min() > 2 and steps[:, 0].max() < 30
    assert place(U.Brick(18, 15)).searched < 1.5


def test_a_reflection_is_looked_at_again_from_the_side():
    from urcell.vision import VisionError
    b, w, _ = builder()
    see, looks = b.see_brick, []

    def glare(rough):
        looks.append(w.T[:3, 3].copy())
        if len(looks) == 1:
            raise VisionError("that isn't a 2x4 brick: 23 x 16 mm")
        return see(rough)
    b.see_brick = glare
    assert b.look_at(LOOSE_AT, 0.22).match == 0.8
    assert np.linalg.norm(looks[1] - looks[0]) == pytest.approx(0.03, abs=1e-4)
    b.see_brick = lambda rough: (_ for _ in ()).throw(VisionError("that isn't a 2x4 brick"))
    with pytest.raises(VisionError):
        b.look_at(LOOSE_AT, 0.22)


def test_a_brick_that_only_seemed_to_drop_in_is_not_let_go():
    b, w, place = builder()
    real, n = b.search, []

    def fooled(T, expect):                                           # it says found, 1.5 mm from there, on top of the studs
        n.append(1)
        if len(n) > times:
            return real(T, expect)
        _, zero = b.feel(b.shifted(T, x=0.0015, y=0.0015, z=U.HOVER), expect, slack=0.003)
        return np.array([0.0015, 0.0015]), 1.0, zero
    b.search, times = fooled, 1
    place(U.Brick(14, 15))
    assert len(n) == 2 and w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5)
    n.clear()
    times = 9
    with pytest.raises(U.BuildError, match="onto the studs.*still holds the brick"):
        place(U.Brick(18, 15))
    assert w.holding and len(w.placed) == 1


def test_a_brick_that_is_not_fully_on_is_pressed_again():
    b, w, place = builder()
    place(U.Brick(14, 15))
    real, at = b.press, []

    def press(want):
        at.append(w.cell(w.tip()[:2])[0])
        return real(want) + (0.0015 if len(at) == 1 else 0.0)
    b.press = press
    r = place(U.Brick(18, 15))
    assert abs(r.height_error) < 0.0004 and len(at) == 3 and at[1] < at[0] - 0.9 and at[2] == pytest.approx(at[0], abs=0.05)
    at.clear()
    b.press = lambda want: at.append(1) or want + 0.0015
    with pytest.raises(U.BuildError, match="isn't fully on"):
        place(U.Brick(22, 15))
    assert len(at) == 3


def test_the_whole_pyramid():
    b, w, place = builder(error=(0.0006, 0.0006))
    presses, looks, real, see = [], [], b.press, b.see_studs
    b.press = lambda want: presses.append(len(b.built)) or real(want)
    b.see_studs = lambda near: looks.append(near) or see(near)
    seen, brick_look = [], b.see_brick
    b.see_brick = lambda rough: seen.append(1) or brick_look(rough)
    for brick in U.load_design(REPO_ROOT / "designs" / "pyramid.yaml"):
        place(brick)
    assert [presses.count(k) for k in range(6)] == [1] * 6                         # once, in the middle
    assert len(seen) == 1                                                        # one look at the start, none in between
    assert len(looks) == 2                                                       # the plate is only surveyed at the start
    assert len(w.placed) == 6 and all(p["sunk"] == pytest.approx(STUD, abs=1e-5) for p in w.placed)
    assert w.worst < U.HARD_LIMIT


def test_too_far_off_gives_up_holding_the_brick_clear():
    b, w, place = builder(error=(0.003, 0.0))
    with pytest.raises(U.BuildError, match="weren't found.*still holds"):
        place(U.Brick(14, 15))
    assert w.holding and w.tip()[2] > 0.09 and not w.placed and w.worst < 35


def test_a_brick_that_will_not_seat_is_reported():
    b, w, place = builder(seat=1e9, clutch=5.0)
    real, w.push_back_ = w.push_back, None

    def half_way():                                                  # goes in 1 mm and no farther
        f = real()
        if w.holding and w.held["sunk"] > 0.001:
            w.held["sunk"] = 0.001
        return f
    w.push_back = half_way
    with pytest.raises(U.BuildError, match="isn't fully on"):
        place(U.Brick(14, 15))
    assert w.worst < U.HARD_LIMIT and w.tip()[2] > 0.09 and not b.built


def test_nothing_to_grip_and_no_plate_are_refused():
    b, w, place = builder(there=False)
    with pytest.raises(U.BuildError, match="nothing in the jaws"):
        place(U.Brick(14, 15))
    b, w, place = builder(plate_top=-0.02)
    with pytest.raises(U.BuildError, match="nothing there"):
        place(U.Brick(14, 15))


@pytest.mark.parametrize("when", [3, 400, 900])
def test_a_dropped_link_does_not_end_a_push(when):
    b, w, place = builder()
    poll, n = w.poll, [0]

    def drops():
        n[0] += 1
        if n[0] % 1000 == when:
            w.stop()
            raise LinkDropped("dropped")
        return poll()
    w.poll = drops
    place(U.Brick(14, 15))
    assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5) and w.worst < U.HARD_LIMIT


@pytest.mark.parametrize("sunk", [0.0, 0.0010, STUD])
def test_going_on_with_a_brick_left_unpressed(sunk):
    b, w, place = builder()
    place(U.Brick(16, 15))
    notes, last = [], U.Brick(20, 15)
    b.note = lambda state, T: notes.append((state, T))
    place(last)
    assert [n[0] for n in notes] == ["held", "held", "let go", None]
    b.built.pop()
    w.placed[-1]["sunk"] = sunk
    w.T = b.shifted(w.T, z=-0.05)                                    # stopped somewhere low over it
    r = b.go_on(last, notes[2])
    assert abs(r.height_error) < 0.0004 and w.placed[-1]["sunk"] == pytest.approx(STUD, abs=1e-5) and w.worst < U.HARD_LIMIT


def test_going_on_with_a_brick_still_in_the_hand():
    b, w, place = builder(error=(0.0004, 0.0))
    notes, brick = [], U.Brick(16, 15)
    b.note = lambda state, T: notes.append((state, T))
    real, b.search = b.search, lambda *a: (_ for _ in ()).throw(LinkDropped("dropped"))
    with pytest.raises(U.BuildError, match="still holds"):
        place(brick)
    b.search = real
    assert notes[-1][0] == "held" and w.holding
    b.go_on(brick, notes[-1])
    assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5)
    with pytest.raises(U.BuildError, match="isn't in the hand"):
        b.go_on(brick, notes[0])


def test_a_stop_just_before_the_jaws_closed():
    b, w, place = builder()
    notes, brick = [], U.Brick(16, 15)
    b.note = lambda state, T: notes.append((state, T))
    real, w.grasp = w.grasp, lambda **kw: (_ for _ in ()).throw(LinkDropped("dropped"))
    with pytest.raises(LinkDropped):
        place(brick)
    w.grasp = real
    assert notes == [notes[0]] and notes[0][0] == "held" and not w.holding and w.tip()[2] < 0.01
    b.go_on(brick, notes[0], b.loose)
    assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5)


def test_a_brick_that_moved_is_looked_at_again():
    b, w, place = builder()
    b.survey((15.5, 15.5), 0, 0.21, (15, 15.5), 0)
    looks, see = [], b.see_brick
    b.see_brick = lambda rough: looks.append(1) or see(rough)
    w.target = np.array(U.Brick(14, 15).middle)
    b.place(U.Brick(14, 15), Loose(LOOSE_AT + [0.012, 0.006], YAW, 0.8))
    assert len(looks) == 1 and w.placed


def test_what_only_looks_like_a_brick_is_skipped():
    from urcell.vision import VisionError
    b, w, place = builder()
    see = b.see_brick
    fake = LOOSE_AT + [0.1, 0.0]

    def look(rough):
        if np.allclose(rough, fake):
            raise VisionError("no brick there")
        return see(rough)
    b.see_brick = look
    assert len(b.look_round(U.Brick(14, 15), [fake], [LOOSE_AT])) == 1
    b.grid = None
    with pytest.raises(U.BuildError, match="only 0 of 1"):
        b.look_round(U.Brick(14, 15), [fake])


def test_notes_bring_a_run_back(tmp_path):
    from types import SimpleNamespace
    cal = SimpleNamespace(T_base_table=np.eye(4), T_flange_cam=np.eye(4), tip=np.zeros(3))
    design, f = [U.Brick(14, 15), U.Brick(18, 15)], tmp_path / "n.json"
    a = U.Notes("left", cal, design, f)
    assert not a.load()
    a.grid, a.plate_z, a.done = Grid(np.array([0.1, 0.2]), 0.3, 90, 0.0002, 1.0), 0.0031, 1
    a.loose, a.hand = [Loose(np.array([0.5, 0.6]), 0.1, 0.8)], ("held", np.eye(4) * 2)
    a.save()
    b = U.Notes("left", cal, design, f)
    assert b.load() and b.done == 1 and b.plate_z == 0.0031 and b.hand[0] == "held" and np.array_equal(b.hand[1], np.eye(4) * 2)
    assert np.allclose(b.grid.at(3, 4), a.grid.at(3, 4)) and np.allclose(b.loose[0].center, [0.5, 0.6])
    moved = SimpleNamespace(T_base_table=np.eye(4) * 1.1, T_flange_cam=np.eye(4), tip=np.zeros(3))
    assert not U.Notes("right", cal, design, f).load() and not U.Notes("left", cal, design[:1], f).load()
    assert not U.Notes("left", moved, design, f).load()              # recalibrated since
    old = f.read_text().replace('"time": ', '"time": -')
    f.write_text(old)
    assert not b.load()
    b.forget()
    assert not f.exists()


def test_a_hard_knock_backs_off():
    b, w, place = builder()
    w.T = b.shifted(w.T, z=0.10 - w.tip()[2])
    w.push_back = lambda: 90.0 if w.tip()[2] < 0.095 else 0.0
    with pytest.raises(U.BuildError, match="too much force"):
        b.push(0.02, 40.0, b.rest())
    assert w.tip()[2] > 0.096


@pytest.mark.parametrize("bricks, why", [
    ([U.Brick(30, 15)], "off the plate"), ([U.Brick(4, 4), U.Brick(6, 4)], "already is"),
    ([U.Brick(4, 4, 1)], "nothing under"), ([U.Brick(4, 4), U.Brick(7, 4, 1)], "nothing under its middle"),
    ([U.Brick(4, 4), U.Brick(4, 6)], "no room for the fingers"),
    ([U.Brick(4, 4), U.Brick(5, 4, 1), U.Brick(8, 4)], "goes under")])
def test_impossible_designs_are_refused(bricks, why):
    with pytest.raises(U.BuildError, match=why):
        U.check_design(bricks)


def test_loose_bricks_from_above():
    cv2 = pytest.importorskip("cv2")
    T = transform(np.diag([1.0, -1, -1]), [0.0, 0.0, 1.0])
    im = np.full((720, 1280, 3), 200, np.uint8)
    for x, y, l, w in ((0.1, 0.1, 0.0318, 0.0158), (-0.2, 0.05, 0.0318, 0.0158), (0.0, -0.1, 0.09, 0.0158)):
        c = np.array([[x + i * l / 2, y + j * w / 2, BRICK] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        q = (c - T[:3, 3]) @ T[:3, :3]
        uv = np.column_stack([q[:, 0] / q[:, 2] * OPT.fx + OPT.cx, q[:, 1] / q[:, 2] * OPT.fy + OPT.cy])
        cv2.fillPoly(im, [np.rint(uv).astype(np.int32)], (200, 80, 20))
    found = sorted(loose_bricks(im, OPT, T), key=lambda b: b[0])
    assert len(found) == 2 and np.linalg.norm(found[1] - [0.1, 0.1]) < 0.004


@pytest.mark.parametrize("near", [(19, 15), (17.5, 15.5), (21.5, 15.5)])         # a stud, and where bricks' middles go
@pytest.mark.parametrize("arm", ["left", "right"])
def test_studs_in_real_pictures(arm, near, tmp_path):
    import json
    cv2 = pytest.importorskip("cv2")
    from urcell.calibration import Calibration
    from urcell.studs import find_studs
    folder = REPO_ROOT / "calibration" / "plate-2026-12-23" / arm
    if not folder.exists():
        pytest.skip("the plate pictures aren't here")
    cal = Calibration.load(arm)
    saved = json.loads(U.PLATE_FILE.read_text(encoding="utf-8"))
    then = tmp_path / "plate.json"                        # the height that goes with these pictures, not what a build felt since
    then.write_text(json.dumps({"T_bench_plate": saved["T_bench_plate"]}))
    guess, z = U.plate_grid(cal, then)
    off = []
    for k, e in list(json.loads((folder / "meta.json").read_text()).items())[:6]:
        T = inverse(cal.T_base_table) @ np.array(e["F"]) @ cal.T_flange_cam
        g = find_studs(cv2.imread(str(folder / f"{k}.png")), cal.optics, T, guess, near, z)
        off.append(np.linalg.norm(g.at(*near) - guess.at(*near)))
    assert np.median(off) < 0.0015 and max(off) < 0.003


def test_steering_moves_the_hand_straight_without_turning_it():
    from types import SimpleNamespace
    from urcell.kinematics import flange_pose
    b, w, place = builder()
    q0, sent = np.radians([51.8, -60.7, 94.5, -116.9, -55.2, -11.6]), []
    w.joints = lambda: q0
    from urcell.kinematics import lowest_point
    w.cfg = SimpleNamespace(tool_length=0.16)

    def stream(hz, floor):
        def send(q):
            assert lowest_point(q, 0.16)[0] >= floor                 # the real stream refuses to go lower
            sent.append(q)
        assert lowest_point(q0, 0.16)[0] - 0.005 < floor             # and it is no free pass
        return contextlib.nullcontext(SimpleNamespace(send=send))
    w.stream = stream
    want = np.array([0.0012, -0.0009, -0.0032])                      # as deep as _slide may go
    with b._nudging() as send:
        send(want)
    A, B = flange_pose(q0), flange_pose(sent[0])
    assert np.linalg.norm(b.p.cal.T_base_table[:3, :3].T @ (B[:3, 3] - A[:3, 3]) - want) < 3e-5
    assert np.abs(A[:3, :3].T @ B[:3, :3] - np.eye(3)).max() < 1e-4


@pytest.mark.parametrize("stiff, clutch, error", [(20e3, 3, (-0.0002, 0.0001)), (50e3, 3, (0.0002, 0.0002)), (100e3, 12, (0.0013, 0.0003)),
                                                  (20e3, 12, (-0.0008, 0.0010)), (100e3, 3, (0.0005, -0.0011))])
def test_soft_or_stiff_arms_and_weak_or_strong_studs(monkeypatch, stiff, clutch, error):
    import test_build
    monkeypatch.setattr(test_build, "STIFF", stiff)
    b, w, place = builder(error=error, clutch=clutch)
    place(U.Brick(14, 15))
    assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5) and w.worst < U.HARD_LIMIT


PAINT = {"brown": (70, 95, 160), "blue": (200, 80, 20), "red": (20, 25, 200), "orange": (24, 120, 250), "yellow": (40, 200, 240), "green": (60, 130, 30)}      # BGR


def on_wood(bricks):
    cv2 = pytest.importorskip("cv2")
    T = transform(np.diag([1.0, -1, -1]), [0.0, 0.0, 0.5])
    im = np.full((720, 1280, 3), (150, 185, 225), np.uint8)
    for (x, y), colour in bricks:
        c = np.array([[x + i * 0.0159, y + j * 0.0079, BRICK] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        q = (c - T[:3, 3]) @ T[:3, :3]
        uv = np.column_stack([q[:, 0] / q[:, 2] * OPT.fx + OPT.cx, q[:, 1] / q[:, 2] * OPT.fy + OPT.cy])
        cv2.fillPoly(im, [np.rint(uv).astype(np.int32)], colour)
    return im, T


def test_every_colour_is_told_apart():
    at = {c: np.array([-0.20 + 0.08 * i, 0.02]) for i, c in enumerate(PAINT)}
    im, T = on_wood([(at[c], PAINT[c]) for c in PAINT])
    found = coloured_bricks(im, OPT, T)
    assert sorted(s.colour for s in found) == sorted(PAINT)
    assert all(np.linalg.norm(s.xy - at[s.colour]) < 0.004 and abs(s.yaw) < 0.05 for s in found)
    assert [s.colour for s in coloured_bricks(im, OPT, T, {"red"})] == ["red"]
    for c in PAINT:                                       # close up: the right one is found, a wrong colour is not
        got = find_brick_2x4(im, OPT, T, at[c] + 0.002, colour=c)
        assert np.linalg.norm(got.center - at[c]) < 0.0015 and got.colour == c
        with pytest.raises(U.VisionError, match="no "):
            find_brick_2x4(im, OPT, T, at[c], colour="green" if c != "green" else "red")


def test_a_lamp_on_the_wood_is_only_white_if_white_is_wanted():
    im, T = on_wood([((0.0, 0.0), (250, 250, 250))])
    assert coloured_bricks(im, OPT, T) == [] and [s.colour for s in coloured_bricks(im, OPT, T, {"white"})] == ["white"]


def test_colours_in_a_design(tmp_path):
    f = tmp_path / "d.yaml"
    f.write_text("bricks:\n  - {at: [10, 10], colour: red}\n  - {at: [20, 10]}\n")
    assert [b.colour for b in U.load_design(f)] == ["red", None]
    f.write_text("bricks:\n  - {at: [10, 10], colour: rde}\n")
    with pytest.raises(U.BuildError, match="rde"):
        U.load_design(f)


@pytest.mark.parametrize("deg", [0, 35, 90, -60])
def test_a_brick_lying_any_way_is_seen(deg):
    cv2 = pytest.importorskip("cv2")
    im, T = on_wood([])
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    for at, studs in (((-0.05, 0.0), (4, 2)), ((0.05, 0.02), (2, 2))):
        p = np.array([[x * studs[0] * PITCH / 2, y * PITCH] for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) @ [[c, s], [-s, c]] + at
        q = (np.column_stack([p, np.full(4, BRICK)]) - T[:3, 3]) @ T[:3, :3]
        cv2.fillPoly(im, [np.rint(q[:, :2] / q[:, 2:] * [OPT.fx, OPT.fy] + [OPT.cx, OPT.cy]).astype(np.int32)], PAINT["red"])
    long, square = sorted(coloured_bricks(im, OPT, T, {"red"}, {(4, 2), (2, 2)}), key=lambda x: x.xy[0])
    assert long.studs == (4, 2) and square.studs == (2, 2)
    off = (long.yaw - math.radians(deg) + math.pi / 2) % math.pi - math.pi / 2
    assert abs(off) < math.radians(6)
    got = find_brick_2x4(im, OPT, T, square.xy, studs=(2, 2), colour="red")
    assert got.studs == (2, 2) and np.linalg.norm(got.center - [0.05, 0.02]) < 0.0015


def test_which_way_the_fingers_go():
    turned, square = U.Brick(10, 10, 0, 2, 4), U.Brick(10, 10, 0, 2, 2)
    assert U.Brick(10, 10).finger_turns([]) == [0.0] and turned.finger_turns([]) == [math.pi / 2]
    assert square.finger_turns([]) == [0.0, math.pi / 2]
    assert square.finger_turns([U.Brick(12, 10)]) == [0.0]            # a brick on its right: the fingers go in front and behind
    assert turned.finger_turns([U.Brick(13, 10)]) == []
    assert turned.touch([]) == (10.5, 11) and U.Brick(10, 10).touch([]) == (11, 10.5)
    U.check_design([turned, U.Brick(9, 11, 1)])
    with pytest.raises(U.BuildError, match="tip"):
        U.check_design([turned, U.Brick(11, 10, 1, 2, 2)])


def test_a_turned_and_a_square_brick_go_on():
    for brick in (U.Brick(14, 15, 0, 2, 4), U.Brick(14, 15, 0, 2, 2)):
        b, w, place = builder()
        b.see_brick = lambda rough: Loose(LOOSE_AT, YAW + 0.02, 0.8, None, brick.size)
        assert abs(place(brick).height_error) < 0.0004
        assert w.placed[0]["sunk"] == pytest.approx(STUD, abs=1e-5)


def test_a_square_brick_is_gripped_where_there_is_room():
    b, _, _ = builder()
    at = np.array([0.2, 0.05])
    b.seen = [U.Seen(at, "blue", 0.0, (2, 2)), U.Seen(at + [0, 0.043], "brown", math.pi / 2)]        # as they lay on 2026-12-24
    assert b.grip_yaws(at) == [math.pi / 2]                           # its length up the table, so the fingers go left and right
    assert b.grip_yaws(at + [0, 0.043]) == [math.pi / 2]
    b.seen = [U.Seen(at, "red", 0.0), U.Seen(at + [0, 0.03], "red", 0.0)]
    assert b.grip_yaws(at) == []
