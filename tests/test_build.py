"""The brick-pressing routine against a fake arm that feels studs, and the design rules."""
import contextlib
from dataclasses import replace
import math
from types import SimpleNamespace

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
from urcell.vision import VisionError
from urcell.studs import BRICK, PITCH, STUD, Grid, Loose, Seen, coloured_bricks, find_brick_2x4, loose_bricks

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
        self.up, self.stands, self.dropped = 0.0, 0.0, []       # how much higher than thought the held brick sits; pressed onto the table by
        self.solid, self.low, self.lean, self.edges = False, False, np.zeros(2), 0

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
            under = z - TIP_CLEARANCE + self.up
            if np.linalg.norm(self.cell(np.array([x, y])) - self.target) * PITCH > 0.02:                   # not at its place on the plate: the table
                self.stands = max(0.0, -under)
                return self.stands * STIFF
            floor = self.level() - b["sunk"]
            if self.solid:                                # the bricks beside it are in the way: their studs from above, their ends from beside
                self.lean = np.zeros(2)
                for o in self.placed:
                    d, high = at - o["mid"], o["under"] + BRICK + STUD
                    into = 4 - 0.025 - abs(d[0])
                    if o["layer"] != self.layer or abs(d[1]) > 1.9 or into <= 0 or under >= high:
                        self.low = under < high - 0.0005 if into <= 0 or under >= high else self.low
                        continue
                    if not self.low:
                        self.edges += high - under > 0.0004
                        return (high - under) * STIFF
                    self.lean = np.array([math.copysign(into * PITCH * 25e3, d[0]), 0.0])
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
        if self.holding and self.solid:
            side[:2] = np.array([math.cos(YAW) * self.lean[0] - math.sin(YAW) * self.lean[1], math.sin(YAW) * self.lean[0] + math.cos(YAW) * self.lean[1]])
        if self.holding and self.held["sunk"] > 0.0001:                             # the studs push back sideways
            x, y, _ = self.tip()
            off = (self.cell(np.array([x, y]) + self.error) - self.target) * PITCH
            side[:2] += -25e3 * np.array([math.cos(YAW) * off[0] - math.sin(YAW) * off[1], math.sin(YAW) * off[0] + math.cos(YAW) * off[1]])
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
        x, y, z = self.tip()
        if self.holding and np.linalg.norm(self.cell(np.array([x, y])) - self.target) * PITCH > 0.02:
            self.dropped.append(z - TIP_CLEARANCE + self.up)     # its height over the table when let go
        elif self.holding:
            self.placed.append({**self.held, "mid": np.array(self.target), "under": self.level(), "layer": self.layer})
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
    assert np.abs(np.diff(steps[:, 1:3], axis=0)).max() < 1.05 * U.SLIDE * U.TICK                # it glides: no jumps, never lifted off
    sliding = steps[(np.arange(len(steps)) > 40) & (steps[:, 3] > steps[60, 3] - 0.0001)]
    assert sliding[:-20, 0].min() > 2 and steps[:, 0].max() < 30
    assert place(U.Brick(18, 15)).searched < 1.5 + U.GAP / U.SLIDE      # beside the first one: it slides over from GAP away


def test_what_was_passed_too_fast_is_found_on_the_way_back():
    b, w, place = builder(error=(0.0009, -0.0005))
    b.p.log, w.blocked = lambda text: setattr(w, "blocked", w.blocked and "back the same way" not in text), True
    r = place(U.Brick(14, 15))
    assert not w.blocked and np.linalg.norm(r.found + [0.0009, -0.0005]) < 0.0004 and w.worst < U.HARD_LIMIT
    assert U.REACH ** 2 * math.pi / U.RING / U.SLIDE < r.searched < 40
    steps = np.array(w.trace)
    assert np.abs(np.diff(steps[:, 1:3], axis=0)).max() < 1.05 * U.SLIDE * U.TICK        # no jump where it turns back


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
    assert np.linalg.norm(looks[1] - looks[0]) == pytest.approx(0.13, abs=1e-4)      # 65 mm to one side, then to the other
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


def mending(high, at=(0.0, 0.0), turn=0.0, times=1, colour=None, error=None, felt=None):
    """A brick goes on, and then its top is `high` off that many times; the camera says it is there, or raises error."""
    b, w, place = builder()
    b.mends, notes, looks, ends = 2, [], [], []
    b.note = lambda state, T: notes.append(state)
    real, n = b.press_top, []

    def press_top(brick, T, top, both=False):
        ends.append(both)
        n.append(1)
        if len(n) <= times:
            b.rise()
            raise U.Astray("made to stand up", high)
        return real(brick, T, top, both)

    def see_on(brick, want, top):
        looks.append(brick)
        if error:
            raise error
        return Loose(want + at, YAW + turn, 0.9, colour)
    def touch(brick):
        if felt is None:
            raise U.Missing("nothing there")
        return felt
    b.press_top, b.see_on, b.touch, b.fallen = press_top, see_on, touch, lambda brick: None
    return b, w, place, notes, looks, ends


def test_a_brick_that_is_nearly_down_is_pressed_at_both_ends():
    b, w, place, notes, looks, ends = mending(0.0009)
    assert abs(place(U.Brick(14, 15)).height_error) < 0.0004
    assert len(looks) == 2 and ends == [False, True] and notes == ["held", "held", "let go", "astray", None]


def test_nothing_is_pressed_where_the_camera_sees_no_brick():
    b, w, place, notes, looks, ends = mending(0.0017, error=U.Missing("there is no brick there"))
    with pytest.raises(U.GaveUp, match="no spare 2x4 brick left"):
        place(U.Brick(14, 15))
    assert ends == [False] and notes[-1] == "astray" and w.tip()[2] > 0.09


def test_a_reflection_is_not_an_empty_place():
    """Real, 2026-12-25: a lamp made a blue 2x2's whole top white."""
    b, w, place, notes, looks, ends = mending(0.0017, error=U.Missing("there is no blue brick there"), felt=0.0017)
    b.fresh = lambda brick: pytest.fail("another one on top of it")
    with pytest.raises(U.GaveUp, match="something is there"):
        place(U.Brick(14, 15))
    assert ends == [False]


def test_closed_empty_jaws_hold_nothing():
    assert not U.Builder.has_brick(G.GripperState(True, G.HOLDING, 37, 0))                        # as read after a press, 2026-12-25


def test_a_brick_the_camera_cannot_place_is_left_alone():
    from urcell.vision import VisionError
    b, w, place, notes, looks, ends = mending(0.0017, error=VisionError("that isn't a 2x4 brick: 64 x 16 mm"))
    with pytest.raises(U.GaveUp, match="64 x 16"):
        place(U.Brick(14, 15))
    assert ends == [False] and len(looks) > 1                        # it did look from elsewhere too


def test_putting_right_ends_and_the_aim_forgets_what_failed():
    one = PITCH * np.array([math.cos(YAW), math.sin(YAW)])          # a whole stud: anywhere else it can't be on
    b, w, place, notes, looks, ends = mending(0.0017, at=tuple(one), times=99)
    b.learned, grips = np.array([0.0003, 0.0]), []
    real = b.grip
    b.grip = lambda brick, loose, under=0.0, *_, **kw: real(brick, loose) if not under else grips.append((loose.center, under))
    with pytest.raises(U.GaveUp, match="That was try 3"):
        place(U.Brick(14, 15))
    assert len(grips) == 2 and np.allclose(grips[0][0], b.grid.at(*U.Brick(14, 15).middle) + one) and grips[0][1] == b.plate_z
    assert np.allclose(b.learned, [0.0003, 0.0]) and ends == [False]


def test_a_brick_that_will_not_go_on_is_gripped_afresh():
    """Crooked in the jaws, so its studs are never found: back to the table with it, look, once more."""
    b, w, place = builder(error=(0.003, 0.0))
    b.mends, stock, opened, real = 2, [], [], w.open
    b.see_on = lambda brick, want, top: Loose(want, YAW, 0.9)

    def opens(**kw):
        opened.append(w.tip())
        if w.holding and np.linalg.norm(w.tip()[:2] - LOOSE_AT) < 0.001:       # where it came from
            assert w.tip()[2] < 0.006
            w.holding, w.error = False, np.zeros(2)
        real(**kw)
    w.open, b.restock = opens, stock.append
    assert abs(place(U.Brick(14, 15)).height_error) < 0.0004
    assert len(stock) == 2 and b.tries == {U.Brick(14, 15): 1} and w.worst < U.HARD_LIMIT


def test_the_hand_stays_over_what_is_built():
    from urcell.kinematics import flange_pose
    b, w, place = builder()
    place(U.Brick(14, 15))
    b.built = [U.Brick(14, 15, k) for k in range(8)]
    q0, base = np.radians([51.8, -60.7, 94.5, -116.9, -55.2, -11.6]), inverse(b.p.cal.T_base_table)
    tip = (base @ flange_pose(q0) @ np.r_[b.p.cal.tip, 1])[:3]
    b.grid = Grid(tip[:2] - Grid(np.zeros(2), YAW, 0, 0, 1).at(15.5, 15.5), YAW, 90, 0.0002, 1.0)       # the hand is right over it
    b.plate_z = tip[2] - 8 * BRICK - 0.020
    assert b.tower(np.array([q0, q0])) is None
    b.plate_z += 0.012
    assert "already built" in b.tower(np.array([q0, q0]))
    b.built = b.built[:1]
    assert b.tower(np.array([q0, q0])) is None                       # one layer is no obstacle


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


def test_a_touch_that_read_too_low_is_made_again():
    """2026-12-29, rehearsal: felt 0.8 mm too low by a hand that stopped late, and no brick passed after that."""
    b, w, place = builder()
    b.survey((15.5, 15.5), 0, 0.21, (15, 15.5), 0)
    right, real, felt = b.plate_z, b.feel, []

    def feel(*a, **kw):
        z, zero = real(*a, **kw)
        felt.append(z)
        return z - (0.0015 if len(felt) == 1 else 0.0), zero
    b.feel = feel
    b.survey((15.5, 15.5), 0, 0.21, (15, 15.5), 0)
    assert len(felt) >= 2 and b.plate_z == pytest.approx(right, abs=1e-4)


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
    folders = sorted((REPO_ROOT / "calibration").glob(f"plate-*/{arm}"))       # the newest go with the present camera mount
    if not folders:
        pytest.skip("the plate pictures aren't here")
    folder = folders[-1]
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


def on_wood(bricks, sides=False):
    cv2 = pytest.importorskip("cv2")
    T = transform(np.diag([1.0, -1, -1]), [0.0, 0.0, 0.5])
    im = np.full((720, 1280, 3), (150, 185, 225), np.uint8)
    for (x, y), colour in bricks:
        c = np.array([[x + i * 0.0159, y + j * 0.0079, z] for z in (0.0, BRICK) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        q = (c - T[:3, 3]) @ T[:3, :3]
        uv = np.rint(np.column_stack([q[:, 0] / q[:, 2] * OPT.fx + OPT.cx, q[:, 1] / q[:, 2] * OPT.fy + OPT.cy])).astype(np.int32)
        if sides:                                         # they are a little darker than the top
            cv2.fillConvexPoly(im, cv2.convexHull(uv), tuple(int(0.8 * k) for k in colour))
        cv2.fillPoly(im, [uv[4:]], colour)
    return im, T


def test_every_colour_is_told_apart():
    at = {c: np.array([-0.20 + 0.08 * i, 0.02]) for i, c in enumerate(PAINT)}
    im, T = on_wood([(at[c], PAINT[c]) for c in PAINT])
    found = coloured_bricks(im, OPT, T)
    assert sorted(s.colour for s in found) == sorted(PAINT)
    assert all(np.linalg.norm(s.xy - at[s.colour]) < 0.004 and abs(s.yaw) < 0.05 for s in found)
    assert [s.colour for s in coloured_bricks(im, OPT, T, {"red"})] == ["red"]
    im, T = on_wood([(at[c], {**PAINT, "brown": (40, 85, 126), "yellow": (22, 119, 190)}[c]) for c in PAINT], sides=True)      # as the wrist cameras see it
    for c in PAINT:                                       # close up: the right one is found, a wrong colour is not
        got = find_brick_2x4(im, OPT, T, at[c] + 0.002, colour=c)
        assert np.linalg.norm(got.center - at[c]) < 0.0025 and got.colour == c     # the drawing leaves out the lens: up to 1.5 mm at its rim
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


def test_a_brick_in_a_wall_can_be_taken_off_again():
    """The open jaws go round it with its neighbours, in line with it, between them; one pushed out of line is in their way."""
    b, w, _ = builder()
    b.grid, brick = w.grid, U.Brick(12, 15, 0, 2, 2)
    b.built = [U.Brick(8, 15), U.Brick(14, 15)]
    c = b.grid.at(*brick.middle)
    assert b.grip_yaws(c, YAW, (2, 2), b.standing(brick)) == [YAW]
    aside = c + 0.006 * np.array([-math.sin(YAW), math.cos(YAW)])
    assert b.grip_yaws(aside, YAW, (2, 2), b.standing(brick)) == []
    assert b.grip_yaws(c, YAW, (4, 2), [U.Seen(b.grid.at(12.5, 19.5), None, YAW)]) == []                  # beside it: a finger needs that


def test_colours_measured_through_the_wrist_cameras():
    """Medians and extremes from a real close-up, 2026-12-25: with narrower limits the left arm missed 12 of its 13 bricks."""
    from urcell.studs import colour_mask
    cv2 = pytest.importorskip("cv2")
    seen = {"red": ((17, 30, 148), (61, 68, 152), (34, 47, 155)), "brown": ((40, 85, 126), (41, 88, 123), (27, 76, 116), (40, 83, 123)), "yellow": ((22, 119, 190), (17, 95, 167), (6, 111, 197)),
            None: ((113, 141, 166), (131, 174, 191), (98, 134, 156), (149, 167, 180), (119, 156, 172), (86, 125, 148))}      # BGR; None: wood
    for what, colours in seen.items():
        hsv = cv2.cvtColor(np.array([colours], np.uint8), cv2.COLOR_BGR2HSV)
        for c in ("red", "brown", "yellow", "blue"):
            assert (colour_mask(hsv, c) > 0).all() if c == what else not colour_mask(hsv, c).any(), (what, c)


def test_brown_is_told_from_dark_and_bright_wood():
    """The right arm took dark wood for brown, 2026-12-25: a brick is judged against the wood beside it, however bright the picture."""
    from urcell.studs import on_wood_mask
    cv2 = pytest.importorskip("cv2")
    for light in (0.55, 0.8, 1.0, 1.25):
        flat = np.empty((257, 257, 3), np.float32)
        flat[:] = np.array([100, 132, 156]) * light
        flat[60:200, :60] *= 0.8                              # a darker board in the table
        flat[96:160, 65:192] = np.array([40, 85, 126]) * light
        on = on_wood_mask(np.clip(flat, 0, 255).astype(np.uint8), "brown") > 0
        assert on[100:156, 70:187].mean() > 0.98 and on[:85].mean() < 0.01 and on[172:].mean() < 0.01 and on[64:196, :55].mean() < 0.01, light


@pytest.mark.parametrize("beside, there", [(18, 14), (10, 14)])                   # the new one goes after, or before, the one already on
@pytest.mark.parametrize("error", [(0.0, 0.0), (0.0011, 0.0004), (-0.0011, 0.0004), (0.0008, -0.0009), (-0.0008, -0.0009)])
def test_a_brick_goes_down_beside_another_without_landing_on_it(beside, there, error):
    """Real bricks are solid, 0.2 mm apart, and the aim is up to 1.1 mm off: brick 7 of the house met the edge of brick 6, 2026-12-25."""
    b, w, place = builder(error=error)
    place(U.Brick(there, 15))
    w.solid, b.learned = True, np.zeros(2)                # as if nothing had been learned from the first one
    r = place(U.Brick(beside, 15))
    assert w.placed[1]["sunk"] == pytest.approx(STUD, abs=1e-5) and abs(r.height_error) < 0.0004
    assert w.edges == 0 and w.worst < U.HARD_LIMIT and np.linalg.norm(r.found) < 0.002


def test_an_edge_in_the_way_is_no_reason_to_give_up():
    b, w, place = builder(error=(-0.0024, 0.0))           # more than the gap allows for
    b.away, said = np.zeros(2), []
    b.p.log = said.append
    from urcell.pick import PickError
    b.grid, b.built, b.plate_z = w.grid, [U.Brick(14, 15)], w.top
    b.away = b.away_from(U.Brick(18, 15))
    assert b.away @ np.array([math.cos(YAW), math.sin(YAW)]) == pytest.approx(1.0)
    downs, feel = [], b.feel

    def bumps(T, expect, **kw):
        downs.append(T[:3, 3].copy())
        if len(downs) < 3:
            raise PickError("touched something on the way down (16 N); stopped and backed off")
        raise RuntimeError("far enough")
    b.feel = bumps
    with pytest.raises(RuntimeError, match="far enough"):
        b.search(w.T.copy(), 0.0)
    steps = [np.linalg.norm(q - p) for p, q in zip(downs, downs[1:])]
    assert steps == pytest.approx([0.0015, 0.0015], abs=1e-6) and sum("coming down" in s for s in said) == 2
    b.feel = lambda T, expect, **kw: (_ for _ in ()).throw(PickError("touched something on the way down (16 N); stopped and backed off"))
    with pytest.raises(U.InHand):                         # then it goes back to the table and is gripped again
        b.search(w.T.copy(), 0.0)


def test_a_held_brick_can_go_back_to_where_it_came_from_after_a_restart():
    """The notes still list it at its old place, so that seemed taken, by itself: brick 7 of the house, 2026-12-25."""
    b, w, place = builder()
    place(U.Brick(14, 15))
    lay = replace(b.loose, colour="brown")
    b.mends, b.seen, b.source, b.T_held = 2, [Seen(lay.center, "brown", lay.yaw, (4, 2))], lay, w.T.copy()
    with pytest.raises(U.BuildError):                     # as long as it counts as lying there, and nowhere near is on the table
        b.p.on_table = lambda xy: False
        b.set_down(U.Brick(18, 15))
    del b.p.on_table
    w.holding, w.held, b.put = True, dict(sunk=0.0), lambda brick, T: "put"
    assert b.go_on(U.Brick(18, 15), ("held", w.T.copy()), lay) == "put" and b.seen == []


@pytest.mark.parametrize("up", [0.0, 0.004, 0.011, -0.002])
def test_a_brick_is_only_let_go_once_it_stands_on_the_table(up):
    """Let go a few mm up, brick 16 of the house tipped onto its side, 2026-12-25. Pressing can push a brick up in the fingers."""
    b, w, place = builder()
    place(U.Brick(14, 15))
    T = b.shifted(w.T, *(LOOSE_AT - w.tip()[:2]), TIP_CLEARANCE + 0.001 - w.tip()[2])
    w.T, w.holding, w.held, w.up = b.shifted(T, z=0.02), True, dict(sunk=0.0), up
    b.land(T)
    assert w.stands > 0 and w.worst < U.HARD_LIMIT
    w.open()
    assert -0.001 < w.dropped[-1] <= 0.0
    w.T, w.holding, w.up = b.shifted(T, z=0.02), True, 0.05                              # nothing there to stand on: it isn't let go
    with pytest.raises(U.BuildError, match="wasn't felt|fell out"):
        b.land(T)
    assert w.holding and len(w.dropped) == 1


def test_a_brick_a_little_too_low_is_on():
    """It can't go on too far. Brick 18 of the house was taken off again for being 0.8 mm too low, 2026-12-25."""
    assert U.is_down(-0.0008) and U.is_down(-0.0025) and U.is_down(0.0006)
    assert not U.is_down(0.0010) and not U.is_down(-0.0096)          # standing up; not there at all


@pytest.mark.parametrize("hold, comes", [(4.0, True), (25.0, False)])
def test_a_brick_that_holds_on_is_not_pulled_off(hold, comes):
    """Four blue ones came out of the model in one piece, 2026-12-25."""
    b, w, place = builder()
    place(U.Brick(14, 15))
    T = w.T.copy()
    w.holding, w.held, pulled = True, dict(sunk=0.0), []

    def push_back():                                      # it pulls at the hand, more the farther up, until it comes off
        up = w.tip()[2] - (inverse(b.p.cal.T_base_table) @ T @ np.r_[b.p.cal.tip, 1])[2]
        f = min(hold, up * 20e3) if w.holding and 0 < up < 0.0025 else 0.0
        pulled.append(f)
        return -f
    w.push_back, real = push_back, w.open
    opened = []
    w.open = lambda **kw: (opened.append(1), setattr(w, "holding", False), setattr(w, "closed", False))
    if comes:
        b.lift_off(T, b.shifted(T, z=0.1))
        assert w.holding and not opened
    else:
        with pytest.raises(U.Firm):
            b.lift_off(T, b.shifted(T, z=0.1))
        assert opened and max(pulled) < 16                # let go long before it could come off


@pytest.mark.parametrize("beside, fell", [(0.003, False), (0.010, False), (0.021, True)])
def test_a_brick_far_beside_a_wall_lies_below_it(beside, fell):
    b, w, place = builder()
    b.grid, b.built, b.mends, asked = w.grid, [U.Brick(14, 15, k) for k in range(3)], 2, []
    across = np.array([-math.sin(YAW), math.cos(YAW)])
    brick = U.Brick(14, 15, 3)
    at = Loose(w.grid.at(*brick.middle) + beside * across, YAW + 1.5, 0.9)
    assert b.can_lie_there(brick, at) != fell
    b.see_on, b.lost, b.grip = lambda *a: at, lambda brick, **kw: asked.append("lost") or np.eye(4), lambda *a, **kw: asked.append("gripped up there") or np.eye(4)
    b.touch = lambda brick: None
    b.take_up(brick)
    assert asked == (["lost"] if fell else ["gripped up there"])


@pytest.mark.parametrize("felt, says", [(None, U.Missing), (0.0, VisionError)])
def test_seeing_only_its_neighbours_means_it_is_not_there(felt, says):
    """A dropped brick was taken for the brick of its colour beside its place, and given up (rehearsal, 2026-12-25)."""
    b, w, place = builder()
    b.grid, b.built = w.grid, [U.Brick(14, 15, 0, colour="brown"), U.Brick(18, 15, 0, colour="brown"), U.Brick(18, 15, 1, colour="brown")]
    beside = Loose(w.grid.at(*U.Brick(18, 15).middle), YAW, 0.9, "brown", (4, 2))
    b.see_on = lambda *a: beside

    def touch(brick):
        if felt is None:
            raise U.Missing("nothing there")
        return felt
    b.touch = touch
    with pytest.raises(says) as e:
        b.find_on(U.Brick(14, 15, 1, colour="brown"))
    assert isinstance(e.value, U.Missing) == (felt is None)


def test_a_brick_that_resists_is_never_pulled_harder():
    """The user's rule, 2026-12-28, after three brown bricks came out in one column."""
    assert U.PULL <= 6.0 and not hasattr(U, "PULL_WRONG")


def test_an_aim_that_finds_no_studs_is_forgotten():
    """Learned on straight bricks, the correction is turned with the hand for one lying across: it doubled the error (rehearsal)."""
    b, w, place = builder()
    b.mends, seen = 2, []
    b.learned = np.array([0.001, 0.001])
    b.afresh = lambda brick: seen.append(b.learned.copy()) or (lambda: "on")
    tries = iter([U.InHand("the studs weren't found within 2.8 mm of the aim")])

    def step():
        for e in tries:
            raise e
    assert b.finish(U.Brick(14, 15), step) == "on" and not seen[0].any()


@pytest.mark.parametrize("sure", [True, False])
def test_one_that_resists_stays_and_if_it_is_wrong_a_person_is_asked(sure):
    b, w, place = builder()
    b.grid, b.built, pulls = w.grid, [U.Brick(14, 15, 0)], []
    brick = U.Brick(14, 15, 1)
    at = Loose(w.grid.at(*brick.middle) + np.array([0.006, 0.0]), YAW, 0.9)

    def look(brick, *a, **kw):
        b.sure = sure
        return at

    def grip(*a, **kw):
        pulls.append(1)
        raise U.Firm("it holds on")
    b.look_on, b.grip, b.touch = look, grip, lambda brick: None
    b.ready = lambda *a, **kw: np.eye(4)
    b.rise = lambda *a, **kw: None
    if sure:
        with pytest.raises(U.GaveUp, match=U.ASK):
            b.take_up(brick)
    else:
        assert callable(b.take_up(brick))              # it stays, and is pressed
    assert pulls == [1]


@pytest.mark.parametrize("error", [(0.0, 0.0), (0.0009, -0.0005)])
def test_one_caught_away_from_its_neighbour_is_slid_over_before_it_is_pressed(error):
    """Brick 22 went 1.7 mm in at the first touch, 1.6 mm from its place, and pressing never got it on (2026-12-28)."""
    b, w, place = builder(error=error)
    place(U.Brick(14, 15))
    said, real, calls = [], b.feel, []
    b.p.log = said.append

    def caught(T, expect, **kw):
        first, zero = real(T, expect, **kw)
        if "slack" not in kw or calls:
            return first, zero
        calls.append(1)
        return expect - 0.0017, zero
    b.feel = caught
    r = place(U.Brick(18, 15))
    assert calls and any("sliding it over first" in s for s in said)
    assert abs(r.height_error) < 0.0004 and np.linalg.norm(r.found) < 0.0005 and w.worst < U.HARD_LIMIT
    assert w.placed[-1]["sunk"] == pytest.approx(STUD, abs=1e-5)


@pytest.mark.parametrize("reads, presses, on", [((1.1, 0.0), 4, True), ((1.4, 0.0), 4, True), ((1.1, 1.1), 4, False), ((1.6, 1.6), 4, False),
                                                ((1.4, 1.0, 0.0), 7, True), ((1.4, 1.0, 0.7), 7, False), ((1.8, 1.8), 4, False)])
def test_one_end_still_up_is_pressed_at_both_ends_at_once(reads, presses, on):
    """16, 21, 27 and 29 of the house stopped 1.0 to 1.1 mm up, 3, 8, 10, 16 and 26 at 1.4 to 1.6; both ends brought 21 and 28 down
    (2026-12-28). Once more only if that brought something. reads: mm too high after the middle, after one round, after two."""
    from types import SimpleNamespace
    b, w, place = builder()
    place(U.Brick(14, 15))
    b.mends, n = 3, []
    b.neighbour = lambda brick: 1
    b.go = b.rise = lambda *a, **kw: None

    def press(want):
        n.append(1)
        return want + reads[(len(n) + 1) // 3] / 1000
    b.press = press
    b.p.gripper = SimpleNamespace(begin=lambda *a: None, move=lambda *a, **kw: None)
    T = b.over(U.Brick(18, 15), b.plate_z + U.TIP_CLEARANCE)[0]
    if on:
        assert abs(b.press_top(U.Brick(18, 15), T, b.plate_z)[0]) < 1e-6
    else:
        with pytest.raises(U.Astray):
            b.press_top(U.Brick(18, 15), T, b.plate_z)
    assert len(n) == presses                             # never without end: the first version pressed for ever


@pytest.mark.parametrize("errors, up", [([0.0006, 0.0005, 0.0006], 0.0006), ([0.0006, 0.0, 0.0006], 0.0), ([0.0005, 0.0005], 0.0),
                                        ([-0.0006, -0.0005, -0.0006], 0.0), ([0.0005] * 9, 0.0005)])
def test_the_plate_felt_too_low_is_noticed_from_the_bricks(errors, up):
    b, w, place = builder()
    z = b.plate_z
    for e in errors:
        b.level(e)
    assert b.plate_z - z == pytest.approx(up, abs=1e-9)


@pytest.mark.parametrize("d, wrong", [((-0.010, 0.0015), False), ((0.008, 0.0), True), ((0.0, -0.0085), True), ((0.0005, 0.0), False)])
def test_a_brick_that_is_down_can_only_be_whole_studs_off(d, wrong):
    """Brick 13, 2026-12-28: right, but seen 10.0 mm along and 1.5 across, and taken off again and again."""
    b, w, place = builder()
    brick = U.Brick(14, 15)
    b.grid, b.built = w.grid, []
    c, s = math.cos(YAW), math.sin(YAW)
    at = Loose(w.grid.at(*brick.middle) + np.array([[c, -s], [s, c]]) @ d, YAW, 0.9)
    b.look_on, b.sure = lambda *a, **kw: at, True
    if wrong:
        with pytest.raises(U.Astray):
            b.check(brick)
    else:
        b.check(brick)
    b.touch, b.rise, b.can_lie_there = lambda brick: 0.0001, lambda *a: None, lambda *a: True
    b.grip = lambda *a, **kw: (_ for _ in ()).throw(U.GaveUp("pulled"))
    if wrong:
        with pytest.raises(U.GaveUp):
            b.take_up(brick)
    else:
        assert b.take_up(brick)().height_error == pytest.approx(0.0001)


def fell_over(spares=1, layer=5):
    """A brick lies on its side on the plate, 40 mm beside the wall."""
    b, w, place = builder()
    b.grid, b.mends, did = w.grid, 2, []
    b.built = [U.Brick(14, 15, k) for k in range(layer)]
    b.lines = []
    b.p.log = b.lines.append
    brick = U.Brick(14, 15, layer)
    at = Loose(w.grid.at(17.5, 21.0), YAW + 0.5, 0.9)
    b.find_on = lambda x: did.append("felt") or (_ for _ in ()).throw(U.Missing("nothing there"))
    b.fallen = lambda x: did.append("looked") or at
    b.grip = lambda *a, **kw: did.append("gripped") and None
    b.hunt = lambda: did.append("hunted") or []
    b.sweep = lambda x: did.append("swept")
    b.spares = [Seen(LOOSE_AT, None, YAW, (4, 2))] * spares
    b.fresh = lambda x: did.append("another") or np.eye(4) if b.spares else (_ for _ in ()).throw(U.BuildError("there is no spare 2x4 brick left"))
    return b, brick, at, did


def test_one_try_at_a_brick_on_its_side_then_another():
    """2026-12-28: it was gripped at three times, its empty place felt each time, and then a person was asked."""
    b, brick, at, did = fell_over()
    b.take_up(brick)
    assert did == ["felt", "looked", "gripped", "another"]
    assert np.linalg.norm(b.grid.at(*b.strays[0]) - at.center) < 1e-3
    did.clear()
    b.take_up(brick)                                                 # and if that one goes wrong too, nothing is measured again
    assert did == ["another"]


def test_without_a_spare_it_looks_on_the_table_and_then_asks():
    b, brick, at, did = fell_over(spares=0)
    with pytest.raises(U.GaveUp, match=U.ASK + ".*no spare"):
        b.take_up(brick)
    assert did == ["felt", "looked", "gripped", "hunted"]


def test_a_stray_in_the_way_of_a_low_brick_is_for_a_person():
    b, brick, at, did = fell_over(layer=1)
    with pytest.raises(U.GaveUp, match=U.ASK + ".*in the way"):
        b.take_up(brick)


def test_a_stray_is_not_found_twice():
    b, brick, at, did = fell_over()
    del b.fallen
    b.strays = [[17.5, 21.0]]
    b.views = lambda *a: []
    b.see_strays = lambda *a: ([at.center + 0.004], 1.0)
    b._picture = lambda: None
    b.reachable, b.p.joint_move, b.p.ws = lambda w: True, lambda *a: None, None
    b.look_on = lambda *a, **kw: pytest.fail("looked at it again")
    assert b.fallen(brick) is None


def test_a_known_stray_does_not_end_the_search_for_another():
    """Seen from three places there is only the known one; the one looked for shows from the fourth."""
    b, brick, at, did = fell_over()
    del b.fallen
    b.strays, second = [[17.5, 21.0]], b.grid.at(5.0, 25.0)
    b.views = lambda *a: []
    b._picture = lambda: None
    b.see_strays = lambda x, pictures: ([at.center, second], 1.0) if len(pictures) > 3 else ([at.center], 0.77)
    b.reachable, b.p.joint_move, b.p.ws = lambda w: True, lambda *a: None, None
    b.look_on = lambda *a, at, **kw: at
    assert b.fallen(brick) is second


@pytest.mark.parametrize("position, says", [(464, "on its side"), (20, "nothing in the jaws")])
def test_the_jaws_tell_a_brick_on_its_side(position, says):
    b, w, place = builder()
    b.grid, lines = w.grid, []
    b.p.log = lines.append
    b.p.gripper = SimpleNamespace(open=lambda **k: None, move=lambda *a, **k: None, state=lambda: jaws_at(position), grasp=lambda **k: jaws_at(position))
    b.go, b.note = lambda *a, **k: None, lambda *a: None
    b.p.joint_move = lambda ways, what: ways[0]
    T = np.eye(4)
    b.plans = lambda *a, **k: [SimpleNamespace(grip=T, place=T, beside=(0, 0))]
    assert b.grip(U.Brick(14, 15, 0), Loose(LOOSE_AT, YAW, 0.9)) is None
    assert says in lines[0]


def jaws_at(position):
    return SimpleNamespace(holding=True, position=position)


def test_without_a_spare_one_meant_for_later_is_taken():
    """2026-12-28: brick 28's red one lay there while a person was asked for one for brick 26."""
    b, brick, at, did = fell_over(spares=0)
    later = Loose(LOOSE_AT, YAW, 0.9)
    b.meant_for_later = lambda x: [later]
    b.look_at = lambda xy: did.append("looked at the later one") or later
    b.plans, b.restock = lambda *a, **k: [1], lambda x: did.append("noted")
    b.grip = lambda x, which, *a, **kw: did.append("gripped") or (np.eye(4) if which is later else None)
    b.take_up(brick)
    assert did == ["felt", "looked", "gripped", "looked at the later one", "noted", "gripped"]


def test_a_brick_that_is_not_on_the_plate_is_not_searched_for_while_there_is_a_spare():
    """8 and 26, 2026-12-28: both arms out of the way and an overhead picture took 45 to 52 s each time."""
    b, brick, at, did = fell_over()
    b.fallen = lambda x: did.append("looked")
    b.take_up(brick)
    assert did == ["felt", "looked", "another"] and b.unswept
    b.set_down = lambda x: did.append("put back") or Loose(LOOSE_AT, YAW, 0.9)
    b.afresh(brick)                                                  # the next one doesn't go on either: now it is felt whether the lost one is there
    assert did[3:] == ["put back", "swept", "another"] and len(b.spares) == 2
    b.unswept = True
    del b.sweep
    b.touch = lambda x: None
    b.sweep(brick)
    assert not b.unswept


def test_where_the_press_met_nothing_nobody_feels_again():
    b, w, place = builder()
    b.grid, looks = w.grid, []
    b.look_on = lambda x, views=4: looks.append(views) or (_ for _ in ()).throw(U.Missing("no brick there"))
    b.touch = lambda x: pytest.fail("felt twice")
    b.gone = U.Brick(14, 15)
    with pytest.raises(U.Missing):
        b.find_on(U.Brick(14, 15))
    b.touch = lambda x: None
    with pytest.raises(U.Missing):
        b.find_on(U.Brick(14, 15))
    assert looks == [2, 4]


class Reseating:
    """A brick that stands 1.4 mm high the first time, whatever is pressed. grips: does the hand find it where it let go of it?"""

    def __init__(self, grips=True):
        self.b, self.w, self.place = builder(error=(0.0008, 0.0))
        b, w, self.did, self.n = self.b, self.w, [], 0
        b.mends, b.spares = 2, []
        press, grasp, lift, real_open = b.press, w.grasp, b.lift_off, w.open

        def pressing(want):
            z = press(want)
            return want + 0.0014 if self.n == 0 else z

        def grasping(**kw):
            if not w.placed or np.linalg.norm(w.tip()[:2] - LOOSE_AT) < 0.004:
                return grasp(**kw)
            self.n += 1
            self.did.append((w.tip(), len(w.trace)))
            w.closed = True
            if grips:
                w.placed.pop()
                w.holding, w.held = True, dict(sunk=0.0)
            return w._s()
        b.press, w.grasp = pressing, grasping
        b.lift_off = lambda T, up: b.go(b.shifted(T, z=0.012), U.SLOW)
        b.see_on = lambda brick, want, top: self.did.append("looked") or Loose(want, YAW, 0.9)


def test_a_brick_that_stands_high_is_put_down_again_where_it_was_let_go():
    """3 and 10 were taken off by the camera's place, and then their studs weren't found: 114 and 100 s (2026-12-28)."""
    r = Reseating()
    out = r.place(U.Brick(14, 15))
    assert abs(out.height_error) < 0.0004 and len(r.w.placed) == 1 and r.w.worst < U.HARD_LIMIT
    assert r.did[0] != "looked" and r.did.count("looked") == 1       # only the usual look once it is on
    assert np.linalg.norm(out.found) < 0.0004                        # searched from where the studs were, not from the aim
    assert np.linalg.norm(r.b.learned) == pytest.approx(0.0008, abs=0.0003)              # the offset is learned once, not twice
    assert not r.b.near and r.b.reach == U.REACH


def test_one_the_hand_does_not_find_there_is_looked_for():
    r = Reseating(grips=False)
    r.b.grip = lambda *a, **kw: pytest.fail("not reached") if kw else (_ for _ in ()).throw(U.GaveUp("by the camera"))
    r.b.grid, r.b.T_held = r.w.grid, np.eye(4)
    T = r.b.over(U.Brick(14, 15), r.b.plate_z + TIP_CLEARANCE)[0]
    r.b.let_go, r.b._pressed = (U.Brick(14, 15), T, np.zeros(2)), True
    r.w.placed.append(dict(mid=np.array([15.5, 15.5]), under=r.w.top, layer=0, sunk=0.0003))
    r.w.T = r.b.shifted(T, z=0.1)
    r.w.layer, r.w.target = 0, np.array(U.Brick(14, 15).middle)
    with pytest.raises(U.GaveUp, match="by the camera"):
        r.b.take_up(U.Brick(14, 15), 0.0014)
    assert "looked" in r.did
    r.did.clear()
    with pytest.raises(U.GaveUp, match="by the camera"):             # and only once per brick
        r.b.take_up(U.Brick(14, 15), 0.0014)
    assert r.did == ["looked"]


def test_studs_not_found_are_searched_for_again_before_the_brick_goes_back():
    """21, 2026-12-28: what the straight bricks had taught was 2.4 mm wrong for one lying across."""
    b, w, place = builder()
    b.mends = 2
    b.learned = np.array([0.0032, 0.0])
    b.set_down = lambda brick: pytest.fail("back to the table with it")
    b.see_on = lambda brick, want, top: Loose(want, YAW, 0.9)
    r = place(U.Brick(14, 15))
    assert abs(r.height_error) < 0.0004 and np.linalg.norm(b.learned) < 0.0005 and w.worst < U.HARD_LIMIT and b.reach == U.REACH


def test_a_loose_brick_out_of_reach_costs_no_search():
    """8, 2026-12-28: refused with the hand already over it, then looked for on the table and refused again: 99 s."""
    b, w, place = builder()
    b.grid, b.mends, did = w.grid, 2, []
    b.hunt = lambda: pytest.fail("looked for it on the table")
    b.look_at = lambda xy, **kw: did.append("looked") or Loose(np.asarray(xy, float), YAW, 0.9)
    near, far = LOOSE_AT, LOOSE_AT + [0.05, 0.0]
    b.spares = [Seen(far, None, YAW, (4, 2)), Seen(near, None, YAW, (4, 2))]
    w.allows = lambda pose: np.linalg.norm((inverse(b.p.cal.T_base_table) @ from_pose(pose) @ inverse(b.p.T_ft) @ np.r_[b.p.cal.tip, 1])[:2] - far) > 0.01
    moves, ready = [], b.p.joint_move
    b.p.joint_move = lambda options, what: moves.append(what) or ready(options, what)
    w.layer, w.target = 0, np.array(U.Brick(14, 15).middle)
    assert b.fetch(U.Brick(14, 15), Loose(far, YAW, 0.9)) is not None
    assert did == ["looked"] and w.holding and [tuple(s.xy) for s in b.spares] == [tuple(far)]      # the one in reach was taken
    assert moves == ["Over the brick"]                               # and nobody went to the other one first


def test_the_controller_is_asked_before_the_bricks_are_shared_out(bench_like):
    b, loose = bench_like
    todo = [U.Brick(14, 15)]
    assert U.rehearse(b, todo, loose) == [0]
    b.allowed = lambda T: abs(T[0, 3]) > 0.5
    assert U.rehearse(b, todo, loose) == [1]
    b.allowed = lambda T: False                                      # against all of them: not believed, from where the arm is now
    assert U.rehearse(b, todo, loose) == [0]


@pytest.fixture
def bench_like():
    b, w, _ = builder()
    loose = [np.array([0.2, 0.05]), np.array([0.6, 0.05])]
    b.seen = [Seen(x, None, YAW, (4, 2)) for x in loose]
    b.p.ws = SimpleNamespace(start=np.zeros(6), connect=lambda q0, q1: [q1], own=None)
    b.sight = lambda x: None

    def plans(brick, x, *a, **kw):
        T = np.eye(4)
        T[0, 3] = x[0]
        return [U.Plan(T, T if x[0] > 0.5 else np.eye(4), np.zeros(6), np.zeros(6), 0.0)]
    b.plans = plans
    return b, loose


def test_a_hand_turned_round_meanwhile_does_not_turn_back_on_a_straight_line():
    """Rehearsal, 2026-12-29: both ends had been pressed with the hand the other way round, and the straight line back was out of reach."""
    r = Reseating()
    b, w, brick = r.b, r.w, U.Brick(14, 15)
    b.grid, b.plate_z = w.grid, w.top
    w.layer, w.target = 0, np.array(brick.middle)
    w.placed.append(dict(mid=np.array([15.5, 15.5]), under=w.top, layer=0, sunk=0.0003))
    one, other = b.over(brick, b.plate_z + TIP_CLEARANCE)[:2]
    assert np.abs(one[:3, :3] - other[:3, :3]).max() > 1
    b.let_go, w.T, over = (brick, one, np.zeros(2)), b.shifted(other, z=0.1), []
    b.ready = lambda options, what: over.append(what) or setattr(w, "T", options[0]) or options[0]
    assert b.reseat(brick) is not None and over == ["Over where it was let go"] and w.holding


def test_the_third_time_too_high_it_is_another_brick():
    b, w, place = builder()
    brick, did = U.Brick(14, 15), []
    b.grid, b.tries[brick], b._pressed = w.grid, 3, True
    b.look_on = lambda x, *a, **kw: Loose(w.grid.at(*brick.middle), YAW, 0.9)
    b.grip = lambda *a, **kw: np.eye(4)
    b.afresh = lambda x: did.append("another") or (lambda: None)
    b.spares = [Seen(LOOSE_AT, None, YAW, (4, 2))]
    b.take_up(brick, 0.0014)
    assert did == ["another"]
    b.tries[brick] = 2
    b.take_up(brick, 0.0014)
    assert did == ["another"]


def test_one_that_stands_high_is_pressed_over_its_place_not_where_it_was_let_go():
    """8, 2026-12-28: three presses where the hand had let go of it failed three times, the same ones over its place did it at once."""
    b, w, place = builder()
    b.grid, b.plate_z, b.mends, at = w.grid, w.top, 3, []
    b.press = lambda want: at.append(w.cell(w.tip()[:2])) or want + (0.0014 if len(at) < 5 else 0.0)
    b.rise = lambda: None
    brick = U.Brick(14, 15, 0, 2, 2)
    T = b.over(brick, b.plate_z + TIP_CLEARANCE)[0]
    b.press_top(brick, b.shifted(T, x=-0.0004, y=-0.0016), b.plate_z)
    d = (np.array(at) - brick.middle) * PITCH * 1000
    assert len(at) == 5 and np.linalg.norm(d[0]) > 2                 # first where it was let go, then four studs' sides, one after the other
    assert sorted(map(tuple, np.round(d[1:]).astype(int).tolist())) == [(-4, 0), (0, -4), (0, 4), (4, 0)]
    at.clear()
    b.built = [U.Brick(14, 17, 1, 2, 2)]                                   # a taller one beside it: the fingertips stay in its line
    with pytest.raises(U.Astray):
        b.press_top(brick, T, b.plate_z)
    d = (np.array(at) - brick.middle) * PITCH * 1000
    assert len(at) == 3 and np.abs(d[:, 1]).max() < 0.1


def hardly_in(b, deep):
    """However often it looks for the studs, the push says it is only that far on them."""
    push, said = b.push, []
    b.push = lambda lift, newtons, *rest: (b.plate_z + U.TIP_CLEARANCE - deep, push(lift, newtons, *rest)[1]) if newtons == U.SEAT_PUSH else push(lift, newtons, *rest)
    b.p.log = said.append
    return said


def test_a_brick_hardly_on_its_studs_is_pressed_once_before_it_goes_back():
    """4 of the pyramid, 2026-12-30: 0.7 mm twice, back to the table, twice more: 69 s. The user: it isn't even trying to press it in."""
    b, w, place = builder()
    said = hardly_in(b, 0.0007)
    r = place(U.Brick(14, 15))
    assert abs(r.height_error) < 0.0004 and w.worst < U.HARD_LIMIT and b.half == [U.Brick(14, 15)]
    assert sum("looking for them again" in s for s in said) == 1 and sum("pressing it once" in s for s in said) == 1


@pytest.mark.parametrize("deep, before", [(0.0004, False), (0.0007, True)])
def test_but_not_one_that_only_lies_on_them_and_not_twice(deep, before):
    b, w, place = builder()
    said = hardly_in(b, deep)
    if before:
        b.half.append(U.Brick(14, 15))
    with pytest.raises(U.BuildError, match="onto the studs"):
        place(U.Brick(14, 15))
    assert not any("pressing it once" in s for s in said)


@pytest.mark.parametrize("times", [1, 3, 99])
def test_an_arm_that_is_blocked_with_a_brick_in_its_hand_keeps_it(times):
    """It took that for a brick it couldn't have, and opened its hand over the table to fetch another one (rehearsal, 2026-12-30)."""
    b, w, place = builder()
    b.mends, b.p.sleep, go, opened, left = 2, lambda s: None, b.go, [], [times]
    b.check = lambda brick: None
    b.lost = lambda *a, **k: pytest.fail("fetched another one with a brick in the hand")

    def blocked(T, speed, **kw):
        if w.holding and speed == U.CARRY and not w.placed and left[0]:
            left[0] -= 1
            raise U.LimitError("the arms block each other: this move would bring left wrist camera and right wrist camera 30 mm apart")
        return go(T, speed, **kw)
    b.go = blocked
    if times < U.LIFTS:
        assert abs(place(U.Brick(14, 15)).height_error) < 0.0004
    else:
        with pytest.raises(U.Stuck, match="still holds it"):
            place(U.Brick(14, 15))
        assert w.holding


def test_notes_are_kept_while_another_program_reads_them(tmp_path):
    """The page had the notes open for a moment, Windows refused to replace them, and the build ended at brick 11 (2026-12-30)."""
    import threading
    new, path = tmp_path / "x.new", tmp_path / "x.json"
    path.write_text("old")
    new.write_text("new")
    f = open(path)
    t = threading.Timer(0.2, f.close)
    t.start()
    U.swap(new, path)
    t.join()
    assert path.read_text() == "new"
