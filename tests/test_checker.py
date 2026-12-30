"""What watches the model while the arms go on: the overhead camera, and the wrist camera of the arm that comes next. Drawn pictures; no camera."""
import json
import math
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from test_manip import OPT
from test_onplate import Z, boxes, camera, draw, wall
from urcell import build as U
from urcell import build_two as W
from urcell import checker as C
from urcell.config import REPO_ROOT
from urcell.studs import BRICK, PITCH, Grid, Loose
from urcell.vision import VisionError

INK = dict(brown=(66, 75, 121), red=(55, 33, 137), blue=(112, 72, 45), yellow=(65, 115, 178))        # overhead, at its short exposure (real pictures)


@pytest.fixture(scope="module")
def eye():
    from urcell.stock import Cell
    made = []
    real, C.Checker.__init__ = C.Checker.__init__, lambda self, set_up, *a: made.append(set_up)
    try:
        cell = Cell()
        W.watch_over(cell, U.load_design(REPO_ROOT / "designs" / "house.yaml"), "none", dict, print, None)
    finally:
        C.Checker.__init__ = real
    s = made[0]
    return C.Eye(cell.optics, np.array(s["T"]), s["grid"], s["top"], s["design"], cell.scene)


def above(eye, bricks, arms=()):
    im = np.full((720, 1280, 3), (140, 160, 200), np.float32)
    corners = eye.pixels([(c, r, 0) for c, r in ((-0.5, -0.5), (31.5, -0.5), (31.5, 31.5), (-0.5, 31.5))])
    cv2.fillConvexPoly(im, np.rint(corners).astype(np.int32), (197, 183, 196))
    part = im[eye.y:eye.y + eye.shape[0], eye.x:eye.x + eye.shape[1]]
    for b in sorted(bricks, key=lambda b: b[2]):
        m = eye.cover(*b[:5])[..., None]
        part[:] = part * (1 - m) + m * np.float32(INK[b[5]])
    for spot in arms:
        cv2.circle(im, spot, 14, (200, 150, 60), -1)
    return np.clip(cv2.GaussianBlur(im, (0, 0), 0.8) + np.random.default_rng(0).normal(0, 4, im.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("n", [1, 5, 12, 20, 30])
def test_from_above_a_good_model_raises_no_doubt(eye, n):
    found, seen = eye.judge(above(eye, eye.design[:n]), range(n))
    assert found == [] and n - 1 in seen


@pytest.mark.parametrize("n, at", [(1, (15, 24)), (12, (4, 22)), (30, (15, 6))])
def test_from_above_something_on_the_plate_is_seen(eye, n, at):
    im = above(eye, [*eye.design[:n], (*at, 0, 4, 2, "brown")])
    (d,), _ = eye.judge(im, range(n))
    assert d.kind == "stray" and np.linalg.norm(np.subtract(d.at, (at[0] + 1.5, at[1] + 0.5))) < 2
    assert eye.judge(im, range(n), strays=[d.at])[0] == []             # known already


def test_from_above_a_brick_on_the_wrong_studs_where_the_wall_does_not_hide_it(eye):
    c, r, *rest = eye.design[4]
    (d,), _ = eye.judge(above(eye, [*eye.design[:4], (c, r + 1, *rest)]), range(5))
    assert (d.kind, d.brick) == ("beside", 4)


def test_from_above_a_brick_that_is_just_going_on_is_no_stray(eye):
    assert eye.judge(above(eye, eye.design[:5]), range(4), coming=[4])[0] == []
    assert eye.judge(above(eye, eye.design[:5]), range(4))[0] != []


def test_from_above_a_sleeve_or_an_arm_is_no_brick(eye):
    u, v = np.rint(eye.pixels([(8, 26, 0)])[0]).astype(int)
    im = above(eye, eye.design[:5], [(int(u), int(v))])
    assert eye.judge(im, range(5))[0] == []                            # far more than a brick has
    q = {n: b for n, b in (("left", [0.0] * 6),)}
    assert eye.arms([q]).shape == eye.shape


def test_a_doubt_counts_when_two_pictures_in_a_row_have_it(eye):
    j, bad, good = C.Judge(eye), above(eye, [*eye.design[:3], (15, 24, 0, 4, 2, "red")]), above(eye, eye.design[:3])
    see = lambda im, n=3: j.look(im, range(n), (), (), ())["doubts"]
    assert see(bad) == [] and see(good) == [] and see(bad) == []
    assert len(see(bad)) == 1
    assert see(bad, 2) == []                                            # another brick since: from the start


def item(brick, built):
    (x, y), yaw, size, z, colour = brick
    return dict(number=7, want=[x, y], under=z, size=size, colour=colour, yaw=yaw, others=[(m, a, s, h) for m, a, s, h, _ in built])


@pytest.mark.parametrize("colour", ["red", "yellow", "blue"])
def test_in_passing(colour):
    built, top = wall(1), Z + BRICK
    brick = ((0.0, 0.0), 0.0, (4, 2), top, colour)
    T = camera(0.02, -0.06, top + 0.20)
    look = lambda *on: C.near_look(draw(T, [*built, *on]), OPT, T, [item(brick, built)])[0]
    assert look(brick)[1] == "fine"
    n, said, at = look(((0.0, -PITCH), *brick[1:]))
    assert said == "off" and np.linalg.norm(np.subtract(at, (0, -PITCH))) < 0.002
    assert look(((0.003, 0.0), *brick[1:]))[1] == "fine"               # the arms see the plate up to 1.6 mm apart
    assert look()[1] == "unclear"


def test_in_view():
    T = camera(0.0, 0.0, 0.2)
    assert C.in_view(OPT, T, (0, 0.02), 0.0, (4, 2), 0.01)
    assert not C.in_view(OPT, T, (0.0, -0.06), 0.0, (4, 2), 0.01)      # down where the fingers are
    assert not C.in_view(OPT, T, (0.3, 0.02), 0.0, (4, 2), 0.01)


class Cam:
    opened = 0
    def __init__(self, serial): self.im = Cam.picture
    def __enter__(self):
        Cam.opened += 1
        return self
    def __exit__(self, *_): Cam.opened -= 1
    def frame(self): return self.im


def until(what, seconds=8.0):
    t0 = time.monotonic()
    while not what():
        assert time.monotonic() - t0 < seconds
        time.sleep(0.01)


def test_the_whole_way(eye, monkeypatch):
    from contextlib import nullcontext
    monkeypatch.setattr(C, "PERIOD", 0.02)
    monkeypatch.setattr(C, "JOINTS", 0.01)
    Cam.picture = above(eye, [*eye.design[:3], (15, 24, 0, 4, 2, "red")])
    set_up = dict(camera="none", T=eye.T.tolist(), grid=list(eye.grid), top=eye.top, design=[list(d) for d in eye.design])
    said = []
    with C.Checker(set_up, lambda: dict(done={0, 1, 2}, coming=[3], busy=False, strays=[], joints={}), said.append, (Cam, nullcontext)) as c:
        until(lambda: c.doubts())
        assert c.alive() and len(said) == 1 and "something lies on the plate" in said[0]
        c.settle(c.doubts()[0][0])
        time.sleep(0.2)
        assert c.doubts() == []                                         # looked into once is enough
        with c.rest():                                                  # somebody else has the camera
            assert Cam.opened == 0 and not c.alive()
        until(lambda: Cam.opened == 1)
        T = camera(0.02, -0.06, Z + BRICK + 0.20)
        brick = ((0.0, 0.0), 0.0, (4, 2), Z + BRICK, "red")
        c.unseen = {7}
        wait = c.near(draw(T, [*wall(1), brick]), OPT, T, [item(brick, wall(1))])
        assert wait(20)[0][1] == "fine" and c.unseen == set()
        wait = c.near(draw(T, [*wall(1), ((0.0, -PITCH), *brick[1:])]), OPT, T, [item(brick, wall(1))])
        wait(20)
        assert c.doubts()[0][1][:2] == ("near", 7)
    until(lambda: Cam.opened == 0)


def test_the_process_of_its_own_starts_and_ends(eye, tmp_path):
    """Told to pause from the start, so it never opens a camera."""
    p = subprocess.Popen([sys.executable, "-u", "-m", "urcell.checker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=REPO_ROOT)
    T, brick = camera(0.02, -0.06, Z + BRICK + 0.20), ((0.0, 0.0), 0.0, (4, 2), Z + BRICK, "red")
    np.save(tmp_path / "x.npy", draw(T, [*wall(1), brick]))
    o = OPT
    for x in (dict(camera="none", T=eye.T.tolist(), grid=list(eye.grid), top=eye.top, design=[list(d) for d in eye.design]),
              dict(done=[], coming=[], busy=False, pause=True, strays=[], joints={}),
              dict(near=1, file=str(tmp_path / "x.npy"), optics=[o.width, o.height, o.fx, o.fy, o.cx, o.cy, list(o.coeffs), o.lens],
                   T=T.tolist(), items=[item(brick, wall(1))])):
        p.stdin.write(json.dumps(x) + "\n")
    p.stdin.flush()
    said = [json.loads(p.stdout.readline()) for _ in range(2)]
    assert {"paused": True} in said and any(x.get("near") == 1 and x["said"][0][1] == "fine" for x in said)
    p.stdin.close()
    assert p.wait(20) == 0


# ------------------------------------------------------------------------------------------- what the build makes of it


def builder(at=None, sure=True):
    b = W.TurnBuilder.__new__(W.TurnBuilder)
    design = [U.Brick(10, 10, 0, 4, 2, "red"), U.Brick(14, 10, 0, 4, 2, "red")]
    b.grid = Grid(np.zeros(2), 0.0, 90, 0.0, 1.0)
    b.p, b.tries, b.order, b._pressed, b.trusted = SimpleNamespace(log=lambda s: None), {}, {d: k for k, d in enumerate(design)}, False, True
    b.turns, b.sure = SimpleNamespace(design=design, done={0}), sure
    b.checker = SimpleNamespace(alive=lambda: True, unseen=set())

    def look_on(brick, views):
        if at is None:
            raise VisionError("no red brick there")
        return Loose(b.grid.at(*brick.middle) + np.array(at), 0.0, 0.9, "red", (4, 2))
    b.look_on = look_on

    def give_up(brick, why): raise U.GaveUp(why)
    b.give_up = give_up
    return b, design


def test_what_proves_a_brick():
    b, (x, _) = builder()
    ok = lambda error=0.0001, found=(0.0004, -0.001), ends=False: b.proven(x, error, np.array(found), ends)
    assert ok() and b.checker.unseen == {0}
    assert not ok(error=-0.0008) and not ok(found=(0.0018, 0.0012)) and not ok(ends=True)
    b.trusted = False                                                   # the first of each arm, and the first after any trouble
    assert not ok()
    b.trusted, b.tries[x] = True, 1
    assert not ok()
    b.tries.clear()
    b.checker.alive = lambda: False
    assert not ok()
    b.checker = None
    assert not ok()


def test_a_doubt_is_looked_into():
    doubt = C.Doubt("near", 0, (0.0, 0.0), 0)
    builder(at=(0.0005, 0.001))[0].settle_doubt(doubt)                  # it is fine
    builder(at=None)[0].settle_doubt(doubt)                             # nobody can tell: its height was right
    builder(at=(-0.010, 0.0015))[0].settle_doubt(doubt)                 # there are no studs: the camera is wrong (brick 13, 2026-12-28)
    builder(at=(0.0, 0.008), sure=False)[0].settle_doubt(doubt)
    with pytest.raises(U.GaveUp, match=U.ASK):
        builder(at=(0.0, 0.008))[0].settle_doubt(doubt)


def test_a_camera_that_fails_in_passing_stops_nothing():
    b, _ = builder()

    def frame(): raise VisionError("camera gone")
    b.checker.unseen, b.plate_z = {0}, 0.003
    T = camera(*(b.grid.at(11.5, 10.5) + [0.0, -0.03]), 0.2)
    b.p = SimpleNamespace(log=lambda s: None, sleep=lambda s: None, flange=lambda: T, camera=SimpleNamespace(frame=frame),
                          cal=SimpleNamespace(T_base_table=np.eye(4), T_flange_cam=np.eye(4), optics=OPT))
    assert b.glance() is None
    asked = []
    b.checker.near, b.p.camera = lambda image, optics, T, items: asked.append(items) or "wait", SimpleNamespace(frame=lambda: "picture")
    assert b.glance() == "wait" and [i["number"] for i in asked[0]] == [0]


def test_something_on_the_plate_is_looked_at_and_only_asked_about_in_the_way():
    doubt = C.Doubt("stray", -1, (14.0, 24.0), 90)
    b, design = builder()
    b.plate_z, b.built, b.plate, b.strays, b._for = 0.003, [], b.grid, [], design[1]
    b.p.ws, b.p.joint_move, b.views = None, lambda ways, what: None, lambda *a: []
    b.to_come, b._picture = lambda brick: [design[1]], lambda: "picture"
    b.see_strays = lambda brick, pictures: ([], 1.0)
    b.settle_doubt(doubt)
    assert b.strays == []
    b.see_strays = lambda brick, pictures: ([b.grid.at(14, 24)], 1.0)
    b.settle_doubt(doubt)
    assert b.strays == [[14.0, 24.0]]                                   # far from what is still to come: it may stay
    b.see_strays = lambda brick, pictures: ([b.grid.at(15, 14)], 1.0)
    with pytest.raises(U.GaveUp, match=U.ASK):
        b.settle_doubt(C.Doubt("stray", -1, (15.0, 14.0), 90))


HAND = [math.radians(v) for v in (53.6, -72.5, 109.1, -121.0, -55.0, -9.4)]          # the left arm over the plate, as it stood on 2026-12-30
AWAY = [math.radians(v) for v in (-47.3, -86.4, -123.4, -60.0, 90.1, -206.6)]


def over_the_plate(lag):
    """(the eye of the real cell, joints it is told, a picture of an empty plate with the arm where it was a moment before)"""
    from urcell.collision import Scene
    from urcell.config import load_config
    from urcell.stock import Cell
    from urcell.build_two import T_table_bench
    cell, scene = Cell(), Scene.load(load_config())
    b, back = cell.builders["left"], np.linalg.inv(T_table_bench(cell.cals["left"]))
    x, y = (back @ np.r_[b.plate.origin, 0, 1])[:2]
    e = C.Eye(cell.optics, cell.T_bench_cam, (x, y, b.plate.yaw + math.atan2(back[1, 0], back[0, 0])), b.plate_z, [(14, 15, 0, 4, 2, "red")], scene)
    told, was = [dict(left=[HAND[0] + d, *HAND[1:]], right=AWAY) for d in (0.0, lag)]
    im = np.full((e.optics.height, e.optics.width, 3), 190, np.uint8)
    part, e_arm = im[e.y:e.y + e.shape[0], e.x:e.x + e.shape[1]], C.ARM
    C.ARM = 0
    arm, (v, u) = e.arms([was]), np.mgrid[:e.shape[0], :e.shape[1]]
    part[arm] = (70, 72, 70)                                            # grey, with small coloured things on it: a plug, a cable, a lid
    part[arm & (u % 12 < 5) & (v % 12 < 5)] = (150, 95, 60)
    C.ARM = e_arm
    return e, told, im


@pytest.mark.parametrize("lag", [-0.12, -0.06, -0.04, 0.04, 0.06, 0.12])
def test_a_moving_arm_whose_picture_is_late_is_no_stray(lag, monkeypatch):
    """25 of them on an empty plate, and 100 s without a brick: the first real run with the checker, 2026-12-30."""
    e, told, im = over_the_plate(lag)
    before = dict(told, left=[told["left"][0] - 0.05, *HAND[1:]])
    assert e.judge(im, (), (), [before, told])[0] == []


def test_that_test_would_have_shown_it(monkeypatch):
    monkeypatch.setattr(C, "STILL", 0)
    monkeypatch.setattr(C, "MOVING", 0)
    n = 0
    for lag in (-0.12, -0.06, -0.04, 0.04, 0.06, 0.12):
        e, told, im = over_the_plate(lag)
        n += bool(e.judge(im, (), (), [told])[0])
    assert n >= 2


def quiet(said):
    c = C.Checker.__new__(C.Checker)
    c.lock, c.log, c.found, c.fine, c.unseen, c.seen, c.empty, c.deaf = threading.Lock(), said.append, {}, set(), set(), set(), 0, False
    c.paused = threading.Event()
    return c


def test_after_two_false_alarms_no_arm_goes_to_look_again():
    said = []
    c = quiet(said)
    c._hear(dict(seen=[], doubts=[["stray", -1, [3.0 * k, 3.0], 20] for k in range(9)] + [["beside", 2, [9.0, 9.0], 30]]))
    c.found[("near", 4)] = C.Doubt("near", 4, (0.0, 0.0), 0)
    assert len(c.doubts()) == 11
    for _ in range(C.EMPTY):
        c.settle(c.doubts()[0][0], nothing=True)
    assert [k for k, _ in c.doubts()] == [("near", 4)]                  # what a wrist camera saw still counts
    c._hear(dict(seen=[], doubts=[["stray", -1, [20.0, 20.0], 40]]))
    assert len(c.doubts()) == 1 and "doesn't count any more" in said[-1]


def test_what_was_really_there_keeps_it_listening():
    c = quiet([])
    for k in range(5):
        c._hear(dict(seen=[], doubts=[["stray", -1, [5.0 * k, 3.0], 20]]))
        c.settle(c.doubts()[0][0], nothing=False)
    assert not c.deaf


@pytest.mark.parametrize("tint", [-0.16, 0.0, 0.12, 0.16, 0.20])
def test_a_plate_the_camera_shows_bluish_is_still_white(eye, tint):
    """Its white balance changes when an arm comes into view: what the false alarms of 2026-12-30 really were (seen in the pictures kept)."""
    see = lambda bricks: np.clip(above(eye, bricks) * np.array([1 + tint, 1, 1 - tint]), 0, 255).astype(np.uint8)
    assert eye.judge(see(eye.design[:3]), range(3))[0] == []
    for colour in INK:
        found = eye.judge(see([*eye.design[:3], (15, 24, 0, 4, 2, colour)]), range(3))[0]
        assert [d.kind for d in found] == ["stray"], colour


def test_with_hardly_any_plate_in_view_it_says_nothing(eye):
    im = above(eye, [(15, 24, 0, 4, 2, "red")])
    assert C.Eye.saturation(im[:20, :10], np.ones((20, 10), bool)) is None
    assert C.Eye.saturation(np.full((40, 40, 3), 20, np.uint8), np.ones((40, 40), bool)) is None         # dark: a sleeve, no plate
