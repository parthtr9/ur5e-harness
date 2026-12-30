"""Starting and ending a two-arm build quickly: several bricks from one picture, looks when they are wanted, the plate remembered, one last look."""
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from test_build import LOOSE_AT, YAW, builder
from test_build_two import HOME, crew, finished, world
from urcell import build as U
from urcell import build_two as W
from urcell.geometry import inverse
from urcell.studs import Loose, Seen
from urcell.vision import VisionError


def looking(b, places):
    """A camera that shows what is really in its picture, of the bricks at those places. Returns the list of its pictures."""
    shots = []

    def see(rough):
        b.looked = None, inverse(b.p.cal.T_base_table) @ b.p.flange() @ b.p.cal.T_flange_cam
        shots.append(np.array(rough))
        return at(rough)

    def at(rough, *_):
        k = min(places, key=lambda p: np.linalg.norm(p - rough))
        return Loose(k, YAW + 0.02, 0.8)
    b.see_brick, b.glimpse = see, at
    return shots


def test_one_picture_shows_several_bricks():
    b, w, _ = builder()
    places = [LOOSE_AT + [0.05 * i, 0.04 * j] for i in range(2) for j in range(2)]
    shots, roughs = looking(b, places), [p + [0.002, -0.001] for p in places]
    got = b.look_all(roughs, [], None)
    assert len(shots) < 4 and all(np.allclose(g.center, p) for g, p in zip(got, places)) and all(g.match == 0.8 for g in got)


def test_only_what_is_wanted_is_looked_at():
    b, w, _ = builder()
    far = LOOSE_AT + [0.0, 1.0]
    b.as_needed, b.seen = True, [Seen(LOOSE_AT), Seen(far, "red", 0.3, (2, 2))]
    shots = looking(b, [LOOSE_AT, far])
    first, later = b.look_all([LOOSE_AT, far], [], None)
    assert len(shots) == 1 and first.match == 0.8
    assert later.match == U.UNSEEN and later.colour == "red" and later.studs == (2, 2) and np.allclose(later.center, far)


def test_a_brick_that_is_doubtful_in_anothers_picture_gets_its_own():
    b, w, _ = builder()
    b.seen = [Seen(LOOSE_AT, "red", YAW)]
    import urcell.studs as S
    real = S.find_brick_2x4
    try:
        for match, off, turn, good in ((0.8, 0.003, 0.02, True), (0.5, 0.003, 0.02, False), (0.8, 0.015, 0.02, False), (0.8, 0.003, 0.4, False)):
            S.find_brick_2x4 = lambda *a, **kw: Loose(LOOSE_AT + [off, 0], YAW + turn, match, "red")
            assert (b._glimpse(LOOSE_AT, None, np.eye(4)) is not None) == good
        S.find_brick_2x4 = lambda *a, **kw: (_ for _ in ()).throw(VisionError("no red brick there"))
        assert b._glimpse(LOOSE_AT, None, np.eye(4)) is None
    finally:
        S.find_brick_2x4 = real


def test_what_the_camera_gets_wrong_is_taken_off(tmp_path):
    b, _, _ = builder()
    a, M, rng = np.array([0.0006, -0.0009]), np.array([[-0.012, -0.003], [0.002, -0.011]]), np.random.default_rng(0)
    assert np.array_equal(b.trued(LOOSE_AT, np.eye(4)), LOOSE_AT)
    b.fix = a, M
    for _ in range(20):
        t, T = rng.uniform(-3, 3), np.eye(4)
        T[:2, :2], T[:2, 3] = [[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]], rng.uniform(-0.1, 0.1, 2)
        seen = LOOSE_AT + rng.uniform(-0.1, 0.1, 2)
        f = T[:2, :2].T @ (seen - T[:2, 3])
        assert np.allclose(b.trued(seen, T), seen - T[:2, :2] @ (a + M @ f))
    f, cal = tmp_path / "fix.json", b.p.cal
    f.write_text(json.dumps({cal.arm: dict(a=a.tolist(), M=M.tolist(), T_flange_cam=cal.T_flange_cam.tolist())}))
    assert np.allclose(U.look_fix(cal, f)[1], M)
    f.write_text(json.dumps({cal.arm: dict(a=a.tolist(), M=M.tolist(), T_flange_cam=(cal.T_flange_cam + 1e-4).tolist())}))
    assert U.look_fix(cal, f) is None and U.look_fix(cal, tmp_path / "none.json") is None


def test_the_fit_finds_a_camera_that_is_off():
    import sys
    from urcell.config import REPO_ROOT
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import fit_looks as F
    rng, a, M = np.random.default_rng(1), np.array([0.0006, -0.0009]), np.array([[-0.012, -0.003], [0.002, -0.011]])
    groups = []
    for _ in range(12):
        true, seen = rng.uniform(-0.1, 0.1, 2), []
        for _ in range(5):
            t, T = rng.uniform(-3, 3), np.eye(4)
            T[:2, :2], T[:2, 3] = [[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]], true + rng.uniform(-0.12, 0.12, 2)
            c = true
            for _ in range(5):                            # seen = true + R (a + M f), f from what is seen
                c = true + T[:2, :2] @ (a + M @ (T[:2, :2].T @ (c - T[:2, 3])))
            seen.append((c + rng.normal(0, 0.0001, 2), T))
        groups.append(F.rows(seen))
    k = F.fit(groups)
    assert np.allclose(k[:2], a, atol=1.5e-4) and np.allclose([[k[2], k[4]], [k[3], k[5]]], M, atol=1.5e-3)
    assert np.percentile(F.spread(groups, k), 95) < 0.35 < np.percentile(F.spread(groups), 95)


# ------------------------------------------------------------------ the plate, remembered


def remembering(shared, tmp_path, above=(0.0014, 0.005), **changed):
    go, builders, notes = crew(shared, tmp_path)
    f = tmp_path / "plate.json"
    d = {}
    for n, b in builders.items():
        b.above, b.grid = (0.0013, 0.004), shared["arms"][n].grid
        d[n] = {**W.remembered(b), "plate_z": 0.0033, **changed}
        b.grid = None
    f.write_text(json.dumps(dict(seen=d)))
    return go, builders, notes, {n: W.recall(b, above, f) for n, b in builders.items()}


def test_a_plate_that_has_not_moved_is_not_looked_at_again(tmp_path):
    shared = world()
    go, builders, notes, said = remembering(shared, tmp_path)
    assert all("hasn't moved" in s for s in said.values()) and all(b.trusting for b in builders.values())
    looks = []
    for b in builders.values():
        b.see_studs = lambda near: looks.append(near)
    go()
    finished(shared, notes)
    assert not looks and not any(b.trusting for b in builders.values())


@pytest.mark.parametrize("above, changed", [((0.0024, 0.005), {}), ((0.0014, 0.012), {}), (None, {}), ((0.0014, 0.005), dict(time=time.time() - 25 * 3600))])
def test_a_plate_that_may_have_moved_is_looked_at_but_not_felt(tmp_path, above, changed):
    shared = world()
    go, builders, notes, said = remembering(shared, tmp_path, above, **changed)
    assert set(said.values()) == {"the height of the plate's studs"} and all(b.felt and not b.trusting for b in builders.values())
    felt = []
    for b in builders.values():
        real = b.feel
        b.feel = lambda T, expect, real=real, **kw: felt.append(expect) or real(T, expect, **kw)
    n = len(builders["left"].turns.design)
    go()
    finished(shared, notes)
    assert len(felt) == n and min(felt) > 0.005          # finding the studs with every brick; none for the plate, 3 mm up


def test_nothing_is_taken_from_another_calibration(tmp_path):
    shared = world()
    _, builders, _, said = remembering(shared, tmp_path, key=["another"])
    assert set(said.values()) == {None} and not any(b.felt or b.trusting for b in builders.values())


def test_a_first_brick_that_does_not_go_on_has_the_plate_looked_at(tmp_path):
    """The plate was moved after all: 4 mm, beyond what the search covers."""
    shared = world()
    go, builders, notes, _ = remembering(shared, tmp_path)
    right, looks, written = builders["right"], [], []
    right.turns.guard.drive("right")
    right.mends, right.source, right.grid = 3, Loose(HOME["right"], YAW + 0.02, 0.8), shared["arms"]["right"].grid
    right.new_grid = lambda: written.append(right.grid)
    right.see_studs = lambda near: looks.append(near) or shared["arms"]["right"].grid
    brick = right.turns.design[1]
    right.built = right.turns.design[:1]
    down = U.Builder.set_down
    U.Builder.set_down = lambda b, k: right.source
    try:
        right.feel = lambda T, expect, **kw: (expect, np.zeros(3))
        assert right.set_down(brick) is right.source and len(looks) >= 1 and written and not right.trusting
        looks.clear()
        right.set_down(brick)
        assert not looks                                  # only the once
    finally:
        U.Builder.set_down = down


# ------------------------------------------------------------------ looks in between, and the last one


def test_a_whole_build_looking_at_bricks_only_when_they_are_wanted(tmp_path):
    shared = world()
    go, builders, notes = crew(shared, tmp_path)
    for b in builders.values():
        b.as_needed = True                                # this camera shows one brick at a time, so every one gets its look
    go()
    finished(shared, notes)
    assert sorted(shared["looks"]) == ["left"] * 3 + ["right"] * 3


def test_a_stopped_build_knows_which_bricks_it_has_not_looked_at(tmp_path):
    cal = SimpleNamespace(T_base_table=np.eye(4), T_flange_cam=np.eye(4), tip=np.zeros(3))
    design, _ = W.load_shared(W.REPO_ROOT / "designs" / "pyramid_two.yaml")
    notes = W.TwoNotes({"left": cal}, design, tmp_path / "n.json")
    from urcell.studs import Grid
    notes.arms["left"] = {**dict(grid=Grid(np.zeros(2), 0.0, 9, 0.0, 1.0), plate_z=0.0, hand=None, used=False, spare=[],
                                 loose=[Loose(np.zeros(2), 0.0, 0.8, "red"), Loose(np.ones(2), 0.0, U.UNSEEN, "red")]), "from": {}}
    notes.save()
    again = W.TwoNotes({"left": cal}, design, tmp_path / "n.json")
    assert again.load() and [x.match == U.UNSEEN for x in again.arms["left"]["loose"]] == [False, True]


def test_a_brick_not_to_be_seen_is_replaced_by_a_spare_of_its_kind(tmp_path):
    shared = world()
    _, builders, _ = crew(shared, tmp_path)
    b, here = builders["left"], HOME["left"]
    b.turns.guard.drive("left")
    gone, good = here + [0.05, 0.0], here + [-0.05, 0.0]
    b.spares = [Seen(here + [0.0, 0.05], "blue", YAW), Seen(good, "red", YAW)]
    loose = [Loose(gone, YAW, U.UNSEEN, "red"), Loose(here, YAW, 0.8, "red")]

    def see(rough):
        if np.linalg.norm(rough - gone) < 0.01:
            raise VisionError("no red brick there")
        return Loose(np.array(rough), YAW, 0.8, "red")
    b.see_brick, b.as_needed = see, True
    out = b.see_more(loose)
    assert np.allclose(out[0].center, good) and out[1] is loose[1] and [s.colour for s in b.spares] == ["blue"]
    b.spares = []
    assert b.see_more(loose) is loose                     # no spare: gripping will tell


def test_one_last_look_shows_what_is_wrong(tmp_path):
    shared = world()
    go, builders, notes = crew(shared, tmp_path)
    go()
    b, design = builders["left"], builders["left"].turns.design
    b.turns.guard.drive("left")
    b.p.ws = None
    b.reachable = lambda options: True
    b._picture = lambda: (None, inverse(b.p.cal.T_base_table) @ b.p.flange() @ b.p.cal.T_flange_cam)
    looks, off = [], {}

    def judge(brick, want, top):
        looks.append(brick)
        return Loose(b.grid.at(*brick.middle) + off.get(brick, 0), b.grid.yaw + brick.turn, 0.9, brick.colour, brick.size)
    b.judge_on = judge
    ks = W.on_top(design, set(range(6)))
    assert b.overlook(ks) == {k: True for k in ks}
    off[design[ks[0]]] = np.array([0.006, 0.0])
    assert b.overlook(ks)[ks[0]] is False
    b.judge_on = lambda *a: (_ for _ in ()).throw(VisionError("others touch it"))
    assert b.overlook(ks) == {k: False for k in ks}


def test_a_camera_is_started_without_waiting(monkeypatch):
    from urcell import vision
    go_on, made = threading.Event(), []

    class Slow:
        def __init__(self, serial):
            made.append(serial)
            go_on.wait(5)
            if len(made) == 1:
                raise VisionError("won't start")
        def frame(self): return "picture"
        def close(self): made.append("closed")
    monkeypatch.setattr(vision, "Camera", Slow)
    c = W.OnDemand("123")
    c.ahead()
    c.ahead()
    go_on.set()
    with pytest.raises(VisionError):
        c.frame()
    assert c.frame() == "picture" and made == ["123", "123"]          # the second one worked
    c.close()
    c.ahead()
    c.close()                                             # closed before anybody used it
    assert made == ["123", "123", "closed", "123", "closed"]
