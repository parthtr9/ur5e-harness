"""From a model read off a picture to a design for both arms: stock, order, arms, refusals and the drawing."""
import json
import random
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from urcell import design as D
from urcell.build import Brick, BuildError, check_design
from urcell.build_two import load_shared
from urcell.config import REPO_ROOT

MODELS = REPO_ROOT / "designs" / "models"
MIDDLE = 0.257


def loose(right=(), left=()):
    """(colour, long side in studs, how many) for each side of the plate."""
    return [dict(colour=c, studs=[n, 2], xy=[x, -0.1], yaw=1.57, arms=[arm])
            for arm, x, some in (("right", -0.05, right), ("left", 0.55, left)) for c, n, k in some for _ in range(k)]


# what lay on the real table on 2026-12-25
TABLE = loose([("brown", 4, 11), ("red", 4, 4), ("yellow", 4, 2), ("blue", 2, 5)], [("brown", 4, 9), ("red", 4, 5)])


@pytest.fixture
def stock(tmp_path):
    def make(bricks=TABLE):
        f = tmp_path / "stock.json"
        f.write_text(json.dumps(bricks), encoding="utf-8")
        return D.load_stock(f, MIDDLE)
    return make


def parts(*bricks):
    return [D.Part(b if isinstance(b, Brick) else b[0], () if isinstance(b, Brick) else b[1]) for b in bricks]


def test_the_real_table(stock):
    assert stock().all == {("brown", (4, 2)): 20, ("red", (4, 2)): 9, ("yellow", (4, 2)): 2, ("blue", (2, 2)): 5}


@pytest.mark.parametrize("model, bricks", [("wall", 13), ("house", 23)])
def test_examples_become_designs_that_build_two_reads(stock, tmp_path, model, bricks):
    name, model = D.load_model(MODELS / f"{model}.yaml")
    s = stock()
    p = D.plan(name, model, s)
    built, who = load_shared(D.write(p, tmp_path / "d.yaml"))
    assert len(built) == bricks and (built, who) == (p.bricks, p.arms) and set(who) == {"left", "right"}
    assert not list(tmp_path.glob("*.new"))
    for a in D.ARMS:                                      # nobody needs a brick from the other side
        assert not Counter((b.colour, b.size) for b, w in zip(built, who) if w == a) - s.by_arm[a]
    dc, dr = {(b.col - model[i].brick.col, b.row - model[i].brick.row) for b, i in zip(built, p.source)}.pop()
    assert sorted(p.source) == list(range(bricks))        # the same model, only moved as a whole
    assert all((b.layer, b.cols, b.rows) == (model[i].brick.layer, model[i].brick.cols, model[i].brick.rows) and b.col - dc == model[i].brick.col
               and b.row - dr == model[i].brick.row for b, i in zip(built, p.source))
    lo, hi = min(b.col for b in built), max(b.col + b.cols for b in built)
    assert abs((lo + hi) / 2 - 16) <= 0.5


def test_solid_block_is_refused_with_a_reason(stock):
    with pytest.raises(BuildError, match=r"no building order works: brick 1 .* right beside brick 2 .*nearly 3 free studs(.|\n)*works without these 2: brick 2 .* brick 3"):
        D.plan("block", D.load_model(MODELS / "solid_block.yaml")[1], stock())


def test_two_side_by_side_are_refused_with_a_move_that_works(stock):
    two = parts(Brick(0, 0, 0, 4, 2, "red"), Brick(0, 2, 0, 4, 2, "red"))
    with pytest.raises(BuildError, match=r"move brick 1 .* 3 studs forward:\n +- \{at: \[0, -3\]"):
        D.plan("two", two, stock())
    two[0] = parts(Brick(0, -3, 0, 4, 2, "red"))[0]
    assert len(D.plan("two", two, stock()).bricks) == 2


def test_ring_of_four_each_beside_the_next(stock):
    ring = parts(Brick(0, 0, 0, 4, 2, "red"), Brick(4, 0, 0, 2, 4, "red"), Brick(2, 4, 0, 4, 2, "red"), Brick(0, 2, 0, 2, 4, "red"))
    with pytest.raises(BuildError, match="no building order works"):
        D.plan("ring", ring, stock())


def test_taking_apart_finds_an_order_whenever_there_is_one():
    from itertools import permutations
    rng, seen = random.Random(3), Counter()
    for _ in range(500):
        bricks = []
        while len(bricks) < 5:
            w, n = rng.choice([(4, 2), (2, 4), (2, 2)])
            b = Brick(8 + rng.randrange(10), 8 + rng.randrange(10), int(rng.random() < 0.25), w, n, "red")
            if not D.overlap([*bricks, b]):
                bricks.append(b)
        if not all(D.rests(b, bricks) for b in bricks):
            continue

        def good(o):
            try:
                return check_design([bricks[i] for i in o]) is None and all(D.grips(bricks[i], [bricks[k] for k in o[:n]]) for n, i in enumerate(o))
            except BuildError:
                return False
        order, stuck = D.take_apart(bricks)
        possible = any(good(o) for o in permutations(range(5)))
        assert possible == (not stuck) and (stuck or good(order))
        seen[possible] += 1
    assert min(seen[True], seen[False]) >= 5              # both kinds were tried


def test_open_fingers_need_more_than_two_studs():
    wall = Brick(8, 8, 0, 4, 2, "red")
    for gap, room in ((2, False), (3, True)):
        other = Brick(8, 10 + gap, 0, 4, 2, "red")
        assert bool(wall.finger_turns([other])) == bool(D.grips(wall, [other])) == room
    assert D.grips(wall, [Brick(12, 7, 0, 2, 4, "red")])  # one turned at its end, sticking out a stud, is not in the way
    assert not D.grips(Brick(12, 7, 0, 2, 4, "red"), [wall])         # the other way round it is


def stepped_house():
    """The user's model of 2026-12-25: a wall 2 studs deep, and a stepped roof of bricks lying across it."""
    out = [Brick(c, 15, z, 4, 2, "brown") for z in range(3) for c in (7, 21)]
    out += [Brick(11, 15, z, 4, 2, "yellow" if z in (1, 2) else "brown") for z in range(4)] + [Brick(15, 15, z, 4, 2, "brown") for z in range(6)]
    out += [Brick(19, 15, z, 2, 2, "blue") for z in range(5)]
    out += [Brick(c, 14, z, 2, 4, "brown") for c, z in ((9, 3), (11, 4), (13, 4), (13, 5), (15, 6), (21, 3))]
    return out + [Brick(c, 14, z, 2, 4, "red") for c, z in ((7, 3), (9, 4), (11, 5), (13, 6), (15, 7), (17, 6), (19, 5), (21, 4), (23, 3))]


def test_roof_bricks_side_by_side_are_refused_with_a_wall_that_works(stock, tmp_path, capsys):
    model = stepped_house()
    with pytest.raises(D.NoOrder, match=r"only be gripped by its two long sides(.|\n)*Nothing was changed") as e:
        D.plan("house", parts(*model), stock())
    new = e.value.instead
    outline = lambda bricks: {(b.layer, c) for b in bricks for c in range(b.col, b.col + b.cols)}
    assert outline(new) == outline(model)
    p = D.plan("house", parts(*new), stock())             # it really can be built, from what is there
    assert p.steps_back == 0 and not p.tight and Counter((b.colour, b.size) for b in new) <= stock().all
    f = tmp_path / "m.yaml"
    f.write_text("bricks:\n" + "".join(f"  {D.as_line(b)}\n" for b in model))
    assert D.main([str(f), "--stock", str(tmp_path / "stock.json"), "--propose", str(tmp_path / "p.yaml")]) == 1
    assert [q.brick for q in D.load_model(tmp_path / "p.yaml")[1]] == new


def test_loose_bricks_that_lock_each_other_dont_count(stock):
    two = loose(left=[("red", 4, 1), ("brown", 4, 1), ("blue", 2, 1)])
    two[0]["after"], two[1]["after"], two[2]["after"] = {"left": [1]}, {"left": [0]}, {"left": []}
    s = stock(two)
    assert s.all == {("blue", (2, 2)): 1} and len(s.locked) == 2
    with pytest.raises(BuildError, match="move them apart: red 2x4 at"):
        D.plan("x", parts(Brick(0, 0, 0, 4, 2, "red")), s)
    two[1]["after"] = {}                                  # now the brown one can go first
    assert sum(stock(two).all.values()) == 3


def test_what_would_tip_or_float(stock):
    base = Brick(0, 0, 0, 4, 2, "red")
    with pytest.raises(BuildError, match=r"brick 2 .* only held at one end(.|\n)*move brick 2 .* 2 studs left"):
        D.plan("x", parts(base, Brick(3, 0, 1, 4, 2, "red")), stock())
    with pytest.raises(BuildError, match="brick 2 .* has nothing under it"):
        D.plan("x", parts(base, Brick(0, 0, 2, 4, 2, "red")), stock())
    with pytest.raises(BuildError, match="lowest brick is on layer 1"):
        D.plan("x", parts(Brick(0, 0, 1, 4, 2, "red")), stock())
    with pytest.raises(BuildError, match="brick 1 .* and brick 2 .* same place"):
        D.plan("x", parts(base, Brick(2, 0, 0, 4, 2, "red")), stock())
    with pytest.raises(BuildError, match="36 columns long"):
        D.plan("x", parts(base, Brick(32, 0, 0, 4, 2, "red")), stock())


def test_missing_bricks_are_never_swapped_silently(stock):
    with pytest.raises(BuildError) as e:
        D.plan("x", parts(Brick(0, 0, 0, 4, 2, "blue"), Brick(4, 0, 0, 4, 2, "green")), stock())
    said = str(e.value)
    assert "1 more blue 2x4" in said and "1 more green 2x4" in said and "two blue 2x2s side by side" in said and "a brown one" in said
    assert "nothing was changed" in said and "With all of these the model can be built" in said
    with pytest.raises(BuildError, match="nothing on the table can stand in"):
        D.plan("x", parts(Brick(0, 0, 0, 4, 2, "red")), stock([]))


def test_allowed_colours_stand_in_only_when_needed(stock):
    s = stock(loose([("red", 4, 1), ("brown", 4, 1)], [("yellow", 4, 1)]))
    one = parts((Brick(0, 0, 0, 4, 2, "red"), ("brown",)))
    assert D.plan("x", one, s).bricks[0].colour == "red"
    p = D.plan("x", one + parts(Brick(4, 0, 0, 4, 2, "red")), s)         # the strict one gets the red
    assert {i: b.colour for b, i in zip(p.bricks, p.source)} == {0: "brown", 1: "red"} and len(p.swapped) == 1 and "will be brown" in p.swapped[0]


def test_arms_take_turns_when_they_can(stock):
    row = parts(*(Brick(4 * i, 0, 0, 4, 2, "brown") for i in range(6)))
    p = D.plan("row", row, stock())
    assert p.repeats == 0 and all(a != b for a, b in zip(p.arms, p.arms[1:]))
    only = D.plan("row", row, stock(loose([("brown", 4, 6)])))
    assert set(only.arms) == {"right"} and only.repeats == 5


def test_bricks_no_arm_can_take_dont_count(stock):
    s = stock([dict(colour="red", studs=[4, 2], xy=[0.55, -0.1], yaw=0, arms=[]), dict(colour="red", studs=[4, 2], xy=[0.55, -0.1], yaw=0, arms=["right"]),
               dict(colour="red", studs=[4, 2], xy=[0.30, -0.1], yaw=0, arms=["left", "right"]), dict(colour="red", studs=[2, 4], xy=[0.55, 0], yaw=0, arms=["left", "right"])])
    assert s.unusable == 3 and s.by_arm["left"] == {("red", (4, 2)): 1} and not s.by_arm["right"]
    with pytest.raises(BuildError, match="3 more were seen where no arm can take them"):
        D.plan("x", parts(Brick(0, 0, 0, 4, 2, "red"), Brick(4, 0, 0, 4, 2, "red")), s)


def test_mistakes_in_a_model_are_all_named(tmp_path):
    f = tmp_path / "m.yaml"
    f.write_text("bricks:\n  - {at: [0, 0], layer: 0, colour: pink}\n  - {at: [0, 0.5], layer: 0}\n  - {at: [0, 0], colour: red}\n"
                 "  - {at: [0, 4], layer: 0, size: [6, 2]}\n  - {at: [0, 4], layer: 0, color: red, turned: yes}\n")
    with pytest.raises(BuildError) as e:
        D.load_model(f)
    for said in ("brick 1: no such colour: pink", "brick 2: 0.5 is not", "brick 3: no layer", "brick 4: size 6 by 2", "brick 5: doesn't know turned"):
        assert said in str(e.value)


def test_command(stock, tmp_path, monkeypatch, capsys):
    import cv2
    stock()
    out, png = tmp_path / "new" / "wall.yaml", tmp_path / "new" / "wall.png"
    args = ["--stock", str(tmp_path / "stock.json"), "--out", str(out), "--preview", str(png)]
    assert D.main([str(MODELS / "wall.yaml"), *args, "--at", "4,6"]) == 0
    assert min(b.col for b in load_shared(out)[0]) == 4 and "13 bricks" in capsys.readouterr().out
    im = cv2.imdecode(np.frombuffer(png.read_bytes(), np.uint8), 1)
    for colour in ("brown", "red", "blue", "yellow"):     # each can be seen
        assert (np.abs(im.astype(int) - D.PAINT[colour]).max(2) <= 2).sum() > 500
    before = out.read_bytes()
    assert D.main([str(MODELS / "solid_block.yaml"), *args]) == 1 and out.read_bytes() == before
    assert "no building order works" in capsys.readouterr().err
    assert D.main([str(out), "--stock", args[1], "--out", str(out)]) == 1 and out.read_bytes() == before
    assert D.main([str(MODELS / "wall.yaml"), "--stock", args[1], "--at", "30,6"]) == 1


def test_the_bricks_that_dont_go_are_named_and_no_others():
    """The house of the user's photos, 2026-12-25: roof bricks turned, side by side. All 36 bricks were named, the bottom ones too."""
    at = lambda c, layer, colour: D.Part(D.Brick(c, 0, layer, 2, 4, colour))
    wall = [D.Part(D.Brick(c, 1, 0, 4, 2, "brown")) for c in (0, 4, 8)]
    parts = [*wall, *(at(c, 1, "red") for c in range(0, 12, 2)), *(at(c, 2, "red") for c in range(0, 12, 2))]
    said = D.smallest_change(parts, D.take_apart([p.brick for p in parts])[1])
    out = [i for i in range(len(parts)) if D.named(parts, i) in said]
    assert "No single change" in said and not set(out) & {0, 1, 2} and 0 < len(out) < len(parts) - 3
    assert D.works([p.brick for i, p in enumerate(parts) if i not in out])
