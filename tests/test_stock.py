"""The list of loose bricks, on drawn pictures of the real cell: its calibration, but no camera and no arm."""
import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from urcell import stock as K
from urcell.studs import BRICK, PITCH, coloured_bricks, from_above
from urcell.arm import ArmError

WOOD = np.array((150, 185, 225.0))
PAINT = {"brown": (75, 95, 150), "red": (45, 20, 175), "blue": (175, 95, 20), "yellow": (70, 185, 235)}       # BGR, as the camera sees them


@pytest.fixture(scope="module")
def cell():
    try:
        return K.Cell()
    except (ArmError, OSError) as e:
        pytest.skip(f"no calibrated cell here: {e}")


def corners(x, y, yaw, studs):
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = studs[0] * PITCH / 2 - 0.0001, studs[1] * PITCH / 2 - 0.0001
    return [(x + i * a * c - j * b * s, y + i * a * s + j * b * c) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def picture(cell, bricks, light=1.0, noise=2.0):
    """The table on a grey floor with streaky wood, the plate, and bricks (colour, x, y, yaw, studs); a bit soft, as the real one."""
    k, (h, w) = 4, (cell.optics.height, cell.optics.width)
    im = np.full((h * k, w * k, 3), 95, np.uint8)

    def fill(points, z, colour):
        uv = K.pixels(cell.optics, cell.T_bench_cam, [(*p, z) for p in points])
        cv2.fillPoly(im, [np.rint((uv + 0.5) * k).astype(np.int32)], tuple(float(v) for v in colour))
    rng = np.random.default_rng(1)
    long = [(x, y) for x, y in np.linspace(K.TABLE[0], K.TABLE[1], 30)] + [(x, y) for x, y in np.linspace(K.TABLE[2], K.TABLE[3], 30)]
    fill(long, 0, WOOD)
    for i in range(24):                                   # boards of slightly different wood
        x, y = rng.uniform(-0.6, 0.9), rng.uniform(-0.45, 0.02)
        fill([(x, y), (x + 0.2, y), (x + 0.2, y + 0.045), (x, y + 0.045)], 0, WOOD * rng.uniform(0.88, 1.08))
    fill(cell.plate, 0.003, (252, 252, 252))
    for colour, x, y, yaw, studs in bricks:
        fill(corners(x, y, yaw, studs), BRICK, PAINT[colour] if isinstance(colour, str) else colour)
    im = cv2.GaussianBlur(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 0.7).astype(float)
    return np.clip(im * light + rng.normal(0, noise, im.shape), 0, 255).astype(np.uint8)


LAID = [("brown", 0.00, -0.10, 1.5, (4, 2)), ("brown", -0.10, -0.03, 0.4, (4, 2)), ("red", -0.08, -0.17, 1.2, (4, 2)),
        ("yellow", 0.05, 0.02, -0.8, (4, 2)), ("yellow", 0.06, -0.09, 1.6, (4, 2)), ("blue", -0.03, -0.29, 0.3, (2, 2)),
        ("blue", -0.13, -0.10, 0.0, (2, 2)), ("brown", 0.55, -0.06, 1.4, (4, 2)), ("red", 0.60, 0.03, 0.0, (4, 2)), ("red", 0.50, -0.20, 1.9, (2, 2))]


@pytest.mark.parametrize("light", [0.5, 1.0, 1.1])
def test_every_brick_is_listed_once_with_its_colour_size_place_and_turn(cell, light):
    found = cell.bricks(picture(cell, LAID, light))
    assert len(found) == len(LAID)
    for colour, x, y, yaw, studs in LAID:
        s = min(found, key=lambda s: np.linalg.norm(s.xy - [x, y]))
        assert (s.colour, s.studs) == (colour, studs) and np.linalg.norm(s.xy - [x, y]) < 0.003
        half = math.pi / (2 if studs == (2, 2) else 1)
        assert abs((s.yaw - yaw + half / 2) % half - half / 2) < math.radians(12 if studs == (2, 2) else 5)


def test_only_the_table_counts(cell):
    beside = [("red", 0.2, 0.22, 0.0, (4, 2)), ("blue", 0.2, -0.60, 0.0, (2, 2))]
    cx, cy = cell.plate.mean(0)
    on_plate = [("red", cx, cy, 0.0, (4, 2)), ("brown", cx + 0.05, cy, 0.0, (4, 2))]
    assert [s.colour for s in cell.bricks(picture(cell, beside + on_plate + LAID[:1]))] == ["brown"]


def test_long_bars_big_things_and_stains_are_no_bricks(cell):
    odd = [("blue", 0.0, -0.1, 0.2, (12, 2)), ("red", 0.6, -0.1, 0.0, (6, 6)), ((70, 70, 70), -0.1, 0.0, 0.0, (20, 1)),
           (WOOD * 0.8, 0.0, -0.25, 0.3, (4, 2)), ((255, 255, 255), 0.55, 0.0, 0.3, (4, 2)), ((175, 160, 110), -0.2, -0.2, 0.0, (4, 2))]
    assert cell.bricks(picture(cell, odd)) == []


HOME = {"left": np.radians([-3.5, -90, 0, -90, 0, 90]), "right": np.radians([-17.57, -90.06, 0.07, -90.61, -0.02, -180.69])}


def test_bluish_red_is_red(cell):
    """As in the pictures of 2026-12-25, when one red brick of a row was left out."""
    assert [s.colour for s in cell.bricks(picture(cell, [((70, 25, 170), 0.571, 0.031, 1.55, (4, 2))]))] == ["red"]


def test_nothing_brick_coloured_is_dropped_in_silence(cell):
    lay = LAID[:3] + [("red", 0.60, -0.10, 0.0, (4, 2)), ("red", 0.60, -0.084, 0.0, (4, 2)),        # two that touch
                      ((200, 30, 165), 0.52, 0.0, 0.7, (4, 2)),                                      # a red no brick has
                      ((40, 40, 40), 0.60, -0.38, 0.5, (14, 1))]                                     # a cable
    image = picture(cell, lay)
    found = cell.bricks(image, HOME)
    assert len(found) == 3 and cell.left_over(picture(cell, LAID), cell.bricks(picture(cell, LAID)), HOME) == []
    left = cell.left_over(image, found, HOME)
    at = lambda x, y: next(d for d in left if np.hypot(d["xy"][0] - x, d["xy"][1] - y) < 0.01)
    assert len(left) == 3 and at(0.60, -0.092)["colour"] == "red" and "too big" in at(0.60, -0.092)["why"]
    assert at(0.52, 0.0)["colour"] == "red" and at(0.60, -0.38)["colour"] is None


def test_what_an_arm_covers_is_not_looked_at(cell):
    folded = {"right": np.radians([89.35, 0.35, -162.16, -108.62, 179.72, 90.20])}
    image = picture(cell, LAID)
    free, found = cell.bricks(image), cell.bricks(image, folded)
    assert {tuple(s.xy) for s in found} < {tuple(s.xy) for s in free}
    assert any(np.linalg.norm(s.xy - [-0.10, -0.03]) < 0.01 for s in free) and not any(np.linalg.norm(s.xy - [-0.10, -0.03]) < 0.02 for s in found)
    assert sum(s.xy[0] > 0.3 for s in found) == 3         # the other side stays


def test_a_half_hidden_brick_is_left_out(cell):
    image = picture(cell, [("brown", 0.0, -0.10, 0.0, (4, 2)), ("red", -0.10, -0.10, 0.0, (4, 2)), ((60, 60, 60), 0.012, -0.10, 0.0, (3, 8))])
    assert [s.colour for s in cell.bricks(image)] == ["red"]


def test_which_arm_and_what_is_in_the_way(cell):
    def look(bricks):
        seen = cell.bricks(picture(cell, bricks))
        assert len(seen) == len(bricks)
        out = K.as_list(seen, cell.usable(seen))
        assert json.loads(json.dumps(out)) == out
        return out, lambda x, y: next(k for k, b in enumerate(out) if np.hypot(b["xy"][0] - x, b["xy"][1] - y) < 0.01)
    out, at = look([("brown", -0.08, -0.10, 1.57, (4, 2)), ("brown", 1.10, -0.40, 0.0, (4, 2)),
                    ("brown", 0.60, 0.02, 1.57, (4, 2)), ("red", 0.634, 0.02, 0.0, (4, 2))])      # the red one can be gripped, the brown one not yet
    assert out[at(-0.08, -0.10)]["arms"] == ["right"] and "after" not in out[at(-0.08, -0.10)]
    assert out[at(1.10, -0.40)]["arms"] == [] and "left" in out[at(1.10, -0.40)]["why"]
    assert out[at(0.60, 0.02)]["arms"] == ["left"] and out[at(0.60, 0.02)]["after"] == {"left": [at(0.634, 0.02)]}
    out, at = look([("brown", 0.60, 0.02, 1.57, (4, 2)), ("red", 0.625, 0.02, 1.57, (4, 2))])     # each in the other's way
    assert [b["arms"] for b in out] == [[], []] and all("by hand" in b["why"]["left"] for b in out)


def test_the_command_writes_a_list_and_a_picture(cell, tmp_path, capsys):
    photo = tmp_path / "p.png"
    cv2.imwrite(str(photo), picture(cell, LAID[:3]))
    assert K.main(["--photo", str(photo), "--out", str(tmp_path / "s.json"), "--picture", str(tmp_path / "m.png")]) == 0
    got = json.loads((tmp_path / "s.json").read_text())
    assert len(got) == 3 and all({"colour", "studs", "xy", "yaw", "arms"} <= set(b) for b in got)
    assert cv2.imread(str(tmp_path / "m.png")) is not None and "2 brown 2x4, 1 red 2x4" in capsys.readouterr().out
    cv2.imwrite(str(photo), np.zeros((10, 10, 3), np.uint8))
    assert K.main(["--photo", str(photo)]) == 1 and K.main(["--photo", str(tmp_path / "none.png")]) == 1


def test_a_washed_out_table_is_reported(cell):
    look = cell.look((cell.optics.height, cell.optics.width))
    assert K.washed_out(picture(cell, LAID), look) < 0.05 and K.washed_out(picture(cell, LAID, 1.8), look) > 0.25


def test_a_knocked_camera_is_noticed(cell):
    image = picture(cell, LAID)
    d, a = cell.plate_shift(image)
    assert d < 0.002 and abs(a) < math.radians(0.5) and not K.out_of_place((d, a))
    c, s = math.cos(math.radians(2)), math.sin(math.radians(2))
    h, w = image.shape[:2]
    turned = cv2.warpAffine(image, np.float32([[c, -s, w / 2 - c * w / 2 + s * h / 2 + 3], [s, c, h / 2 - s * w / 2 - c * h / 2]]), (w, h))
    d, a = cell.plate_shift(turned)
    assert K.out_of_place((d, a)) and math.radians(1.5) < abs(a) < math.radians(2.5)


def test_without_a_mask_the_old_call_still_works(cell):
    found = coloured_bricks(picture(cell, LAID), cell.optics, cell.T_bench_cam, {"red"}, {(4, 2)})
    assert [(s.colour, s.studs) for s in found if -0.6 < s.xy[0] < 1.1 and -0.5 < s.xy[1] < 0.08] == [("red", (4, 2))] * 2


def test_from_above_puts_things_where_they_are(cell):
    x, y = 0.05, -0.20
    flat, lo, _ = from_above(picture(cell, [("blue", x, y, 0.0, (4, 2))], noise=0), cell.optics, cell.T_bench_cam)
    v, u = np.nonzero(flat[..., 0].astype(int) - flat[..., 2] > 80)
    keep = np.hypot(u - (x - lo[0]) * 1000, v - (y - lo[1]) * 1000) < 40
    assert np.hypot(u[keep].mean() / 1000 + lo[0] - x, v[keep].mean() / 1000 + lo[1] - y) < 0.002
