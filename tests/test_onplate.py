"""Finding a brick on the plate among built ones, in drawn pictures: right perspective, flat colours, a little noise."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from test_manip import OPT
from urcell import onplate as P
from urcell.studs import BRICK, PITCH
from urcell.vision import VisionError

PAINT = {"brown": (45, 75, 120), "red": (25, 25, 185), "blue": (190, 90, 25), "yellow": (40, 190, 225)}      # BGR
Z = 0.003


def camera(x, y, height, turn=0.0):
    c, s = math.cos(turn), math.sin(turn)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])
    T[:3, 3] = x, y, height
    return T


def draw(T, bricks, plate=0.128):
    """bricks: (middle, yaw, studs, bottom, colour), from the bottom up."""
    im = np.full((720, 1280, 3), (120, 160, 190), np.uint8)
    fill = lambda p, c: cv2.fillConvexPoly(im, cv2.convexHull(np.rint(P.pixels(OPT, T, p)).astype(np.int32)), c)
    fill(np.array([[x, y, Z] for x, y in ((-plate, -plate), (plate, -plate), (plate, plate), (-plate, plate))]), (205, 210, 215))
    for mid, yaw, studs, z, colour in bricks:
        c, lo, hi = P.box(mid, yaw, studs, z)
        dark = tuple(int(0.75 * k) for k in PAINT[colour])
        fill(np.vstack([np.column_stack([c, np.full(4, h)]) for h in (lo, hi)]), dark)
        fill(np.column_stack([c, np.full(4, hi)]), PAINT[colour])
    im = cv2.GaussianBlur(im, (0, 0), 1.0)
    return np.clip(im + np.random.default_rng(0).normal(0, 4, im.shape), 0, 255).astype(np.uint8)


def wall(layers, colour="brown"):
    return [((x * 4 * PITCH, 0.0), 0.0, (4, 2), Z + k * BRICK, colour) for k in range(layers) for x in (-1, 0, 1)]


def boxes(bricks): return [P.box(m, y, s, z) for m, y, s, z, _ in bricks]


@pytest.mark.parametrize("off, turn", [((0.0, 0.0), 0.0), ((0.005, 0.004), 9.0), ((0.003, -0.005), 7.0), ((0.0, 0.008), 0.0)])
@pytest.mark.parametrize("layers", [1, 6])
def test_a_brick_beside_its_place_with_neighbours_of_its_colour(layers, off, turn):
    built = [*wall(layers), ((-0.032, 0.0), 0.0, (4, 2), Z + layers * BRICK, "brown")]           # one neighbour already beside it
    top = Z + layers * BRICK
    T = camera(0.01, -0.05, top + 0.23)
    im = draw(T, [*built, (off, math.radians(turn), (4, 2), top, "brown")])
    at = P.find_among(im, OPT, T, (0.0, 0.0), top, (4, 2), "brown", boxes(built))
    assert np.linalg.norm(at.center - off) < 0.0035 and abs(math.degrees(at.yaw) - turn) < 6


def test_an_empty_place_is_empty():
    """On a wall of its own colour it doesn't look so, and has to be felt; on any other it does."""
    built, top = wall(3, "red"), Z + 3 * BRICK
    T = camera(0.0, -0.05, top + 0.23)
    with pytest.raises(VisionError, match="no brown brick"):
        P.find_among(draw(T, built), OPT, T, (0.0, 0.0), top, (4, 2), "brown", boxes(built))


def test_a_washed_out_picture_says_nothing():
    T = camera(0.0, -0.05, 0.23)
    with pytest.raises(VisionError, match="washed out"):
        P.find_among(np.full((720, 1280, 3), 255, np.uint8), OPT, T, (0.0, 0.0), Z, (2, 2), "blue", [])
    assert P.strays([(np.full((720, 1280, 3), 255, np.uint8), T)], OPT, (0, 0), 0.0, 0.128, Z, [])[1] == 0


VIEWS = [camera(x, y, 0.36, t) for x, y, t in ((0.0, -0.13, 0.0), (0.0, 0.13, math.pi))]


@pytest.mark.parametrize("colour", list(PAINT))
def test_a_brick_that_fell_on_the_plate(colour):
    built, fallen = wall(5, "red"), ((0.05, 0.07), 0.6, (4, 2), Z, colour)
    out, share = P.strays([(draw(T, [fallen, *built] if k else [*built, fallen]), T) for k, T in enumerate(VIEWS)], OPT, (0, 0), 0.0, 0.128, Z, boxes(built))
    assert len(out) == 1 and np.linalg.norm(out[0] - fallen[0]) < 0.012 and share > 0.9


def test_a_clean_plate():
    built = wall(5, "red")
    out, share = P.strays([(draw(T, built), T) for T in VIEWS], OPT, (0, 0), 0.0, 0.128, Z, boxes(built))
    assert out == [] and share > 0.9
    assert P.strays([(draw(VIEWS[0], built), VIEWS[0])], OPT, (0, 0), 0.0, 0.128, Z, boxes(built))[1] < 0.85                     # behind the wall
