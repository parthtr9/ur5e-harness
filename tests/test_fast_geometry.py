"""The planning was made some 20 times faster on 2026-12-29. Here is the slow code it replaced, as it was, and both must say the same."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("cv2")
from urcell import autocal as A
from urcell import collision as C
from urcell import kinematics as K
from urcell import studs as S
from urcell.arm import ArmError
from urcell.geometry import apply
from urcell.kinematics import ALPHA, A as DH_A, D as DH_D, RADII

# ------------------------------------------------------------------ as it was


def old_chain(q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    T = np.eye(4)
    out = np.empty((6, 3))
    for i in range(6):
        th = float(q[i])
        ct, st = math.cos(th), math.sin(th)
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct],
                          [st, ct * ca, -ct * sa, DH_A[i] * st],
                          [0.0, sa, ca, DH_D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
        out[i] = T[:3, 3]
    return out, T


def old_ik(T: np.ndarray, near: np.ndarray, steps: int = 60) -> np.ndarray | None:
    """Nominal UR5e joints for a flange pose, starting from near. Within a few mm of the real arm: enough for viewpoints."""
    q = np.array(near, float)

    def err(q):
        F = old_chain(q)[1]
        R = T[:3, :3] @ F[:3, :3].T
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.trace(R) < 1.0:                              # over 90 deg away: keep the direction, full length
            w = w / max(np.linalg.norm(w), 1e-9)
        return np.r_[T[:3, 3] - F[:3, 3], 0.3 * w]
    for _ in range(steps):
        e = err(q)
        if np.linalg.norm(e) < 2e-4:
            return q
        J = np.column_stack([(err(q + d) - e) / 1e-6 for d in 1e-6 * np.eye(6)])
        dq = -np.linalg.solve(J.T @ J + 1e-5 * np.eye(6), J.T @ e)
        q += dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
    return None


def old_violation(zones, q: np.ndarray, T_bench_base: np.ndarray, tool: np.ndarray) -> str | None:
    """Why configuration q is not allowed, or None. tool: (N, 4) spheres x, y, z, r in the flange frame."""
    joints = old_chain(q)[0]
    chain = np.vstack([[0, 0, 0], joints])
    F = old_chain(q)[1]
    t = apply(F, tool[:, :3])
    base = np.vstack([a + (b - a) * s for a, b in zip(chain[1:-1], chain[2:]) for s in np.linspace(0, 1, 6)])
    links = np.r_[np.repeat(np.maximum(RADII[:-1], RADII[1:]), 6)]
    # the tool against the arm's own upper arm, forearm and base column
    for a, b, r in ((chain[0], chain[1], 0.09), (chain[1], chain[2], 0.075), (chain[2], chain[3], 0.07)):
        s = np.clip((t - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        gap = np.linalg.norm(t - (a + s[:, None] * (b - a)), axis=1) - tool[:, 3] - r
        if gap.min() < 0.03:
            return "the tool comes too close to the arm itself"
    p = apply(T_bench_base, np.vstack([base, t]))
    r = np.r_[links, tool[:, 3]]
    wrist = np.r_[np.arange(len(base)) >= 18, np.ones(len(t), bool)]
    if np.any(p[wrist, 2] - r[wrist] < zones.clearance):
        return "too close to the table"
    if np.any(p[:, 2] + r > zones.ceiling):
        return "too high"
    if np.any(np.linalg.norm(p[:, :2] - zones.pole, axis=1) - r < zones.pole_radius):
        return "too close to the overhead camera's pole"
    low = p[:, 0] - r
    if zones.from_right:
        high = p[:, 0] + r
        if np.any(high > zones.other_arm_x) or np.any(high[p[:, 2] + r > zones.other_arm_z] > zones.other_arm_high_x):
            return "too close to the other arm"
    elif np.any(low < zones.other_arm_x) or np.any(low[p[:, 2] + r > zones.other_arm_z] < zones.other_arm_high_x):
        return "too close to the other arm"
    if np.any(p[wrist, 1] + r[wrist] > zones.people_y):
        return "over the edge where people stand"
    return None


def old_connect(ws, q0: np.ndarray, q1: np.ndarray, tries: int = 250) -> list[np.ndarray] | None:
    """Stops from q0 to q1 (q1 included), every leg checked: straight, or by way of one point in between."""
    if ws.problem(q0, q1) is None:
        return [q1]
    if ws.problem(q1, q1) or ws.problem(q0, q0):
        return None                                    # no way round helps if an end isn't allowed
    rng = np.random.default_rng(0)                     # the same plan every time
    best = None
    for _ in range(tries):
        via = q0 + rng.uniform(0, 1) * (q1 - q0) + np.r_[rng.uniform(-0.45, 0.45, 4), 0, 0]
        size = np.abs(via - q0).max() + np.abs(q1 - via).max()
        if (best is None or size < best[0]) and ws.problem(q0, via) is None and ws.problem(via, q1) is None:
            best = (size, via)
    return None if best is None else [best[1], q1]


# ------------------------------------------------------------------ against what it is now


@pytest.fixture(scope="module")
def cell():
    from urcell.stock import Cell
    try:
        return Cell()
    except (ArmError, OSError) as e:
        pytest.skip(f"no calibrated cell here: {e}")


def near(ws, rng, wide):
    return ws.start + rng.uniform(-wide, wide, 6)


def test_forward_kinematics():
    Q = np.random.default_rng(0).uniform(-6, 6, (500, 6))
    o, z, R = K.chains(Q)
    for i, q in enumerate(Q):
        (p, T), (p2, T2) = old_chain(q), K._chain(q)
        assert np.abs(p - p2).max() < 1e-12 and np.abs(T - T2).max() < 1e-12
        assert np.abs(o[i, 1:] - p).max() < 1e-12 and np.abs(R[i] - T[:3, :3]).max() < 1e-12 and np.abs(z[i, 6] - T[:3, 2]).max() < 1e-12
        one = K.chains(q)
        assert all(np.abs(x[0] - y[i]).max() < 1e-12 for x, y in zip(one, (o, z, R)))


@pytest.mark.parametrize("name", ["left", "right"])
def test_inverse_kinematics_where_the_arms_work(cell, name):
    """From the start pose to anywhere the hand goes in a build."""
    ws, rng, found = cell.builders[name].p.ws, np.random.default_rng(1), 0
    for _ in range(150):
        T = old_chain(near(ws, rng, 0.7))[1]
        a, b = old_ik(T, ws.start), A.inverse_kinematics(T, ws.start)
        assert (a is None) == (b is None)
        if a is not None:
            found += 1
            assert np.abs(a - b).max() < 1e-4             # both stop once within 0.2 mm of the pose
            assert np.abs(old_chain(b)[1][:3, 3] - T[:3, 3]).max() < 2.1e-4
    assert found > 100


@pytest.mark.parametrize("name", ["left", "right"])
def test_zones_and_ways_round(cell, name):
    ws, rng, said = cell.builders[name].p.ws, np.random.default_rng(2), set()
    Q = np.array([near(ws, rng, 1.0) for _ in range(400)])
    want = [old_violation(ws.zones, q, ws.T_bench_base, ws.tool) for q in Q]
    assert [ws.zones.violation(q, ws.T_bench_base, ws.tool) for q in Q] == want
    first = next(i for i, w in enumerate(want) if w)
    assert ws.zones.first_violation(Q, ws.T_bench_base, ws.tool) == [(first, want[first])]
    assert len(set(want)) >= 5
    good, n = [q for q, w in zip(Q, want) if not w and ws.problem(q, q) is None], 0
    for a, b in zip(good[:24], good[24:48]):
        x, y = old_connect(ws, a, b, 60), ws.connect(a, b, 60)
        assert (x is None) == (y is None) and (x is None or np.array_equal(x, y))
        said.add(None if x is None else len(x))
    assert said >= {1, 2}


@pytest.mark.parametrize("held", [False, True])
def test_every_combination_of_two_paths(cell, held):
    """The guard's check before a move: nothing it would have refused may pass now."""
    scene, rng, said = cell.scene, np.random.default_rng(3), [0, 0]
    tool = scene.tools["left"]
    tool.held = np.array([[-0.016, 0, 0.15], [0.016, 0, 0.15]]) if held else None
    try:
        for _ in range(120):
            q = {}
            for n, b in cell.builders.items():
                a = near(b.p.ws, rng, 0.8)
                q[n] = a + np.linspace(0, 1, rng.integers(1, 20))[:, None] * rng.uniform(-0.8, 0.8, 6)
            gap = float(rng.choice([0.03, 0.05, 0.12]))
            g, label, own = scene.gaps(q, every=True)
            need = scene.needs(label, own, gap)
            low = g.min(0)
            bad = (low < need) & (low < g[0] - 0.002)
            got = scene.trouble(q, gap, every=True)
            said[int(bad.any())] += 1
            assert (got is not None) == bad.any()
            if got:
                k = int(np.argmin(np.where(bad, low - need, np.inf)))
                assert got.what == label[k] and got.gap == pytest.approx(low[k], abs=1e-9)
            assert scene.closest(q) == pytest.approx(g[:, ~own].min(), abs=1e-9)
    finally:
        tool.held = None
    assert min(said) > 15


def test_unknown_joints_are_trouble(cell):
    q = {n: b.p.ws.start for n, b in cell.builders.items()}
    assert cell.scene.trouble({**q, "left": np.full(6, np.nan)}, C.PLAN_GAP, every=True) is not None


@pytest.mark.parametrize("held", [None, np.array([[0, -0.016, 0.16], [0, 0.016, 0.16]])])
def test_the_other_arm_grips_while_this_one_asks(cell, held):
    """Each arm has its thread. In a rehearsal of the whole house one gripped in the middle of the other one's check: the table of what could
    touch had the brick, the list of gaps didn't, and the watch broke (2026-12-29)."""
    scene, brick, rng = cell.scene, np.array([[0, -0.016, 0.16], [0, 0.016, 0.16]]), np.random.default_rng(5)
    was = dict(scene.tools)
    starts = {n: b.p.ws.start for n, b in cell.builders.items()}
    paths = {n: q + np.linspace(0, 1, 6)[:, None] * rng.normal(0, 0.3, 6) for n, q in starts.items()}

    class Hand(C.Tool):                                   # it holds something else every time anybody asks
        def __getattribute__(self, what):
            if what != "held":
                return object.__getattribute__(self, what)
            self.asked = getattr(self, "asked", 0) + 1
            return brick if (self.asked % 2 == 0) == (held is None) else None
    try:
        answers = []
        for h in (None, brick):
            scene.tools["left"] = C.Tool(was["left"].tip, was["left"].camera, h)
            answers.append((str(scene.trouble(paths, 0.5)), str(scene.trouble(paths, 0.5, every=True)), scene.closest(paths)))
        ask = [lambda: str(scene.trouble(paths, 0.5)), lambda: str(scene.trouble(paths, 0.5, every=True)), lambda: scene.closest(paths)]
        for i, f in enumerate(ask):
            for _ in range(3):
                scene.tools["left"] = Hand(was["left"].tip, was["left"].camera)
                assert f() in (answers[0][i], answers[1][i])
    finally:
        scene.tools.update(was)


def test_part_of_the_picture_from_above(cell):
    """Cropped to the table, the same bricks, places and pixels as from the whole plane."""
    import cv2
    from urcell.stock import TABLE
    o, T, rng = cell.optics, cell.T_bench_cam, np.random.default_rng(4)
    image = cv2.GaussianBlur(rng.integers(0, 255, (o.height, o.width, 3), np.uint8), (0, 0), 3)
    look = cell.look(image.shape)
    whole, lo, sees = S.from_above(image, o, T)
    part, lo2, sees2 = S.from_above(image, o, T, part=S._around(look, o, T, S.BRICK))
    x, y = np.rint((lo2 - lo) / S.STEP).astype(int)
    h, w = part.shape[:2]
    assert part.size < 0.4 * whole.size and np.array_equal(whole[y:y + h, x:x + w], part)
    every = sees(look).copy()
    assert np.array_equal(every[y:y + h, x:x + w], sees2(look))
    every[y:y + h, x:x + w] = False                                     # and nothing on the table is left out; the lens formula's mirror
    v, u = np.nonzero(every)                                            # image 67 cm beyond its end is no table (camera turned, 2026-12-30)
    (x0, y0), (x1, y1) = TABLE.min(0) - 0.10, TABLE.max(0) + 0.10
    at = lo + np.c_[u, v] * S.STEP
    assert not ((at[:, 0] > x0) & (at[:, 0] < x1) & (at[:, 1] > y0) & (at[:, 1] < y1)).any()
