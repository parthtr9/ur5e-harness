"""The handover, played out by two kinematic arms and a brick that goes where the hand holding it goes."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

import test_collision as TC
from test_collision import scene  # noqa: F401
from urcell import handover as H
from urcell.autocal import inverse_kinematics
from urcell.geometry import apply, inverse, transform
from urcell.kinematics import flange_pose
from urcell.pick import TIP_CLEARANCE, PickError

L = 0.192
CAM = {"left": np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]), "right": np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])}


class World:
    """The brick's two ends (underside, bench frame), and who holds it."""

    def __init__(self, scene):
        self.scene, self.ends, self.held_by, self.log, self.hands = scene, None, {}, [], {}

    def moved(self, name):
        if self.held_by and next(iter(self.held_by)) == name:        # the first to grip it steers it
            self.ends = apply(self.hands[name].pose() @ self.held_by[name], self._local)

    def close(self, name):
        T = self.hands[name].pose()
        tip = (T @ [0, 0, self.scene.tools[name].tip, 1])[:3]
        a, b = self.ends
        u = (b - a) / L
        along, across = (tip - a) @ u, np.linalg.norm(np.cross(tip - a, u)[2])
        up = (tip - a - along * u)[2]
        jaws = T[:3, :3] @ np.cross([0, 0, 1.0], self.hands[name].along)
        if not (0.01 < along < L - 0.01 and across < 0.0045 and -0.001 < up < 0.018 and abs(jaws @ u) < 0.05):
            return False
        self.held_by[name] = np.eye(4)
        if len(self.held_by) == 1:
            self._grab(name)
        return True

    def _grab(self, name):
        self._local = apply(inverse(self.hands[name].pose()), self.ends)
        self.held_by = {name: np.eye(4)}

    def open(self, name):
        if name in self.held_by:
            rest = [n for n in self.held_by if n != name]
            assert rest or min(self.ends[:, 2]) < 0.012, "the brick was dropped from a height"
            self.held_by = {}
            if rest:
                self._grab(rest[0])


class Hand:
    """Arm, gripper and the parts of Picker the handover uses. off: the real arm is this far from the nominal one."""

    def __init__(self, world, name, off=(0, 0, 0), misses=False, slips=False, skew=0.0, width=640):
        self.w, self.name, self.along, self.misses, self.slips = world, name, ALONG[name], misses, slips
        self.skew, self.width = skew, width
        self.off, self.q, self.arm, self.gripper = transform(np.eye(3), off), TC.HOME[name].copy(), self, self
        R = np.eye(3)
        x = np.cross(self.along, [0, 0, 1.0])
        self.cal = SimpleNamespace(tip=np.array([0, 0, world.scene.tools[name].tip]), T_base_table=inverse(world.scene.bases[name]),
                                   T_flange_cam=transform(np.column_stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]]), -0.08 * self.along))
        world.hands[name] = self

    # arm
    def joints(self): return self.q.copy()
    def flange(self): return self.off @ flange_pose(self.q)
    def pose(self): return self.w.scene.bases[self.name] @ self.flange()

    def move(self, q):
        assert np.abs(q).max() < 2 * math.pi
        self.w.log.append((self.name, "move"))
        self.q = np.array(q)
        self.w.moved(self.name)

    # picker
    def line(self, T, speed, guarded=False):
        q = inverse_kinematics(inverse(self.off) @ T, self.q)
        assert q is not None and np.abs(q - self.q).max() < 1.0
        self.move(q)

    def has_brick(self, s): return s.holding

    def held_out(self, out_base):
        d = inverse(self.w.scene.bases[self.name])[:3, :3] @ (self.w.ends[1] - self.w.ends[0]) / L
        return d if d @ out_base > 0 else -d

    def place(self): self.w.log.append((self.name, "put back"))

    def pick(self, offset):
        a, b = self.w.ends
        u, m = (b - a) / L, (a + b) / 2
        T = min((H.hand(self.along, self.cal.tip[2], m - offset * s * u + [0, 0, TIP_CLEARANCE], s * u) for s in (1, -1)),
                key=lambda T: np.linalg.norm(T[:2, 3] - self.w.scene.bases[self.name][:2, 3]))
        T = inverse(self.off) @ inverse(self.w.scene.bases[self.name]) @ T
        up = T.copy()
        up[2, 3] += 0.1
        self.q = H.solutions(up, TC.START[self.name], TC.START[self.name])[0]
        self.q = inverse_kinematics(T, self.q)
        assert self.grasp().holding
        tip, c, s = (self.pose() @ [0, 0, self.cal.tip[2], 1])[:3], math.cos(self.skew), math.sin(self.skew)
        self.w.ends = (self.w.ends - tip) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + tip      # it turns in the jaws
        self.w._grab(self.name)
        self.move(inverse_kinematics(up, self.q))
        return SimpleNamespace(jaw_position=640)

    # gripper
    def state(self):
        if self.slips and len(self.w.log) and self.w.log[-1] == ("right", "open"):
            self.w.held_by.pop(self.name, None)
        return SimpleNamespace(holding=self.name in self.w.held_by, position=self.width)

    def open(self):
        self.w.log.append((self.name, "open"))
        self.w.open(self.name)

    def grasp(self):
        ok = not self.misses and self.w.close(self.name)
        self.w.log.append((self.name, "grip" if ok else "closed on nothing"))
        return SimpleNamespace(holding=ok, position=self.width if ok else 30)


ALONG = {"left": np.array([1.0, 0, 0]), "right": np.array([0, -1.0, 0])}


def rig(scene, yaw=80.0, skew=0.0, **left):
    for n, s in (("left", (-0.084, 0, 0.064)), ("right", (0, 0.084, 0.06))):
        scene.tools[n].camera = np.array(s)
    w = World(scene)
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0])
    w.ends = np.array([0.18, -0.13, 0]) + np.array([[-0.5], [0.5]]) * L * u
    right, l = Hand(w, "right", (0.002, -0.003, 0.002), skew=skew), Hand(w, "left", (-0.002, 0.002, 0.001), **left)
    planner = H.Planner(scene, ALONG, TC.START, TC.HOME, {n: (0.03, 0.16) for n in ALONG}, L)
    guard = SimpleNamespace(scene=scene, plan_gap=0.05, stop_gap=0.03)
    h = H.Handover(right, l, planner, guard, log=lambda s: None, sleep=lambda s: None)
    h.movers = {"right": right, "left": l}
    right.spec = l.spec = SimpleNamespace(length=L)
    return w, h, guard


@pytest.mark.parametrize("yaw", [80, 20, -40])
def test_the_brick_ends_up_flat_on_the_other_side(scene, yaw):
    w, h, guard = rig(scene, yaw)
    h.run()
    assert not w.held_by
    assert np.abs(w.ends[:, 2]).max() < 0.010 and abs(w.ends[0, 2] - w.ends[1, 2]) < 0.004        # flat, within a few mm of the table
    assert w.ends[:, 0].mean() > 0.40
    grip, let_go = w.log.index(("left", "grip")), w.log.index(("right", "open"))
    assert grip < let_go                                                       # never let go before the other has it
    for n in ALONG:
        assert np.allclose(w.hands[n].q, TC.HOME[n])
    assert (guard.plan_gap, guard.stop_gap) == (0.05, 0.03) and not scene.touching
    assert all(t.held is None for t in scene.tools.values())


@pytest.mark.parametrize("giver", ("right", "left"))
def test_a_longer_brick_can_be_planned_both_ways(scene, giver):
    w, h, _ = rig(scene)
    h.planner.length = 0.256
    taker = {"right": "left", "left": "right"}[giver]
    out = np.array([1.0 if giver == "right" else -1.0, 0, 0])
    at = {"right": [0.15, -0.13, 0.104], "left": [0.40, -0.13, 0.104]}[giver]
    q = H.solutions(inverse(scene.bases[giver]) @ H.hand(ALONG[giver], scene.tools[giver].tip, np.array(at), out),
                    TC.START[giver], TC.START[giver])[0]
    assert h.planner.plan(giver, taker, q).place


def test_a_miss_puts_the_brick_back(scene):
    w, h, guard = rig(scene, misses=True)
    with pytest.raises(H.HandoverError, match="put it back"):
        h.run()
    assert ("right", "put back") in w.log and ("right", "open") not in w.log
    assert np.allclose(w.hands["left"].q, TC.HOME["left"]) and guard.plan_gap == 0.05


@pytest.mark.parametrize("deg", (3, -3))
def test_a_brick_that_sits_crooked_in_the_hand_is_met_where_it_is(scene, deg):
    """Seen live: 2.6 deg put the free end 7 mm off, a jaw pushed it, and the brick fell when the giver let go."""
    w, h, _ = rig(scene, skew=math.radians(deg))
    h.run()
    assert not w.held_by and w.ends[:, 0].mean() > 0.40 and np.abs(w.ends[:, 2]).max() < 0.010


@pytest.mark.parametrize("bad, why", ((dict(skew=math.radians(9)), "too crooked"), (dict(width=540), "put it back")))
def test_too_crooked_or_a_corner_grip_is_put_back(scene, bad, why):
    w, h, _ = rig(scene, **bad)
    with pytest.raises(H.HandoverError, match=why):
        h.run()
    assert ("right", "put back") in w.log and ("right", "open") not in w.log


def test_a_slip_during_the_exchange_stops_everything(scene):
    w, h, guard = rig(scene, slips=True)
    with pytest.raises(H.HandoverError, match="left lost the brick"):
        h.run()
    assert w.log[-1] == ("right", "open")                                      # nothing moved after that
    assert guard.plan_gap == 0.05 and not scene.touching


def test_the_plan_keeps_the_arms_apart(scene):
    w, h, _ = rig(scene)
    q = H.solutions(inverse(scene.bases["right"]) @ H.hand(ALONG["right"], 0.1482, np.array([0.1, -0.13, 0.104]), np.array([1.0, 0, 0])),
                    TC.START["right"], TC.START["right"])[0]
    p = h.planner.plan("right", "left", q)
    g, label, own = scene.gaps({"left": p.take, "right": p.give[-1]})
    assert g[0][[" and right" in s for s in label]].min() > 0.04


def test_an_unreachable_start_is_refused(scene):
    w, h, _ = rig(scene)
    h.planner.scene.bases["left"][0, 3] += 1.0
    with pytest.raises(H.HandoverError, match="can't plan"):
        h.planner.plan("right", "left", TC.START["right"])
