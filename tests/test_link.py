"""The reading connection: slow enough to survive a busy computer, and never trusted when it stands still."""
import sys
from types import SimpleNamespace

import pytest

from urcell import arm as A


class Rx:
    made = []

    def __init__(self, host, hz):
        self.hz, self.stamp, self.up = hz, 0.0, True
        Rx.made.append(self)

    def getTimestamp(self): return self.stamp
    def isConnected(self): return self.up
    def disconnect(self): self.up = False


@pytest.fixture
def arm(monkeypatch):
    Rx.made = []
    monkeypatch.setitem(sys.modules, "rtde_receive", SimpleNamespace(RTDEReceiveInterface=Rx))
    clock = [100.0]
    monkeypatch.setattr(A, "time", SimpleNamespace(perf_counter=lambda: clock[0], monotonic=lambda: clock[0], sleep=lambda s: None))
    a = A.Arm.__new__(A.Arm)
    a.name, a.host, a.cfg = "left", "x", SimpleNamespace(rtde_frequency=500)
    a._rx, a._moving, a._stamp, a._news, a._asked, a.stops = Rx("x", 125), "linear", None, 0.0, 0.0, 0

    def stop():
        a.stops, a._moving = a.stops + 1, None
    a.stop = stop
    a.clock = clock
    return a


def run(a, seconds, fresh=True, every=0.01):
    for _ in range(round(seconds / every)):
        a.clock[0] += every
        if fresh:
            a._rx.stamp += every
        a._check_rx()


def test_fresh_readings_keep_going_and_frozen_ones_stop_the_arm(arm):
    run(arm, 1.0)
    assert not arm.stops
    with pytest.raises(A.LinkDropped, match="froze"):
        run(arm, 0.3, fresh=False)
    assert arm.stops == 1 and len(Rx.made) == 2 and Rx.made[1].hz == 125 and not Rx.made[0].up


def test_frozen_readings_are_caught_quickly(arm):
    run(arm, 0.5)
    t = arm.clock[0]
    with pytest.raises(A.LinkDropped):
        run(arm, 1.0, fresh=False)
    assert arm.clock[0] - t < 0.13


def test_a_pause_of_our_own_is_not_a_frozen_link(arm):
    run(arm, 0.5)
    arm.clock[0] += 0.5                      # this program was busy, and the new reading isn't in at the first look
    arm._check_rx()
    run(arm, 0.5)
    assert not arm.stops


def test_a_still_arm_may_wait(arm):
    arm._moving = None
    run(arm, 1.0, fresh=False)
    assert not arm.stops


def test_a_closed_link_stops_and_reopens(arm):
    run(arm, 0.1)
    arm._rx.up = False
    with pytest.raises(A.LinkDropped, match="dropped"):
        arm._check_rx()
    assert arm.stops == 1 and arm._rx.up
