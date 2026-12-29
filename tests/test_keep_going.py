"""The keeper that restarts a worker whose link broke."""
import sys
import textwrap

import pytest

from urcell import keep_going as K


@pytest.fixture
def run(tmp_path):
    def go(body, **kw):
        f = tmp_path / "w.py"
        f.write_text("import os, sys, time\nn = int(open(r'%s').read())\nopen(r'%s', 'w').write(str(n + 1))\nprint('try', n, 'again' if '%s' in os.environ else 'fresh', flush=True)\n"
                     % (tmp_path / "n", tmp_path / "n", K.AGAIN) + textwrap.dedent(body))
        (tmp_path / "n").write_text("0")
        stops = []
        code = K.run([sys.executable, str(f)], ["h"], log=tmp_path / "logs" / "l.log", stop=stops.append,
                     check=kw.pop("check", lambda h: None), pause=0.0, warn=0.0, silent=kw.pop("silent", 5.0), starting=kw.pop("starting", 20.0))
        return code, len(stops), (tmp_path / "logs" / "l.log").read_text()
    return go


def test_a_broken_link_and_a_crash_are_carried_on_from(run):
    code, stops, log = run("""
        if n == 0: os._exit(75)
        if n == 1: os._exit(139)
    """)
    assert code == 0 and stops == 2 and "try 0 fresh" in log and "try 2 again" in log and "lost its link" in log and "crashed (139)" in log


def test_a_hang_is_ended(run):
    code, stops, log = run("""
        print('~beat', flush=True)
        if n == 0: time.sleep(60)
    """, silent=0.8, starting=6.0)
    assert code == 0 and stops == 1 and "hung" in log and "~beat" not in log


def test_an_ordinary_error_ends_the_run(run):
    code, stops, log = run("print('error: no brick', flush=True); sys.exit(1)")
    assert code == 1 and stops == 0 and "no brick" in log and "try 1" not in log


def test_an_arm_that_is_not_well_is_left_alone(run):
    code, stops, log = run("os._exit(75)", check=lambda h: "its safety status is ROBOT_EMERGENCY_STOP")
    assert code == 1 and "EMERGENCY" in log and "try 1" not in log


def test_it_gives_up_in_the_end(run):
    code, stops, log = run("os._exit(75)")
    assert code == 1 and stops == K.RESTARTS + 1 and "giving up" in log


def test_the_worker_stops_the_arm_when_the_link_breaks(tmp_path):
    import subprocess
    f = tmp_path / "w.py"
    f.write_text(textwrap.dedent("""
        import time
        from urcell import arm, keep_going as K
        class Ctl:
            up = True
            def isConnected(self): return self.up
        class A:
            name, host, _ctl = 'left', 'h', Ctl()
        a = A(); arm.CONTROLLED.add(a)
        K.halt = lambda host: 'Stopped'
        K.watch_links()
        time.sleep(0.3); a._ctl.up = False; time.sleep(5)
    """))
    p = subprocess.Popen([sys.executable, str(f)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.wait(20) == K.BROKE and "link broke; Stopped" in p.stdout.read()


def test_a_finished_run_is_finished_even_if_python_crashes_on_the_way_out(run):
    code, stops, log = run("print('~end 0', flush=True); os._exit(139)")
    assert code == 0 and stops == 0 and "try 1" not in log and "~end" not in log


def test_a_real_worker_ends_cleanly(tmp_path):
    f = tmp_path / "w.py"
    f.write_text("from urcell import keep_going as K\nK.watch_links()\nprint('built')\nK.finish(0)\n")
    stops = []
    assert K.run([sys.executable, str(f)], ["h"], log=tmp_path / "l" / "l.log", stop=stops.append, check=lambda h: None) == 0
    assert not stops and "Fatal" not in (tmp_path / "l" / "l.log").read_text()


@pytest.mark.parametrize("state, starts", [("done", False), ("fresh", True)])
def test_only_a_build_that_had_not_begun_starts_from_the_beginning_again(monkeypatch, tmp_path, state, starts):
    """Through the real command, up to its first look at the table."""
    from types import SimpleNamespace
    from urcell import build, calibration, manip_cli, routine
    from urcell.arm import ArmError
    from urcell.config import REPO_ROOT, load_config
    monkeypatch.setenv(K.WORKER, "1")
    monkeypatch.setenv(K.AGAIN, "1")
    monkeypatch.setattr(K, "watch_links", lambda: None)
    monkeypatch.setattr(manip_cli, "_others_parked", lambda *a: None)

    def reached(*a, **k):
        raise ArmError("went on to the arm")
    monkeypatch.setattr(manip_cli, "open_arm", reached)
    design = REPO_ROOT / "designs" / "pyramid.yaml"
    f = tmp_path / "build.json"
    monkeypatch.setattr(build.Notes.__init__, "__defaults__", (f,))
    n = build.Notes("left", calibration.Calibration.load("left"), build.load_design(design))
    n.begin()
    if state == "done":
        n.forget()
    a = SimpleNamespace(design=str(design), arm="left", done=None, look=True, plan_only=False, bricks=99, speed=1.0, yes=True)
    with pytest.raises(ArmError, match="went on to the arm" if starts else "nothing to go on with"):
        manip_cli.cmd_build(load_config(), a, False)


def test_after_giving_up_on_a_brick_it_starts_once_more_from_the_notes(run):
    """K.AGAIN is what keeps it from ever building a second model over the first when the notes are gone."""
    code, stops, log = run("""
        print('tries', 'anew' if '%s' in os.environ else 'kept', flush=True)
        if n == 1: os._exit(75)
        sys.exit(3)
    """ % K.ANEW)
    assert code == K.GAVE_UP and "try 1 again" in log and "try 2 again" in log and "try 3" not in log
    assert log.count("HANDS OFF") == 1 and log.index("HANDS OFF") < log.index("by hand")          # never told to reach in before a start
    assert [x.split()[-1] for x in log.splitlines() if " tries " in x] == ["kept", "anew", "kept"]


def test_no_second_start_with_an_arm_that_is_not_well(run):
    code, stops, log = run("sys.exit(3)", check=lambda h: "its safety status is PROTECTIVE_STOP")
    assert code == 1 and "not trying again" in log and "try 1" not in log
