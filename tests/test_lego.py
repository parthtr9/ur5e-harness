"""scripts/lego.py: the one command around the two-arm build. No arm is contacted."""
import importlib.util
import json
import time

import pytest

from urcell.config import REPO_ROOT


@pytest.fixture
def L(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("lego", REPO_ROOT / "scripts" / "lego.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "NOTES", tmp_path / "n.json")
    monkeypatch.setattr(m, "LOG", tmp_path / "l.log")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "LEARNED", tmp_path / "b.json")
    m.ran = []
    monkeypatch.setattr(m, "urcell", lambda *a, **env: m.ran.append(a) or m.env.append(env) or 0)
    m.env = []
    monkeypatch.setattr(m, "ready", lambda *a: True)
    return m


DESIGN = str(REPO_ROOT / "designs" / "house.yaml")


def test_brick_lists_come_back_as_they_went_in(L):
    from urcell.build_two import numbers
    assert L.spans([0, 1, 2, 5]) == "1-3,6" and L.spans([]) == ""
    assert numbers(L.spans(range(19))) == set(range(19))


def test_plan_and_look_come_before_the_first_brick(L):
    assert L.main(["build", "--design", DESIGN, "-y"]) == 0
    assert ["--plan-only" in r for r in L.ran] == [True, False, False] and "--looks-only" in L.ran[1] and "--looks-only" not in L.ran[2]
    assert all("--on" not in r for r in L.ran)


@pytest.mark.parametrize("bad", [0, 1])
def test_nothing_is_built_after_a_step_that_failed(L, monkeypatch, bad):
    monkeypatch.setattr(L, "urcell", lambda *a: L.ran.append(a) or int(len(L.ran) == bad + 1))
    assert L.main(["build", "--design", DESIGN, "-y"]) == 1 and len(L.ran) == bad + 1


def test_nothing_moves_if_it_is_not_ready_or_nobody_agrees(L, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda q: "")
    assert L.main(["build", "--design", DESIGN]) == 1 and L.main(["rest"]) == 1 and not L.ran
    monkeypatch.setattr(L, "ready", lambda *a: False)
    assert L.main(["build", "--design", DESIGN, "-y"]) == 1 and not L.ran


def test_no_second_model_on_top_of_an_unfinished_one(L, capsys):
    L.NOTES.write_text(json.dumps(dict(time=time.time(), done=[0, 1, 2], arms={})))
    assert L.main(["build", "--design", DESIGN, "-y"]) == 1 and not L.ran and "1-3" in capsys.readouterr().out
    assert L.main(["resume", "--design", DESIGN, "-y"]) == 0 and len(L.ran) == 1 and "--look" not in L.ran[0]
    assert "URCELL_AGAIN" in L.env[0]                    # never a new model if the notes don't fit


def test_old_notes_are_not_gone_on_from(L, capsys):
    L.NOTES.write_text(json.dumps(dict(time=time.time() - 9000, done=[0, 1], arms={})))
    assert L.main(["resume", "-y"]) == 1 and not L.ran and "--on 1-2" in capsys.readouterr().out


def test_a_stop_says_what_to_do(L, capsys):
    L.LOG.write_text("1  ==================== start\n2  error: right: safety mode is PROTECTIVE_STOP. Clear the cause\n3  ended with the error above\n")
    assert L.main(["status"]) == 0 and "Log tab" in capsys.readouterr().out


@pytest.mark.parametrize("todo, goes", [(["lay 2 more red 2x4 on the left arm's side (or an arm hides them)"], True), (["switch the left pendant to Remote"], False),
                                        (["python -m urcell gripper left init   (the jaws move)"], True)])
def test_what_it_may_put_right_by_itself_before_a_build(L, monkeypatch, todo, goes):
    """Resting arms hide bricks: that is only judged once they are up. Anything a person has to do stops it before a motion."""
    import sys
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("lego2", REPO_ROOT / "scripts" / "lego.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    looks, ran = iter([todo, []]), []
    monkeypatch.setitem(sys.modules, "morning", SimpleNamespace(look=lambda *a: next(looks)))
    monkeypatch.setattr(m, "urcell", lambda *a: ran.append(a) or 0)
    monkeypatch.setattr(m, "resting", lambda: True)
    assert m.ready("x", "") == goes and bool(ran) == goes


def test_it_reads_what_was_learned_before_and_writes_after(L, monkeypatch, capsys):
    from urcell import experience
    monkeypatch.setattr(L, "LEARNED", L.ROOT / "e" / "b.json")
    b = dict(design="house", speed=0.8, code="x", start_on=0, on=30, of=30, asked=0, again=0, matches=True, tries=[], by_hand=0,
             start="2026-12-28T10:00:00", end="2026-12-28T10:30:00")
    experience.save([b], L.LEARNED)
    assert L.main(["build", "--design", DESIGN, "-y"]) == 0 and "not verified yet: 1 whole" in capsys.readouterr().out
    assert all(r[r.index("--speed") + 1] == "0.8" for r in L.ran)
    assert L.main(["note", "brick 3 was crooked", "--touched"]) == 0 and experience.load(L.LEARNED)[0]["touched"]
    L.ran.clear()
    assert L.main(["build", "--design", DESIGN, "-y", "--speed", "0.3"]) == 0 and L.ran[0][L.ran[0].index("--speed") + 1] == "0.3"
