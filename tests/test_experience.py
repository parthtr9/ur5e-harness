"""urcell/experience.py: what earlier builds taught. No arm is contacted."""
import json

import pytest

from urcell import experience as e
from urcell.config import REPO_ROOT


def log(*parts, day="2026-12-28", speed="0.8", code="abc", what="build", t="10"):
    head = [f"{t}:00:00  ==================== start", f"{t}:00:01  run: {day} house speed {speed} code {code} {what}"]
    return "\n".join(head + [f"{t}:{i + 1:02d}:00  {p}" for i, p in enumerate(parts)]) + "\n"


ON8 = "BRICK 8 IS ON (right): top -0.1 mm, 30 s (press 29.7)"
HIGH8 = "right:   brick 8: the brick isn't fully on: its top is +1.4 mm off. Putting it right (2 of at most 3)"
END = ("30 of 30 bricks are on, 833 s", "THE MODEL MATCHES THE DESIGN", "finished")


def test_what_put_a_brick_right_is_told_from_what_did_not():
    b, = e.read(log(HIGH8, "right:   it lies on top of the studs: taking it off", HIGH8.replace("2 of", "3 of"),
                    "right:   it is in its place, 1.2 mm too high: pressing both ends", ON8, *END))
    assert [(t["brick"], t["did"], t["worked"]) for t in b["tries"]] == [(8, ["took it off and put it on again"], False), (8, ["pressed both ends"], True)]


def test_the_two_arms_are_not_mixed_up():
    b, = e.read(log(HIGH8, "left:   still 1.1 mm up: pressing both ends", "BRICK 28 IS ON (left): top", ON8, *END))
    assert {t["brick"]: t["did"] for t in b["tries"]} == {28: ["pressed both ends"], 8: ["tried again"]}


def test_a_start_that_goes_on_is_the_same_build_and_a_new_model_is_another():
    first = log("7 of 30 bricks are on, 5 s in all", "ended with the error above")
    b, = e.read(first + log("already on: 1, 2, 3, 4, 5, 6, 7", *END, t="11"))
    assert b["by_hand"] == 1 and b["on"] == 30 and e.whole(b) and not e.alone(b)
    assert len(e.read(first + log(*END, t="11"))) == 2
    assert e.read(first + log("already on: 1, 2, 3, 4, 5, 6, 7", *END, t="11", code="new"))[0]["code"] == "mixed"


def test_looking_only_is_no_build():
    assert e.read(log("EVERY BRICK WAS SEEN", what="looks")) == [] and e.read("22:09:45  ready\n") == []


def test_past_midnight():
    b, = e.read("23:50:00  ==================== start\n23:50:01  run: 2026-12-31 house speed 0.8 code a build\n00:20:00  " + END[0] + "\n00:20:00  " + END[1])
    assert e.minutes(b) == 30


@pytest.mark.parametrize("spoilt", [dict(asked=1), dict(by_hand=1), dict(touched=True), dict(start_on=3), dict(matches=False), dict(code="old")])
def test_verified_takes_two_whole_builds_without_help_by_this_program(spoilt):
    good, = e.read(log("HANDS OFF THE TABLE: both arms are home", "already on: 1, 2", *END))      # its own second start is no help
    assert e.proven([good, good], "designs/house.yaml", "abc").startswith("VERIFIED")
    assert e.proven([good, {**good, **spoilt}], "designs/house.yaml", "abc").startswith("not verified")


def test_the_best_speed_comes_from_whole_builds():
    fast, = e.read(log(*END, speed="1"))
    slow, = e.read(log(*END, speed="0.8"))
    slow["end"], part = slow["end"].replace("10:03", "10:02"), {**fast, "speed": 0.3, "start_on": 29}
    assert e.best_speed([fast, slow, part], "designs/house.yaml") == 0.8 and e.best_speed([part], "x") is None


def test_learning_twice_adds_nothing_and_keeps_what_people_said(tmp_path):
    f, l = tmp_path / "x" / "b.json", tmp_path / "l.log"
    l.write_text(log(HIGH8, ON8, *END), encoding="utf-8")
    e.learn(l, f)
    e.note("laid flat by hand", True, f)
    b, = e.learn(l, f)
    assert b["notes"] == ["laid flat by hand"] and b["touched"] and json.loads(f.read_text(encoding="utf-8")) == [b]
    l.write_text("", encoding="utf-8")                    # the log can go
    assert e.learn(l, f) == [b]


def test_fingerprint_sees_code_and_design_but_not_comments(tmp_path):
    (tmp_path / "urcell").mkdir()
    py, d = tmp_path / "urcell" / "a.py", tmp_path / "d.yaml"
    (tmp_path / "arms.yaml").write_text("a")
    py.write_text("x = 1\n"), d.write_text("b\n")
    was = e.code(d, tmp_path)
    py.write_text("x = 1  # one\n")
    assert e.code(d, tmp_path) == was
    py.write_text("x = 2\n")
    assert e.code(d, tmp_path) != was


def test_the_builder_still_says_what_is_looked_for():
    src = "".join((REPO_ROOT / "urcell" / f).read_text(encoding="utf-8") for f in ("build.py", "build_two.py", "keep_going.py"))
    for words in ("Putting it right (", "giving up on", "IS ON (", "bricks are on", "already on: ", "THE MODEL MATCHES", "HANDS OFF", "PLEASE HELP",
                  "going on from the last step", "pressing both ends", "taking it off", "taking another one instead", "taking one that was meant for later",
                  "found it on the table", "it lies on the plate", "away from the brick beside it", "isn't fully on", "the studs weren't found",
                  "get hold of it", "no brick where it was put", "touched something on the way down", "is unreachable", "no path"):
        assert words in src + "".join(p.read_text(encoding="utf-8") for p in (REPO_ROOT / "urcell").glob("*.py") if p.name != "experience.py"), words
    assert e.RUN.search(e.run_line("designs/house.yaml", 0.8)) and e.RUN.search(e.run_line("designs/house.yaml", 1.0, True))[5] == "looks"
