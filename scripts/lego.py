"""Build a LEGO design with both arms, start to finish, with one command:

    python scripts/lego.py build [--design designs/house.yaml] [--on 1-19]     everything: check, start up, look, build, final check
    python scripts/lego.py resume [--design ...]                               go on after a stop, from its own notes (under 2 hours old)
    python scripts/lego.py check [--design ...] [--on 1-19]                    is everything ready? moves nothing
    python scripts/lego.py status                                              how far it got, and why it stopped; moves nothing
    python scripts/lego.py learned [--design ...]                              what earlier builds taught, and whether this is proven; moves nothing
    python scripts/lego.py note "what you saw" [--touched]                     keep it with the last build; --touched if somebody helped by hand
    python scripts/lego.py rest                                                both arms from home down to their resting pose

`build` asks once, then goes through these steps and stops at the first that isn't right, before any brick is touched:
readiness, grippers, resting pose to home, readiness again, the plan on paper, a close look at every loose brick. See docs/recipe-house.md."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
LOG, NOTES = ROOT / "logs" / "build.log", ROOT / "calibration" / "build_two.json"
LEARNED = ROOT / "experience" / "builds.json"
INIT = re.compile(r"python -m urcell gripper (left|right) init")
HELP = [                                                  # what the log says -> what to do; every one of these has happened
    ("PLEASE HELP", "both arms are home and stay there. Do what it asks, hands off again, then: lego.py resume"),
    ("PROTECTIVE_STOP", "an arm stopped itself. Read the pendant's Log tab, clear the cause, then: python -m urcell unlock ARM"),
    ("EMERGENCY", "an e-stop is pressed. Release it, power the arm on at the pendant, start again with --on"),
    ("remote control", "a pendant is in Local: switch it to Remote"),
    ("loose bricks found close up", "the wrist camera missed bricks: look at logs/looks, at lamps shining on them, and whether that camera was knocked"),
    ("the plate is", "camera, table or plate have moved: don't build, recalibrate"),
    ("nobody wrote down", "take the brick out of the jaws, then start again with --on"),
    ("needs", "too few loose bricks in reach: lay more on that arm's side, then start again"),
    ("wrong in general", "many repairs, so one common cause: calibration, a leaning model or a loose plate. Don't just start again"),
    ("nothing to go on with", "the notes are for another design or calibration, or gone. Use build with --on for the bricks that are on"),
    ("Both arms are home", "put that one brick right by hand (or take it off and lay it with the loose ones), then: build --on with those that are on"),
]


def urcell(*args, **env) -> int:
    return subprocess.run([sys.executable, *args], cwd=ROOT, env={**os.environ, **env}).returncode


def step(text: str) -> None:
    print(f"\n=== {text}", flush=True)


def spans(done) -> str:
    """[0, 1, 2, 5] -> 1-3,6"""
    out = []
    for k in sorted(done):
        if out and out[-1][1] == k:
            out[-1][1] = k + 1
        else:
            out.append([k + 1, k + 1])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def notes() -> dict | None:
    try:
        return json.loads(NOTES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def advice(lines: list[str]) -> str | None:
    """What to do about the last error in these lines of the log."""
    for line in reversed(lines):
        if "MATCHES THE DESIGN" in line:                   # an error before that was put right
            return None
        if re.search(r"error: |not going on|not trying again", line):
            return next((how for sign, how in HELP if sign in line), "a new one: read the log above it, and what you saw at the table")
    return None


def last_run() -> list[str]:
    try:
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    starts = [i for i, x in enumerate(lines) if x.endswith("==== start")]
    return lines[starts[-1]:] if starts else lines


def status() -> int:
    lines, d = last_run(), notes()
    print("\n".join(lines[-12:]) or "no build has been logged here")
    if d is None:
        print("\nNo unfinished build is written down.")
    else:
        print(f"\nUnfinished build, noted {(time.time() - d['time']) / 60:.0f} min ago. Bricks on, if nobody touched them: --on {spans(d['done']) or '(none)'}")
        for n, a in d["arms"].items():
            if a["hand"]:
                print(f"The {n} arm was busy with brick {a['hand'][2] + 1} ({a['hand'][0]}).")
    if how := advice(lines):
        print(f"What to do: {how}")
    return 0


def learned(design: str) -> None:
    from urcell import experience
    step("what earlier builds taught")
    print("\n".join(f"  {x}" for x in experience.lessons(experience.learn(LOG, LEARNED), design, experience.code(design))))


def ready(design: str, on: str) -> bool:
    """Everything up to both arms at home and nothing left to fix. Starts grippers and leaves the resting pose by itself."""
    import morning
    step("is everything ready?")
    todo = morning.look(design, on)
    grippers = [m[1] for t in todo if (m := INIT.search(t))]
    others = [t for t in todo if not INIT.search(t) and not t.startswith("lay ")]           # resting arms hide bricks
    if others:
        print("\nTo do first:\n" + "\n".join(f"  {i}. {t}" for i, t in enumerate(others, 1)))
        return False
    for n in grippers:
        step(f"starting the {n} gripper")
        if urcell("-m", "urcell", "gripper", n, "init", "-y"):
            return False
    if resting():
        step("both arms up to home")
        if urcell("scripts/park.py", "home"):
            return False
    elif not todo:
        return True
    step("is everything ready now?")
    if todo := morning.look(design, on):
        print("\nTo do first:\n" + "\n".join(f"  {i}. {t}" for i, t in enumerate(todo, 1)))
    return not todo


def resting() -> bool:
    import numpy as np
    from urcell.arm import open_arm
    from urcell.poses import REAL_FILE, PoseStore
    poses = PoseStore(REAL_FILE)
    for n in ("left", "right"):
        with open_arm(n, sim=False) as arm:
            if np.abs(arm.joints() - poses.get(n, "box")).max() > 0.03:
                return False
    return True


def agreed(what: str, yes: bool) -> bool:
    return yes or input(f"{what} If a brick won't go on, they go home and start again by themselves once, 10 s later.\nNobody's hands on the table or at the jaws, somebody at the e-stop? [y/N] ").strip().lower() in ("y", "yes")


def build(a) -> int:
    from urcell.build_two import load_shared, numbers
    done, todo = numbers(a.on), len(load_shared(a.design)[0])
    if (d := notes()) and d["done"] and not a.on:         # never a second model on top of the first
        print(f"An unfinished build is written down, with bricks {spans(d['done'])} on. Use `resume`, or say what is on with --on. "
              f"If the plate is empty now, delete {NOTES.relative_to(ROOT)} first.")
        return 1
    learned(a.design)
    if not agreed(f"Both arms will build {a.design} at speed {a.speed:g}: {todo - len(done)} bricks" + (f", with {a.on} already on." if done else " on an EMPTY plate."), a.yes):
        return 1
    if not ready(a.design, a.on):
        return 1
    run = ["-m", "urcell.build_two", a.design, "--look", "--speed", str(a.speed), "-y", *(["--on", a.on] if done else [])]
    step("the plan, on paper")
    if urcell(*run, "--plan-only"):
        return 1
    step("a close look at every loose brick; nothing is touched")
    if urcell(*run, "--looks-only", "1"):
        print("\nNot every brick was seen, so nothing was touched. The pictures are in logs/looks.")
        return 1
    step("building")
    return end(urcell(*run))


def end(code: int) -> int:
    from urcell import experience
    try:
        experience.learn(LOG, LEARNED)
    except (OSError, ValueError, KeyError) as e:          # the build counts, not the book-keeping
        print(f"couldn't write down what this build taught: {e}")
    if code:
        step("it stopped")
        status()
    else:
        step("done. Look at the model from the side; the cameras can't see a gap there. `rest` puts the arms down")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "resume", "check", "status", "learned", "note", "rest"])
    ap.add_argument("text", nargs="?", default="", help="for note")
    ap.add_argument("--design", default="designs/house.yaml")
    ap.add_argument("--on", default="", metavar="1-19")
    ap.add_argument("--speed", type=float, help="rad/s; left out: the one at which whole builds went best so far, 0.5 if there are none; arms.yaml allows up to 1.0")
    ap.add_argument("--touched", action="store_true", help="for note: somebody helped by hand, so that build proves nothing")
    ap.add_argument("-y", "--yes", action="store_true", help="the question was answered already")
    a = ap.parse_args(argv)
    from urcell import experience
    if a.speed is None:
        a.speed = experience.best_speed(experience.load(LEARNED), a.design) or 0.5
    if a.what == "status":
        return status()
    if a.what == "learned":
        learned(a.design)
        return 0
    if a.what == "note":
        if not a.text:
            ap.error('note needs a text: lego.py note "what you saw"')
        experience.learn(LOG, LEARNED)
        b = experience.note(a.text, a.touched, LEARNED)
        print(f"kept with the build of {b['start'].replace('T', ' ')}" if b else "no build is written down yet")
        return 0 if b else 1
    if a.what == "check":
        import morning
        if morning.main(["--design", a.design, "--on", a.on]):
            return 1
        step("can the arms reach them all? (on paper, nothing moves)")       # counting them is not enough: two were out of reach, 2026-12-28
        return urcell("-m", "urcell.build_two", a.design, "--look", "--plan-only", "-y", *(["--on", a.on] if a.on else []))
    if a.what == "build":
        return build(a)
    if a.what == "rest":
        return urcell("scripts/park.py", "box") if agreed("Both arms will go down to their resting pose.", a.yes) else 1
    if not (d := notes()):
        print("Nothing to go on with. Use build, with --on for the bricks that are on the plate.")
        return 1
    if time.time() - d["time"] > 7200:
        print(f"The notes are too old to trust. If these are still on: build --on {spans(d['done'])}")
        return 1
    if not agreed("Both arms will go on with the build.", a.yes):
        return 1
    from urcell.keep_going import AGAIN, ANEW             # with these it goes on from notes of this very design, or refuses
    return end(urcell("-m", "urcell.build_two", a.design, "--speed", str(a.speed), "-y", **{AGAIN: "1", ANEW: "1"}))


if __name__ == "__main__":
    sys.exit(main())
