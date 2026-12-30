"""Run a command that drives an arm in a process of its own, and carry on after its link to the arm breaks.

ur_rtde's command link sometimes drops (seen 2026-12-23, about once in a few minutes, cause not known yet). It then hangs or
crashes the whole Python process, which nothing inside that process can repair. So:
  the worker   does the work, writes down every step (urcell.build.Notes), and has a thread that watches the link: when it
               breaks, it stops the arm through the dashboard, a separate connection, and ends the process
  the keeper   shows and logs what the worker says; when the worker broke, crashed or hung, makes sure the arm is stopped
               and healthy, then starts it again. After giving up on a brick (both arms home by themselves) it starts once more: that
               brick is looked at first and has its tries again. Ordinary errors, a protective or emergency stop, and Ctrl-C end the run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .config import REPO_ROOT

LOG = REPO_ROOT / "logs" / "build.log"
WORKER, AGAIN = "URCELL_WORKER", "URCELL_AGAIN"      # environment: this is the worker; it was started again
ANEW = "URCELL_ANEW"         # and that after giving up on a brick
BROKE = 75                   # the worker's exit code when the link broke
GAVE_UP = 3                  # a brick wouldn't go on; both arms went home by themselves, nothing is wrong with them
FINAL = (0, 1, 2, GAVE_UP, 130)       # done, an error with an explanation, bad arguments, that, interrupted
SECOND = 1                   # so many times it starts afresh by itself after that
BEAT = "~beat"
END = "~end "                # and the exit code: the work is over, whatever happens while Python shuts down
SILENT = 8.0                 # s without a beat: it hangs
STARTING = 40.0              # s for the first one
RESTARTS = 8


def is_worker() -> bool:
    return WORKER in os.environ


def started_again() -> bool:
    return AGAIN in os.environ


def tries_anew() -> bool:
    return ANEW in os.environ


def finish(code: int) -> None:
    """In the worker: end now. Python's own way out crashes on the thread that waits for the keeper (2026-12-23: the keeper
    took that for a broken run and started a finished build again)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(1, f"{END}{code}\n".encode())
    os._exit(code)


def halt(host: str) -> str:
    """Stop whatever program the controller runs. A connection of its own, so it works when the others don't."""
    from .dashboard import Dashboard, DashboardError
    try:
        with Dashboard(host) as d:
            return d.stop()
    except (DashboardError, OSError) as e:
        return f"couldn't confirm the stop: {e}"


def watch_links() -> None:
    """In the worker: end it, arm stopped, as soon as a command link breaks or the keeper is gone."""
    import scipy.optimize  # noqa: F401  before keeper() waits on the input: on Windows it never finishes loading after that (2026-12-30)
    from .arm import CONTROLLED

    def out(text: str) -> None:
        os.write(1, (text + "\n").encode())

    def links() -> None:
        beat = 0.0
        while True:
            for a in list(CONTROLLED):
                ctl = a._ctl
                if ctl is not None and a in CONTROLLED and not ctl.isConnected():
                    others = [threading.Thread(target=halt, args=(o.host,), daemon=True) for o in list(CONTROLLED) if o is not a]
                    for t in others:                      # at the same time: none may go on without this one
                        t.start()
                    out(f"{a.name}: the command link broke; {halt(a.host)}")
                    for t in others:
                        t.join(3)
                    os._exit(BROKE)
            if time.monotonic() - beat > 0.5:
                beat = time.monotonic()
                out(BEAT)
            time.sleep(0.01)

    def keeper() -> None:
        while sys.stdin.buffer.read(1):
            pass
        for a in list(CONTROLLED):
            halt(a.host)
        os._exit(130)
    for f in (links, keeper):
        threading.Thread(target=f, daemon=True).start()


def healthy(host: str) -> str | None:
    """None if the arm may go on, else why not."""
    from .dashboard import Dashboard, DashboardError
    for _ in range(5):
        try:
            with Dashboard(host) as d:
                safety, mode, remote = d.safety_status(), d.robot_mode(), d.is_remote_control()
            if safety not in ("NORMAL", "REDUCED"):
                return f"its safety status is {safety}"
            if mode != "RUNNING":
                return f"its mode is {mode}"
            return "it isn't in remote control" if remote is False else None
        except (DashboardError, OSError) as e:
            why = str(e)
            time.sleep(1.0)
    return why


def run(command: list[str], hosts: list[str], log: Path = LOG, stop=halt, check=healthy, silent: float = SILENT,
        starting: float = STARTING, pause: float = 1.0, warn: float = 10.0) -> int:
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        def say(text: str) -> None:
            line = f"{time.strftime('%H:%M:%S')}  {text[:220]}"
            print(line, flush=True)
            f.write(line + "\n")
            f.flush()
        say("=" * 20 + " start")
        env = {**os.environ, WORKER: "1", "PYTHONUNBUFFERED": "1"}
        second = 0
        for n in range(RESTARTS + 1):
            code = _once(command, env, say, silent, starting)
            env.pop(ANEW, None)
            if code == GAVE_UP and second < SECOND:
                bad = [w for w in (check(h) for h in hosts) if w]
                if bad:
                    say(f"not trying again: {bad[0]}")
                    return 1
                second += 1
                say(f"HANDS OFF THE TABLE: both arms are home and well, and start again by themselves in {warn:.0f} s, this once. Ctrl-C stops that")
                env[AGAIN] = env[ANEW] = "1"               # from the notes, never a new build; with new tries
                time.sleep(warn)
                continue
            if code in FINAL:
                if code == GAVE_UP:
                    say("it doesn't start again by itself now. Put that brick right by hand and give the same command without --look and --on: "
                        "it looks at it first")
                    say("if you moved other bricks too: with --look, and --on with the numbers of those that are on")
                say({0: "finished", 130: "stopped"}.get(code, "ended with the error above"))
                return code
            for h in hosts:
                stop(h)
            say(f"the program {'hung' if code is None else 'lost its link' if code == BROKE else f'crashed ({code})'}; {'the arm is' if len(hosts) == 1 else 'both arms are'} stopped")
            for h in hosts:
                why = check(h)
                if why:
                    say(f"not going on: {why}")
                    return 1
            if n == RESTARTS:
                say(f"that was {RESTARTS + 1} times; giving up")
                return 1
            say(f"going on from the last step (restart {n + 1} of at most {RESTARTS})")
            env[AGAIN] = "1"
            time.sleep(pause)
    return 1


def _once(command: list[str], env: dict, say, silent: float, starting: float) -> int | None:
    """The worker's exit code; None if it hung and was ended."""
    p = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding="utf-8", errors="replace", bufsize=1)
    news, end = [time.monotonic() + starting - silent], []

    def read() -> None:
        for line in p.stdout:
            line = line.rstrip()
            if line == BEAT:
                news[0] = max(news[0], time.monotonic())
            elif line.startswith(END):
                end.append(int(line[len(END):]))
            elif line:
                say(line)
    t = threading.Thread(target=read, daemon=True)
    t.start()
    try:
        while p.poll() is None:
            if time.monotonic() - news[0] > silent:
                p.kill()
                p.wait()
                t.join(2)
                return end[0] if end else None
            time.sleep(0.05)
        t.join(2)
        return end[0] if end else p.returncode
    finally:                                              # Ctrl-C and the like: the worker sees its stdin close
        if p.poll() is None:
            p.stdin.close()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
