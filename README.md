# Claude on two UR5e arms

A person says what they want in chat ("build the pyramid with both arms"). Claude works out the
next step, writes or changes the code for it, rehearses it on the computer, asks for a go, runs it on two real
UR5e arms, reads the result, and decides what to do next.

On the evening of 23 December 2026 this went from two uncalibrated arms to both arms building a six-brick LEGO
pyramid together, in about five and a half hours. No arm motion was taught or demonstrated for the tasks. The basic
`urcell` layer (connection, speed caps, table clearance, saved poses) existed before that evening; the rest was written during it.

**What "the harness" is.** There is no separate planner program. It is three things together:

1. **Claude Code**, an AI coding agent with a shell, running on the laptop wired to the robots.
2. **`urcell`**, the Python package in this repo: calibration, vision, motion, force control and safety checks,
   behind one command line.
3. **Working rules** for Claude: rehearse first, ask before moving, trust measurements. They are in [CLAUDE.md](CLAUDE.md).

## The loop

```mermaid
flowchart TD
    P["Person: goal, corrections, 'go'"] --> C["Claude: decide the next step"]
    C --> W["Write or fix code, run the tests"]
    W --> R["Rehearse: --plan-only with live cameras,<br/>or the whole build with stand-in robots"]
    R -->|problem| C
    R -->|clean| A["Ask the person for a go"]
    A --> X["Run one urcell command on the arms"]
    X --> S["urcell by itself: look, plan paths, grip,<br/>feel for the studs, press, check height"]
    S --> L["Result: log, forces, heights, pictures"]
    L -->|worked or stopped| C
```

The work is split by speed. **Claude decides between runs**, over seconds to minutes. **`urcell` decides during a run**:
Claude is not in the loop while an arm moves, and every stop, retry and force limit is ordinary code.

| Who | What they did on 23 December |
|---|---|
| **Claude** | Chose the order of work. Wrote the calibration, picking, handover, collision and building code. Suggested the pyramid. Chose brick positions. Read pictures and logs after each run, found causes and fixed them. |
| **`urcell`** | Found bricks and studs, planned paths, kept the arms apart, controlled the force, checked each brick, saved progress and resumed after a broken connection. |
| **Person** | Set goals. Said go before new kinds of motion. Held the e-stop. Placed and moved bricks. Switched pendants to Remote, fixed cables, tightened the cameras. Pointed out jerky or wasteful motion. |

Two examples of the loop closing:

- **Loose cameras.** Predicted stud positions were 2 to 5 mm off at some wrist angles. Claude noticed that the
  gripper, which should be fixed in the wrist camera's view, moved by up to 6 pixels, and concluded that the camera was
  loose. The person tightened it, Claude recalibrated, and the shift dropped below 1 pixel.
- **A failure the rehearsal missed.** The first two-arm run stopped after 5 seconds because the real arm was a few
  millimetres off the model. Claude gave the stand-in arms the same error, saw the rehearsal fail the same way,
  fixed the code, and rehearsed again.

## Results, 23 December 2026

All on the real arms. Times are from the run logs.

| Task | Result |
|---|---|
| Self-calibration, left | 34 pictures, no hand guiding; points on the table within 1.3 mm (95%) |
| Self-calibration, right | within 2.1 mm (95%); the two arms agreed within 1.6 mm |
| Pick up a 192 mm brick | worked with each arm |
| Collision guard | two arms approaching at 0.08 rad/s came to rest 15.6 cm apart (set to stop at 15; simulation said 15.3) |
| Handover, right to left | worked; then twice in a row at 1.0 rad/s, about 75 s each |
| Handover, left to right | **failed** the one time it was tried: the brick was crooked in the hand and fell |
| Pyramid, left arm alone | built over several interrupted runs, then in one run: 6 of 6 bricks in 156 s |
| Pyramid, both arms at 0.5 rad/s | 6 of 6 bricks in 166 s, each within 0.2 mm of fully on, no collision |
| Pyramid, both arms at 1.0 rad/s | **stopped at brick 4** with 3 on: the brick had not caught the studs and was pushed aside |

The two-arm pyramid was tried five times and finished once. The other four stopped by themselves:

| Try | Bricks on | Why it stopped |
|---|---|---|
| 1 | 0 | a camera pose was just below the table clearance |
| 2 | 5 | the left arm's force sensor offset looked like a collision |
| 3 | 0 | a lamp reflection hid the end of a brick |
| 4 | **6** | finished |
| 5 (full speed) | 3 | brick 4 was not on its studs when the hand let go |

Each cause was changed in the code before the next try. The fix for try 5 has only been rehearsed.

**Added early on 24 December, rehearsed only:** designs with several colours, turned bricks and 2x2s, and loose bricks lying at any
angle. A mixed 10-brick design finished in rehearsal, using brick positions from a photo of the real table.

## Try it without a robot

This needs no arms, cameras or simulator.

```powershell
# Windows
uv venv --python 3.12 .venv
uv pip install -e ".[dev,vision]"
.venv\Scripts\python -m pytest
.venv\Scripts\python tests\rehearse_two.py
```

```bash
# Linux
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,vision]'
.venv/bin/python -m pytest
.venv/bin/python tests/rehearse_two.py
```

`rehearse_two.py` runs the real two-arm build program, planner and collision guard. Only the robots, grippers
and cameras are stand-ins. It ends with a `RESULT` line: bricks on, smallest gap between the arms, most force.

- `--breaks 20,45` cuts the connection at those seconds, to exercise recovery.
- `--error 0.4,-0.3` sets how far off the camera is, in mm.
- `--design FILE --spots ... --colours ...` tries another design and layout.

Expect 227 passed and 16 skipped: 10 tests need the URSim simulator, and 6 need calibration pictures that are not in this
repo. `rehearse_two.py` takes a bit over a minute and should end with `bricks on 6, all in True`.

## Run it on real arms

The hardware used: two UR5e, a DH PGEA-50-26 gripper on each, a RealSense D405 on each wrist, a D455 above the table.

> **The serials, IPs and device ids in this repo are made up. The calibration, poses and collision map are from the original cell.**
> With another cell they are wrong and unsafe. Replace all of them first. An arm whose serial number doesn't match
> `arms.yaml` is refused.

1. Fill in `arms.yaml`. Set `OVERHEAD` in `urcell/manip_cli.py` to your overhead camera's serial.
2. Teach `home` and `cal_start` for each arm, and measure what stands around the arms for `calibration/scene.json`.
   The keep-out zones in `urcell/autocal.py` are also written for the original table.
3. `ur check left right`, then `ur calibrate`. Use `ur calibrate --check` later to see if it still holds.
4. Locate the baseplate for `calibration/plate.json`. **There is no command for this yet**; Claude did it with a one-off script.
5. Start Claude Code in this folder. It reads [CLAUDE.md](CLAUDE.md). Tell it what you want.

The commands Claude used most, which also work by hand:

```powershell
.\ur handover --plan-only                                   # find and plan, no motion
.\ur handover --speed 0.2                                   # right gives the brick to left
.\ur build designs/pyramid.yaml --plan-only                 # one arm
.venv\Scripts\python -m urcell.build_two --look --speed 0.5  # both arms
Get-Content logs\build.log -Wait -Tail 30                   # watch a build live
```

Everything else is in [docs/cli.md](docs/cli.md).

## Safety

**The pendant e-stop is the stop.** What the software adds:

| Limit | Value |
|---|---|
| Joint speed cap | 1.0 rad/s; a faster request is refused |
| Straight-line speed cap | 0.25 m/s |
| Planned path to the other arm or the camera pole | at least 5 cm |
| Live stop, counting braking distance | 3 cm |
| Feeling for the studs / pushing on / pressing the top | 15 N / 20 N / 40 N |
| Stop and back off while pressing | over 60 N down or 25 N sideways |

Know these before standing near it:

- **It does not detect people, cables or loose objects.** Early on, Claude held the arm whenever it saw a person near
  it. The operator, who had to stand there with the e-stop, told it to stop doing that.
- **Go-aheads are given in chat.** Claude ran the commands with `-y`, which skips the program's own question. Nothing in
  the code forces Claude to ask; that is a working rule, plus Claude Code's own command permissions.
- **A build can start moving again by itself** a few seconds after a broken connection, up to 8 times. It does not
  after an emergency or protective stop.

## Known gaps

- **Little repetition.** Most results above are one or two runs. There are no reliability figures.
- **It can't pick up a misplaced brick.** It can detect one, press again, or stop.
- **Building from a picture is not done.** The aim is to send a photo and get the model. Today a design is a YAML file, and
  neither the photo step nor a multi-colour build has run on the arms.
- **The connection still drops at times.** Reading at 125 Hz instead of 500 fixed one cause. The command
  link has dropped for reasons not found; builds stop and resume instead.
- **Lamp reflections** were the most common vision problem. White bricks are not reliable on light wood.
- **The jaws open 26 mm**, so bricks are gripped across two studs and need finger room on both sides.

## What is where

```
CLAUDE.md             working rules for Claude
arms.yaml             each arm: address, serial, speed caps, cameras (example values)
designs/              what to build, brick by brick
urcell/routine.py     the standard calibration            autocal.py, calibration.py, touch.py
urcell/vision.py      find the long brick                 studs.py: baseplate studs and small bricks
urcell/pick.py        pick                                handover.py: arm to arm
urcell/build.py       one arm builds                      build_two.py: both arms, taking turns
urcell/collision.py   the map and guard that keep the arms apart
urcell/keep_going.py  stop and resume when the connection breaks
tests/                unit tests, and rehearse_two.py
calibration/          the original cell's calibration, as a working example
```
