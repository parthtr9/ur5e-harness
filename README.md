# Claude on two UR5e arms

Two UR5e arms build a LEGO model from a design, starting with an empty baseplate and loose bricks on a table. They feel whether each brick is really on,
repair most of their own mistakes, and keep a record that the next build reads. Claude Code writes and improves the program, a person
approves every start, and nobody taught or demonstrated the motions.

**So far:** the same 30-brick house was built twice from an empty plate on 28 December 2026, 30 of 30 bricks both times. Neither
build was free of help: both needed a restart by hand, and in the second a person laid one fallen brick flat.
By this repo's own rule the design is therefore [not verified yet](#getting-better-from-build-to-build).

![The house: number is building order, L and R the arm](designs/house.png)

| | Build 1 | Build 2 |
|---|---|---|
| Speed cap | 0.8 rad/s | 1.0 rad/s |
| Bricks on | 30 of 30 | 30 of 30 |
| Time, stops included | 27.5 min | 32.6 min |
| Bricks that gave trouble | 4 | 6 |
| Restarts by hand | 1 | 2 |
| Bricks moved by hand | 0 | 1 |

One run at each speed, so this doesn't show that speed was the cause.

## How it works

1. **Design.** Claude reads the bricks off a picture into a small file. `urcell.design` checks that it can be built with the bricks on the
   table, picks the order and shares the work between the arms. A person agrees to any change from the picture.
2. **Rehearse.** The real build program runs against stand-in arms, grippers and cameras, with faults put in on purpose.
3. **Go.** A person clears the table, holds the e-stop and says go. One go covers the whole build.
4. **Build.** `urcell` looks, fetches, feels for the studs, presses, checks and repairs. Claude is not in the loop while an arm moves: every
   stop, retry and force limit is ordinary code.
5. **Learn.** The build is recorded. Claude reads the log, the person says what they saw, and the program is improved for next time.

## Feeling whether a brick is on

The cameras find the bricks. Whether one is really on is decided mostly by *proprioception*: what the arm knows about itself from its joint
positions, the force at its wrist and the width of its jaws. A camera above a stack can't see a 1 mm gap, and lamps mirror in the bricks.

| Question | What it feels | Limit |
|---|---|---|
| Have I found the studs? | Push lightly and slide in a small spiral until the brick drops | 15 N, at most 2.8 mm out, so never as far as the next stud |
| May I let go? | How far the brick has gone down since first contact | at least 0.6 mm onto the studs |
| Is it all the way on? | Press the top with closed fingertips and measure its height | 40 N; at most 0.6 mm too high |
| Is one end up? | The top is still high after pressing | press both ends, up to 1.3 mm high; above that it only lies on the studs |
| Did I touch something else? | Force on the way down or sideways | back off; stop at 60 N down or 25 N sideways while pressing |
| Do I hold a brick, and which way up? | Jaw width | 16 mm flat, about 12 mm on its side |

**A brick that resists is never pulled off.** Before taking a brick off, the arm lifts slowly and feels. If it holds with
more than 6 N, it is on its studs: the arm puts it back, lets go and leaves it, whatever the camera says. If it sits on the *wrong* studs and holds,
both arms go home and ask a person for help.

This rule was paid for twice. On 25 December the arm pulled four blue bricks out as one column, and on 28 December three brown ones, because the camera
was wrongly sure that a brick was out of place. In the two full builds since, seven bricks were taken off and all came away freely, with no column pulled out.
The 6 N stop itself has not had to act on the real arms yet; it is tested in rehearsal.

## Repairing its own mistakes

| What goes wrong | What it does | Seen on the real arms? |
|---|---|---|
| Studs not found | searches wider, then sets the brick down and grips it again | yes |
| Brick meets its neighbour's edge | backs off, comes down 1.6 mm or more away, slides over | yes |
| Brick not all the way on | presses both ends; if that fails, takes it off and tries again | yes |
| Gives up on a brick after 3 repairs | both arms go home, warn, and start again by themselves once, 10 s later | yes |
| Arms in each other's way | one makes way by a route clear of the other | waiting yes, the new route rehearsed only |
| Brick fallen on its side | one try, then a spare instead | rehearsed only |
| Something already found out | written down and not measured again, also after a restart | rehearsed only |
| Connection to an arm drops | stops both arms, goes on from its notes, at most 8 times | yes |

A person is asked last, and only when the arms can't solve it.

## Getting better from build to build

```mermaid
flowchart TD
    M["Read what earlier builds taught"] --> B["Build: place, feel, repair"]
    B --> R["Record: time, speed, troubles, what fixed them"]
    R --> N["Person adds what they saw"]
    N --> C["Claude finds the cause and improves the program"]
    C --> T["Tests, and a rehearsal with that fault"]
    T -->|fails| C
    T -->|passes| G["Person says go"]
    G --> M
```

There are three loops, one inside the other:

- **Each brick:** place, feel, repair, feel again. By itself, within limits.
- **Each build:** [`experience/builds.json`](experience/builds.json) records every trouble and what the arm did about it. Before the next build,
  the program shows which bricks gave trouble more than once and how often each remedy worked, and starts at the best speed so far. By itself.
- **Each version:** every new kind of fault goes into the rehearsal, then the program is changed until it copes. Claude does this, and a person
  approves what runs on the arms.

So the system improves itself *with a person in the loop*. It doesn't change its own motions, force limits or safety rules unattended.

**"Verified" has to be earned.** A design counts as verified after two whole builds from an empty plate with no restart by hand, no call for help and no
hand on a brick, all by the same program. Any change to the program, the arm settings or the design starts the count again.
`python scripts/lego.py learned` says where it stands.

### What comes from RAX

[RAX](https://github.com/robot-agent-exploration/rax) (Apache-2.0; [paper](https://arxiv.org/abs/2610.22496)) lets a coding agent explore a robot task by
hand, turn what worked into a program, and evaluate it. Three of its ideas are used here in our own code:

- memory that outlasts one run, where each lesson carries its evidence,
- "verified" only after two unattended successes, lost again when the program changes,
- its steps for a new task: try by hand, make it a program, prove it.

No RAX code is included, and RAX itself does not run here. This part was added after the two builds above. Their records were put in from the logs, and no real
build has used the memory yet. More in [docs/learning.md](docs/learning.md).

## Safety

**The pendant e-stop is the stop, with a person's hand on it.** What the software adds:

| Limit | Value |
|---|---|
| Joint speed cap | 1.0 rad/s; a faster request is refused |
| Straight-line speed cap | 0.25 m/s |
| Planned path to the other arm, the camera pole or the arm itself | checked before moving; 5 cm to the other arm and the pole |
| Live stop between the arms, braking distance included | 3 cm |
| Feeling for the studs / pushing on / pressing the top | 15 N / 20 N / 40 N |
| Lifting a brick off | gives up above 6 N |
| Wrong arm on a cable | refused: the serial number is checked on every connection |
| Moved camera, table or plate | an empty plate more than 4 mm or 0.8 degrees off stops the build before it starts |
| Repairs | 3 a brick; one per brick of the design in all, at least 15 |
| Protective or emergency stop | never cleared or restarted by itself |

Know these before standing near it:

- **It does not detect people, cables, tripods or loose objects.** Keep hands out until the program has ended.
- **It can start moving again by itself**: seconds after a broken connection (at most 8 times), and once 10 s after both arms went home and it printed `HANDS OFF THE TABLE`.
- **Go-aheads are given in chat.** Claude then runs the command with `-y`, which skips the program's own question. That Claude asks first is a
  working rule in [CLAUDE.md](CLAUDE.md) plus Claude Code's permissions, not something the code enforces.

## Try it without a robot

No arms, cameras or simulator needed.

```powershell
# Windows
uv venv --python 3.12 .venv
uv pip install -e ".[dev,vision]"
.venv\Scripts\python -m pytest
.venv\Scripts\python tests\rehearse_two.py
.venv\Scripts\python scripts\lego.py learned
```

```bash
# Linux
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,vision]'
.venv/bin/python -m pytest
.venv/bin/python tests/rehearse_two.py
.venv/bin/python scripts/lego.py learned
```

`rehearse_two.py` runs the real two-arm program, planner and collision guard on a small pyramid. Only the robots, grippers and cameras are stand-ins. It
ends with a `RESULT` line. `--trouble "2:miss,4:drop"` makes bricks go wrong on purpose; the top of the file lists the kinds.
Expect 387 tests passed and 16 skipped, which need the URSim simulator or calibration pictures. A rehearsal proves planning and repair logic, not real contact, light or grip.

## Run it on real arms

The hardware used: two UR5e, a DH PGEA-50-26 gripper on each, a RealSense D405 on each wrist, a D455 above the table, a 32 x 32 baseplate.

> **The serials, IPs and device ids in this repo are made up. The calibration, poses and collision map are from the original cell.**
> With another cell they are wrong and unsafe. Replace all of them first.

1. Fill in `arms.yaml`. Set `OVERHEAD` in `urcell/manip_cli.py` to your overhead camera's serial.
2. Teach `home`, `cal_start` and the resting pose `box` for each arm, and measure what stands around the arms for `calibration/scene.json`.
   The keep-out zones in `urcell/autocal.py` are also written for the original table.
3. `ur check left right`, then `ur calibrate`.
4. Locate the baseplate for `calibration/plate.json`. **There is no command for this yet**; Claude did it with a one-off script.
5. Start Claude Code in this folder and tell it what you want, or use the one command yourself:

```powershell
.venv\Scripts\python scripts\lego.py check      # is everything ready? moves nothing
.venv\Scripts\python scripts\lego.py build      # asks once, then plans, looks at every brick, builds, checks
.venv\Scripts\python scripts\lego.py status     # after a stop: how far, why, what to do
.venv\Scripts\python scripts\lego.py resume     # goes on from its own notes
.venv\Scripts\python scripts\lego.py learned    # what earlier builds taught
.venv\Scripts\python scripts\lego.py note "what you saw" --touched    # --touched: somebody helped by hand
```

The full manual is [docs/recipe-house.md](docs/recipe-house.md); all other commands are in [docs/cli.md](docs/cli.md).

## Known gaps

- **Little repetition.** Two full builds of one design. There are no reliability figures.
- **No full build without a restart by hand yet.** That is the next thing to show.
- **The final check sees only the top.** Bricks under others are felt when they are placed, not again at the end: in the house, 2 of 30 are checked last.
- **Reading a picture is Claude's job, not a program's.** Only 2x4 and 2x2 bricks, in six colours.
- **Bricks 8 and 28 gave trouble in both builds.** Why is not known.
- **The arms can still block each other at the start.** With some layouts close to the plate, both wait for the other during the first look, and the
  build ends before a brick is touched. Seen in rehearsal with a pyramid layout; not fixed.
- **The command link to an arm drops at times**, cause unknown. Builds stop and go on instead.

## What is where

```
CLAUDE.md               working rules for Claude
.claude/skills/         lego-build: the build procedure Claude follows
arms.yaml               each arm: address, serial, speed caps, cameras (example values)
designs/                what to build, brick by brick
experience/             what earlier builds taught
scripts/lego.py         the one command around a build        morning.py: is everything ready?   park.py: rest and home
urcell/build.py         one arm: look, grip, feel, press, repair
urcell/build_two.py     both arms, taking turns, and the final check
urcell/experience.py    the memory, and what counts as verified
urcell/design.py        can it be built, in which order, by which arm
urcell/stock.py         loose bricks from the overhead camera  onplate.py, studs.py, vision.py: seeing bricks and studs
urcell/collision.py     the map and guard that keep the arms apart
urcell/keep_going.py    stop and resume when the connection breaks
urcell/routine.py       the standard calibration               autocal.py, calibration.py, touch.py
urcell/handover.py      a brick from arm to arm                pick.py: picking
tests/                  unit tests, and rehearse_two.py
docs/first-evening.md   how it began: from uncalibrated arms to a six-brick pyramid, 23 December 2026
```
