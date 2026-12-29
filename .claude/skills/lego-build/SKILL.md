---
name: lego-build
description: Build a LEGO model on the white baseplate with the two real UR5e arms, from an empty plate or from where a build stopped, including turning a picture into a buildable design, laying out bricks, checks, the build itself, and recovery. Use when asked to build or rebuild the house, build a LEGO model from a picture, continue or resume a LEGO build, or find out why one stopped.
---

# LEGO build with both arms

Run everything from the repo root with `.venv\Scripts\python`. The full manual for people is `docs/recipe-house.md`; read the section you need, not all of it.
The arms are real. Someone has to be at the table with a hand on an e-stop.

## Never

- Move an arm or gripper without a go from the user in this session. **One go covers the whole build**; don't ask again brick by brick.
- Turn off or loosen the collision guard, force limits, or `keep_going`'s restart limits.
- Use the pose `folded`: it presses the tool on the arm and knocked a wrist camera. Rest only with `lego.py rest`.
- Clear a protective stop before the cause is known. Ask what the pendant's Log tab says, and what the user saw.
- Run tests, rehearsals or other heavy work on the laptop while an arm moves: the link to an arm dropped during that.
- Run two programs that command the arms. More agents don't make a build faster.
- Start a build with the standing model still on the plate, unless `--on` says so.

## 1. New picture? Make a design first

Skip this for the house (`designs/house.yaml`). Lay the bricks out first (section 2). The arms must be at home, or they hide bricks: if they rest,
get a go and run `python scripts/park.py home`.

1. Read the bricks off the picture into `designs/models/NAME.yaml` (format: recipe, section 12). Only 2x4 and 2x2.
2. `python -m urcell.stock --out logs\stock.json --picture logs\stock.png` lists the bricks on the table.
3. `python -m urcell.design designs/models/NAME.yaml --stock logs\stock.json --out designs/NAME.yaml --preview designs/NAME.png`
4. Show the user the preview next to their picture. Get their yes to every change from it.
5. `python scripts/lego.py check --design designs/NAME.yaml` takes the picture of the table. Rehearse with it, once plainly and once with trouble. Arms must stand still meanwhile:
   `python tests/rehearse_two.py --design designs/NAME.yaml --photo logs\morning-....png --speed 0.5 --fast 3.5 [--trouble "3:miss,7:aside"]`
   It must end with `RESULT exit 0` and every brick on.

## 2. Table

- Plate empty (or the `--on` bricks tight and straight), nothing else on the table.
- Bricks flat, studs up, not touching, 2.5 cm free along their long sides, each arm's share on its own side. The house needs, left arm: 8 brown, 5 red 2x4. Right arm: 7 brown, 4 red, 2 yellow 2x4, 4 blue 2x2. **Ask for one or two spares of each kind**; a lost brick is replaced from them.
- Arms on, brakes released, pendants in **Remote**.

`python scripts/lego.py check [--design designs/NAME.yaml] [--on 1-19]` moves nothing and lists what to fix. Relay that list in plain words, then run
it again. While the arms rest it can't say READY: they hide bricks and the grippers aren't started. `build` starts them and counts again at home, so
"gripper init" and "lay N more" may stand open then; everything else has to be fixed.
Look at the picture it saves yourself: hands, cables, stray bricks, the plate.

## 3. Build

First `python scripts/lego.py learned --design designs/NAME.yaml` (moves nothing): is this verified, which speed was best, which bricks gave trouble
before, what put it right. Tell the user in a sentence or two, and watch those bricks. What you see now counts more than what is remembered.

Say what will happen and what is unproven, get the go, then:

    .venv\Scripts\python scripts/lego.py build --design designs/house.yaml -y            # add --on 1-19 if those are on

`-y` stands for the user's go; use it only when they gave it. The command checks, starts the grippers, raises the arms, plans on paper, looks at
every brick close up, builds, and checks the model. It stops before touching a brick if any step fails.

Run it in the background, watch `logs/build.log` for
`IS ON|Putting it right|giving up|HANDS OFF|error|not going on|not trying again|crashed|hung|lost its link|stopped|MISSED|finished|taking it off`, and tell the user how it goes.
Expect 45 to 60 s a brick. A few `Putting it right` lines are normal.

## 4. It recovers by itself from

| Trouble | What it does |
|---|---|
| Studs not found, crooked in the jaws | wider search, then sets it on the table and grips it again |
| Caught on the studs away from its neighbour | lifts it clear, slides it to the closed side, then presses |
| One end about 1 mm up | presses both ends at once |
| On the wrong studs | if it comes off without resistance, puts it on again; if it resists, asks for help |
| Dropped, fell off the wall | looks on the plate, then the table, then takes a spare |
| Link to an arm lost, program hung | stops both arms, goes on from its notes, at most 8 times |
| Gave up on a brick after 3 repairs | both arms home; if they are well it says HANDS OFF and starts afresh from its notes 10 s later, once. Tell the user at once |
| Something wrong at the final check | repairs it and checks again, 4 rounds |

Leave it alone while it does this. Don't kill it, and don't start a second one.

## 5. It stopped

1. `python scripts/lego.py status`: the last lines, which bricks are on, what to do. It shows the last run that moved; if `build` stopped before
   the close look, read that command's own output instead.
2. Ask the user what they saw. They were right every time, also where the sensors were not.
3. Read the log above the error; look at the pictures in `logs/looks`.
4. Then one of these:
   - **PLEASE HELP**: a brick sits on the wrong studs and holds on. Both arms are home and don't start again by themselves. Ping the user, tell them
     which brick, where, and to lay it with that arm's loose ones. When they say it is off and their hands are away: `lego.py resume`
   - nothing touched, under 2 hours: `lego.py resume --design designs/NAME.yaml -y`. It also gets the arms home from where they stopped.
   - bricks moved by hand, or later: `lego.py build --on 1-19 -y` with the bricks that are really on: count anew, never repeat the old `--on`.
     A brick that was being placed counts only if it is pressed all the way down; otherwise take it off and lay it with the loose ones
   - protective stop: cause first, then `python -m urcell unlock left|right`. Nothing moved by hand: `resume`.
     Bricks moved by hand: the arm has to be home first. Someone holds the brick in the jaws, `python -m urcell gripper ARM open`; move the hand clear of the
     model by hand (freedrive); with a go `python -m urcell go home ARM` (it doesn't know about the model, hence clear first); then `build --on`
   - "wrong in general": don't start again. Check calibration, a leaning model, a loose plate.
5. A new kind of fault: find the cause in the log, fix the code, add the fault to `tests/rehearse_two.py`, rehearse, and only then ask for a new go. Say plainly what went wrong.

## 6. Afterwards

- `lego.py rest` (needs a go) puts both arms down. Watch the wrist cameras.
- The build is written down by itself in `experience/builds.json`. Add what the user saw: `python scripts/lego.py note "..."`, with `--touched` if
  anybody moved a brick by hand (it then proves nothing). Read `lego.py learned` again and say what is new. How it works: `docs/learning.md`.
- Say "verified" only if `lego.py learned` says so.
- Record in `docs/recipe-house.md`: date, bricks, repairs, time, anything new, and remove **[not proven]** where it now is.
- Commit or push only when asked. Photos of the lab stay out of git.

## Why it is done this way (each cost a stopped build on 25 or 28 December 2026)

- Camera white balance is fixed at 3300 K: on automatic, wood and brown bricks turned grey within 3 s.
- Bricks are looked at from 65 mm to the side: from above they mirror the lamps, and 18 of 36 were found.
- A brick comes down 1.6 mm away from its neighbour and slides over: straight down it hit the neighbour's edge.
- It lets go only once it feels the table or studs: dropped from a few mm, a brick tipped over.
- A brick that resists being lifted (6 N) is on and stays on, whatever the camera says (user's rule): harder pulls took out whole columns, four blue
  bricks on 25 December and three brown ones on 28 December.
- Where the camera and the feel disagree, the camera is checked by a second method, and a place between two studs is never believed.
- Bricks are looked for in four pictures of different brightness: under the lamps, yellow ones come and go.
- A brick that sits a little too low is on. One was taken off for being 0.8 mm low.
- An arm that makes way picks a route clear of the other arm, and tries again if blocked: on 28 December the only detour passed it at 42 mm and ended a good build.
- Speed 0.8 (now taken from the record if `--speed` is left out): at 1.0 the house took 32.6 minutes instead of 27.5, with more repairs (one run each).
- Before each start, look at a fresh overhead photo for new things by the table, such as a camera tripod: the arms don't know them, and the left elbow swings past the edge by the camera pole.
- A fallen brick on its side can't be gripped (jaws stop at about 12 mm instead of 16). One try, then a replacement, never a person first (user's rule). Before a build, have a spare of each kind on each side.
- What was found out once is not measured again: the notes keep `known` (empty places) and `strays` (bricks that can't be picked up), also across restarts (user's rule).
- Elbow at most 150 degrees: the left arm pressed on itself at 161 (C157A2).
- Studs are searched within 2.8 mm; 1.6 was too little for bricks 7, 16 and 19.
