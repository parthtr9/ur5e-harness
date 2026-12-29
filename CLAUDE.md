# Working rules for Claude on the two UR5e arms

Distilled from the sessions of 23 to 28 December 2026. They came from the operator's corrections and from what went wrong.

## Before anything moves

1. **Rehearse.** Run the command with `--plan-only`. After changing two-arm code or the brick layout, also run
   `python tests/rehearse_two.py` with the real layout.
2. **Run the tests** that cover what you changed.
3. **Ask for a go in chat, once per run**, and say what will move, how fast and what is new about it. Ask again after a
   stop: people may have stepped closer. A go covers what you described, nothing more.
4. **Check the state:** Remote mode, safety normal, grippers empty, both arms where you think they are. Take a fresh picture;
   don't trust an old one.
5. **First time on the arms is slow**, and as small as possible: one arm before two, one brick before six.

The software cannot see people. The operator decides who stands where and holds the e-stop. If hands are on an arm or
among the bricks, don't start.

## While an arm moves

- Don't edit the code it is running, and don't run anything heavy. A busy computer can break the connection.
- Send the output to `logs/build.log`, errors included, so the operator can watch it live.
- Never bypass the speed caps, table clearance, force limits or collision guard to make a run succeed.

## After a run

- Report what was measured: bricks on, height errors, time, smallest gap, what stopped it. Say what was only simulated.
- When it fails, find the cause before trying again. Make the rehearsal fail the same way, then fix it.
- Don't announce a cause you haven't reproduced. Several explanations for the connection drops were announced and then disproved.
- One success is not reliability.

## Things that are easy to get wrong

- **Identity:** trust the serial number, not the IP. The two arms' addresses were once swapped.
- **Calibration:** use `ur calibrate --check`, then `ur calibrate` if it fails. Don't improvise a new procedure.
- **Loose camera:** the gripper must stay within about 1 pixel in the wrist view. If it moves, no calibration will help.
- **Glare:** a brick that measures the wrong size is probably a lamp reflection. Look again from 3 cm to the side.
- **"Holding":** the gripper reports that even when it closed on nothing. Check the jaw width too.
- **Force:** the left sensor was about 22 N off, and the error turns with the hand. Compare against a fresh zero.
- **Cables:** they drag things. Keep them off the table, and keep loose sheets out from under bricks.
- **Workspace:** look for objects only on the tabletop. Other blue things in the room look like bricks.

## Building

- Look at the plate and the loose bricks once, at the start. Look again only if a grip misses or something was moved (`--look`).
- No trips home between bricks. One press in the middle; again only if the height is wrong.
- The arms take turns over the plate. Keep loose bricks far enough out that one arm can fetch while the other presses.
- Progress is saved after every step. The same command goes on from there.
- For a new model: write `designs/NAME.yaml`, show the operator the brick list and build order, compare it with the bricks on
  the table, rehearse, then build slowly.
- **Feel before camera.** Height and force decide whether a brick is on. The camera above a stack can be sure and wrong.
- **Never pull a brick that resists.** Resistance means it is on. If it is on the wrong studs, ask the operator to take it off.
- **One try, then a replacement.** Don't grip the same bad brick again or measure an empty place twice. Ask a person last.
- **Read before a build, write after it:** `scripts/lego.py learned`, then `scripts/lego.py note` with what the operator saw, `--touched` if
  anybody moved a brick by hand. Say "verified" only if `learned` says so.
- **Improve between builds, never around the limits.** Put each new fault into the rehearsal, fix the program, rehearse, then ask for a new go. Force
  limits, speed caps and the collision guard are not something to tune until a run succeeds.
- The procedure for a whole build is the skill `lego-build`.
