# Recipe: build the LEGO house with both arms

> Written for the original cell. Serials, addresses and device ids are made up here; positions and calibration are that cell's.

From an empty white plate to the 30-brick stepped house in `designs/house.yaml`, and how to build a different picture.
All commands are for PowerShell on a Windows laptop, run from the repo folder. General background on the
arms is in the [README](../README.md) and [cli.md](cli.md).

> **What is proven (28 December 2026).** Both arms built the whole 30-brick house from an empty plate, at speed 0.8, without anyone touching a brick.
> It was **not yet one unbroken run**: the program ended once by mistake (fixed, see below) and was started again by hand with `resume`.
> Anything marked **[not proven]** below has not been shown on the real arms.

## Third full build, with the faster program

30 December 2026, 02:58 to 03:11, speed 1.0: **30 of 30 on in 12.1 minutes**, `THE MODEL MATCHES THE DESIGN`. The same house, in another building order and with
another split between the arms. It stopped at brick 11 when Windows refused to replace the notes file, and was resumed by hand after a minute. Bricks 9, 18, 26 and 29
needed repairs, all done by the arms. The program below is this faster one; the times and the advice on speed further down are from 28 December. What changed is in the [README](../README.md#what-makes-it-faster).

## Second full build, at speed 1.0

28 December 2026, 16:08 to 16:41, filmed: **30 of 30 on in 32.6 minutes**, `THE MODEL MATCHES THE DESIGN`. Slower than at 0.8 (27.5 minutes), because
bricks 3, 10, 16, 26 and 28 needed repairs; at 0.8 only 8 and 21 did. One run each, so it isn't shown that speed was the cause, but 1.0 gained nothing: **use 0.8**.

- **Brick 26 fell off and lay on its side on the plate.** The arm found it, but only takes a brick that lies flat (16 mm between the fingers, on its side about 12), so it let go three times.
  Laid flat on the left side by hand, then `resume`. Changed since: see section 9.
- `resume` then ended once: the right arm waits 90 s for its turn, and the left one took longer to search. Fixed; the next `resume` finished the house.
- Two starts were refused before any brick moved: the plate check used a fixed brightness and cut off the plate's shaded edge. It now picks the brightness at which the plate has its true size.
- `check` said READY with two reds out of the left arm's reach. It now also plans the build on paper.

## Result of the full build

28 December 2026, 15:08 to 15:36, bricks 1 to 30 from an empty plate, speed 0.8:

- **30 of 30 on in 27.5 minutes**, about 4 of them standing still for the fix. The last check said `THE MODEL MATCHES THE DESIGN`; it could look at and feel the 2 bricks that nothing lies on.
- **28 went on without a repair round.** Brick 8 sat 1.4 mm high after three repairs; the arms went home, started again by themselves and pressed both its ends: on. Brick 21 found its studs at the third attempt. Brick 28 needed both ends pressed.
- **The stop, after brick 6:** the left arm held brick 7 and had to make way. Its only planned detour home passed 42 mm from the right arm (50 is the limit), the right arm waited too, and the program gave up. Nothing touched.
  Now an arm that makes way first looks for a route clear of the other arm, and a blocked attempt is tried again instead of ending the build. The build then ran on to the end, but this exact situation has not come up again: the new route is checked by calculation on the arms' real positions that day, **[not proven]** in motion.
- Still open: why brick 8 sat high while the presses during its repairs didn't help. When brick 8 was first fetched, a pose was refused as out of reach, and the arm took another blue one.

An earlier try the same day ended at brick 13: the camera misjudged a brick that was right, and the arm pulled a column out. Since then a brick that resists is left alone.
Before that, bricks 20 to 30 went on in one start on top of 1 to 19 from 25 December (656 s, 6 repairs).

---

## Short version

For someone who has done it before. Each step is explained below.

```powershell
.\ur net up                                          # prints commands for an ADMINISTRATOR PowerShell; needed after every reboot
.venv\Scripts\python scripts\lego.py check           # is everything ready? moves nothing
.venv\Scripts\python scripts\lego.py build           # asks once, then does it all: grippers, arms up, plan, look, BUILD, final check
.venv\Scripts\python scripts\lego.py status          # after a stop: how far, why, what to do. Moves nothing
.venv\Scripts\python scripts\lego.py resume          # goes on from its own notes
.venv\Scripts\python scripts\lego.py rest            # both arms down to the resting pose
```

`build` stops at the first step that isn't right, before any brick is touched. For another model add `--design designs/NAME.yaml`; with bricks
already on add `--on 1-19`. In Claude Code, the skill `lego-build` does the same and watches the build. Steps 6 and 8 show the single
commands behind it. `build` and `resume` were both used for the full build on 28 December.

## 1. Safety

- One person stands by with a hand on a **pendant e-stop** the whole time an arm can move. Ctrl-C and `.\ur stop` also stop
  the arms, but they are conveniences, not a safety stop.
- The software keeps the arms off each other, the camera pole and their own bodies. **It does not know about people, cables
  or things lying on the table.** Keep hands out while it runs, and reach in only when both arms are home and the program has ended.
- After a broken link the build **starts moving again by itself** within seconds (at most 8 times). An arm that stands still is
  not necessarily finished: look for `finished`, `stopped` or `ended with the error above`.
- Never set `URCELL_GUARD=0` for this, and never use the saved pose `folded`: it presses the tool on the arm. Rest the arms only
  with `scripts\park.py box`.
- Leave out `-y` so the build asks before it moves. Fingers away from the jaws when a gripper starts up, opens or closes.
- Don't run rehearsals, tests or other heavy programs on the laptop while the arms move; the link to an arm has dropped during that.

## 2. Hardware and wiring

"Left" and "right" are the arms as seen standing at the workstation. **The overhead picture shows them the other way round:
the right arm's bricks are on the left of the picture.** The camera pole is at the bottom of the picture; that is the model's front.

| Part | Left | Right |
|---|---|---|
| UR5e serial | 20180000001 | 20220000002 |
| IP address of the arm | 192.168.20.2 | 192.168.20.3 |
| Laptop network adapter | Ethernet 2 | Ethernet 3 |
| Wrist camera (RealSense D405, USB) | 100000000002 | 100000000003 |
| Gripper USB adapter (DH PGEA-50-26) | GRIPLEFT | GRIPRIGHT |

Also needed: the overhead camera on its pole (RealSense, serial 100000000001, USB), 24 V for the grippers, and the white
32 x 32 stud baseplate, fixed to the table where it was calibrated. **Don't move the plate, table, pole or any camera.**

Serials, addresses and speed limits live in `arms.yaml`. The arm's serial is checked on every connection, so swapped cables are refused.

## 3. Software, once per laptop

Python 3.10 or newer (3.12 is used here) and [uv](https://docs.astral.sh/uv/):

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[dev,vision]"
```

The calibration in `calibration/` belongs to this one table. It comes with the repo.

## 4. Start-up

1. Turn both arms on at their pendants, power them up and release the brakes. Alternatively, with the pendants in
   Remote: `.\ur bringup` (asks first; the joints click and may shift slightly).
2. Set both pendants to **Remote** (top right).
3. After a laptop reboot, run `.\ur net up`. It changes nothing; it prints four commands. Paste them into a PowerShell opened
   **as administrator**. They give the laptop 192.168.20.1 (left) and 192.168.20.4 (right), until the next reboot.
4. `.\ur check left right` names any step of the connection that fails, and its fix.
5. After every power-up the grippers must be started. The jaws move, so check that nothing is in them:

   ```powershell
   .\ur gripper left init
   .\ur gripper right init
   ```

## 5. Lay out the bricks

The plate is empty for a new house. The design needs **30 bricks**, and each arm fetches only from its own side:

| Colour and size | Left arm's side | Right arm's side | Total |
|---|---|---|---|
| Brown 2x4 | 8 | 7 | 15 |
| Red 2x4 | 5 | 4 | 9 |
| Yellow 2x4 | 0 | 2 | 2 |
| Blue 2x2 | 0 | 4 | 4 |
| **Total** | **13** | **17** | **30** |

**Add at least one spare of each kind on each arm's side**: an arm takes it if a brick is lost, and can't reach the other side. `check` prints a NOTE where one is missing.

**Where.** Positions are in cm in the table's own frame, as the program prints them: x grows towards the left arm, y is
negative towards the camera pole. The plate's middle is at about (26, -17).

- Right arm: x below 11. Left arm: x above 40.5. Bricks nearer to the plate belong to neither arm.
- These places were used on 25 December. The close-up look saw every brick in them that was still loose (15 left, 22 right):

| Side | Brown 2x4 | Red 2x4 | Yellow 2x4 | Blue 2x2 |
|---|---|---|---|---|
| Left | (54,-13) (60,-14) (59,-6) (64,-7) (46,-5) (54,-6) (43,3) (49,3) (64,3) | (50,-28) (49,-20) (48,-13) (54,3) (59,3) (70,2) | | |
| Right | (-5,-23) (1,-24) (7,-24) (-7,-16) (0,-17) (-9,-11) (-1,-9) (-14,-4) (-13,3) (-8,4) (6,5) | (1,-35) (7,-16) (-9,-3) (-1,-3) (-1,4) | (8,-35) (6,-9) (6,-1) | (-3,-29) (1,-29) (-13,-16) (-14,-10) |

They hold 38 bricks, so 8 are spares. You don't need to measure: the cameras find the bricks. Any similar layout that the
check below accepts will do.

**How.**

- Flat on the wood, studs up, not touching each other. They lay with their long side roughly pointing at the camera pole, but any angle is allowed.
- The fingers go down along a brick's **long sides**. Leave 2.5 cm or more free there.
- **Tripods and other things beside the table:** the arms don't know them. The left arm's elbow swings about 5 cm past the edge by the camera pole, 60 cm above the table. Film from the opposite side, 50 cm or more away.
- Not on the plate, not at the table's edge, not under an arm. Clear everything else off the table.

**Check the layout** (reads the cameras and arms, moves nothing; best with the arms at home, so they hide less):

```powershell
.venv\Scripts\python -m urcell.stock --out logs\stock.json --picture logs\stock.png
```

It lists every brick and which arm can use it. In `logs\stock.png`, struck-out bricks can't be used by any arm and pink boxes
are possibly missed bricks. Move those. `arms take turns` is fine, only slower.

## 6. Is everything ready?

```powershell
.venv\Scripts\python scripts\morning.py
```

It moves nothing. It checks network, power, safety, Remote, pose, grippers, cameras and brick counts, and ends with
`READY` or a numbered list of what to fix. `--on 1-19` means that these bricks are on the plate already. Without it, it expects an empty plate and says so if it isn't.

- "Tell Claude" in its advice means: stop, and ask whoever maintains this code.
- "Overhead camera where it was" is compared with a picture that exists only on the original laptop. If that line is missing, it was not checked.

### Calibration

Don't recalibrate routinely. What tells you that it is still good:

- The build itself checks the empty plate: `the plate is where it should be`. It refuses if the plate looks more than 4 mm or
  0.8 degrees off. With bricks on the plate it can't check this.
- The close-up look (step 8) prints how far each brick is from where the overhead camera saw it. On 25 December, just before the build, the right
  arm's were 0.4 to 3.4 mm. Much more than that, or missed bricks, means a camera has moved.
- `.\ur calibrate --check` compares the arms and the overhead camera without motion. **Known catch:** its reference picture is from
  23 December, before the overhead camera was knocked and corrected on the 25th, so it may say the camera moved when it is fine.

**If a camera, the pole, the table or the plate really moved, stop and ask the maintainer.** The standard routine
`.\ur calibrate` measures the arms and cameras against the printed board, but there is no ready command that then finds the
plate again (`calibration/plate.json`). On 25 December that was done with one-off scripts, which are not in this repo.

## 7. Rehearse on the computer (optional)

The real program with stand-in arms and cameras. It contacts no hardware and is worth doing after any change to the layout, design or code.
Do it **before** the arms start moving. `morning.py` prints the name of the picture it took; use one with the arms at home:

```powershell
.venv\Scripts\python tests\rehearse_two.py --design designs/house.yaml --photo logs\morning-DATE-TIME.png --speed 0.5 --fast 3.5
```

- Add `--trouble "7:miss,16:drop"` to make bricks go wrong on purpose; the kinds are listed at the top of the file.
- Add `--on "1,2,3"` (here not `1-3`) for bricks that are already on. **Keep the quotes:** without them PowerShell splits the list.
- It proves planning and repair logic. It can't prove real contact, light or grip.

## 8. Build

Both arms must be at home:

```powershell
.venv\Scripts\python scripts\park.py home      # only from the resting pose `box`; refuses otherwise. It does not ask first
```

Then, in this order:

```powershell
# 1. Plan only. No motion
.venv\Scripts\python -m urcell.build_two designs/house.yaml --look --plan-only

# 2. Look at every loose brick close up, one arm at a time. Touches nothing. Must end with: EVERY BRICK WAS SEEN
.venv\Scripts\python -m urcell.build_two designs/house.yaml --look --looks-only 1 --speed 0.5

# 3. Build
.venv\Scripts\python -m urcell.build_two designs/house.yaml --look --speed 0.5
```

- `--look` makes it look afresh instead of using notes from an earlier run. `--speed` is in rad/s. The real house runs used 0.5; the default is 0.8.
- To watch from a second window: `Get-Content logs\build.log -Wait -Tail 20`
- **Time:** 9 bricks took 391 s on 25 December and 11 took 656 s on 28 December, so 45 to 60 s a brick. The full build on 28 December took 27.5 minutes with a 4-minute stop in it, final check included.
- **Good end:** `30 of 30 bricks are on`, then `THE MODEL MATCHES THE DESIGN`, then `finished`. Pictures of it go to `logs/check-*.png`.

`designs/house.png` shows every brick's number, its layer and its arm.

### Going on after a stop

Read the last lines of `logs/build.log`. Look at the model: straight, no gaps, nothing loose lying on or beside it.

- **Within 2 hours, nothing moved by hand:** `.venv\Scripts\python scripts\lego.py resume` (with `--design` if it isn't the house), also after a protective stop whose cause is cleared. It remembers what is on and what each hand holds.
- **An arm stands somewhere in between and you moved bricks:** open its jaws while someone holds the brick, move the hand clear of the model by hand (freedrive), then `.\ur go home left` (or `right`). That move doesn't know about the model, so clear comes first.
- **Later, or if you moved any brick:** say which bricks are really on the plate, and make it look again. For bricks 1 to 19:

  ```powershell
  .venv\Scripts\python scripts\morning.py --on 1-19
  .venv\Scripts\python -m urcell.build_two designs/house.yaml --on 1-19 --look --speed 0.5
  ```

  The numbers are those in the design file and the picture. A wrong list can drive a brick into another one, so count twice. The brick that was being placed counts only if it is pressed all the way down; otherwise take it off.
  The jaws must be empty. If an arm holds a brick, hold it and run `.\ur gripper left open` (or `right`), then lay it with the loose ones.

## 9. What it repairs by itself

| What goes wrong | What it does | Seen on the real arms? |
|---|---|---|
| Link to an arm drops | stops both arms, restarts, goes on from the last step | yes |
| Studs not found, brick sits crooked | puts it back on the table, grips it again or takes another | yes, not always with success |
| Brick not fully down | presses both ends; if it is wrong, takes it off and tries again | yes, bricks 21, 22, 27 and 29 |
| One end about 1 mm up (16, 21, 27, 29) | presses both ends at once, without looking first | yes, bricks 8 and 28 |
| Gave up on a brick after 3 repairs | both arms go home; if both are well it says HANDS OFF THE TABLE and starts afresh 10 s later, once | yes, brick 8 |
| Brick caught on the studs away from the brick beside it | lifts it just clear, slides it over against that brick, then presses | yes, bricks 18, 22, 24 and 26 |
| Brick meets an edge on the way down | backs off and tries again | yes, brick 18 |
| Arms in each other's way | the waiting one makes way by a route clear of the other, and tries again if it can't yet | waiting yes; the new route **[not proven]** |
| Brick fell off or was lost | looks on the plate, then the table, then takes a spare | **[not proven]** since it was changed |
| Brick lies on its side on the plate | knows it by the 12 mm between the fingers, leaves it there after one try, takes a spare or, without one, a brick meant for later; asks only when that kind has run out, or if it lies in the way of a low brick | **[not proven]**, practised on the computer |
| Something was found out already | an empty place or a brick that can't be picked up is written down and not measured again, not after a restart either | **[not proven]**, practised on the computer |
| Something is wrong in the finished model | inspects brick by brick, repairs, inspects again (4 rounds) | the check yes, it found nothing wrong; the repair **[not proven]** |

**PLEASE HELP** means that a brick sits on the wrong studs and holds on. The arms never pull at a brick that resists: they go home and wait. Take it off by
hand, lay it with that arm's loose bricks, hands away, then `scripts\lego.py resume`.

It tries each brick at most 3 times and does one repair per brick of the design in all, at least 15. Then both arms go home, and it starts afresh once by itself, **10 s after the warning HANDS OFF THE TABLE**, so don't reach in before the program has ended. After a second time it says which brick is wrong and waits for you. When those are used up it doesn't start again: then something is wrong in general. It does
**not** repair a protective stop, a moved camera or plate, or a model that has come apart.

## 10. Common faults

| What you see | What to do |
|---|---|
| `is off, or its cable is out` | arm fully started? network cable in at both ends? |
| No address towards an arm | `.\ur net up`, paste the commands as administrator |
| Pendant in Local | switch it to Remote |
| `PROTECTIVE_STOP` | find out from the pendant's Log tab why it stopped, clear the cause, then `.\ur unlock left` (or `right`) |
| Gripper needs starting up | `.\ur gripper left init` (or `right`) |
| `is holding a brick nobody wrote down` | take it out as in "Going on after a stop" |
| `isn't in its home pose` / `box pose` | park only works between those two. If the arm is clear of everything: `.\ur go home` |
| `needs N loose bricks within reach` | the message names good places; move or add bricks, start again with `--look` |
| Camera won't start | close other programs that use it (RealSense Viewer), check its USB cable |
| Bricks missed close up | look at the pictures in `logs/looks/`; check for glare and a knocked camera |
| `the plate is N mm ... from where the calibration has it` | something moved: see Calibration |
| `brick N: ... Both arms are home` | put that brick right by hand, then go on as in "Going on after a stop" |
| A brick leans, or a column came loose | with both arms home and the program ended, press it flat by hand, then go on with `--on` and `--look` |

## 11. End of the day

1. Wait for the program to end with both arms home. Nothing in the jaws.
2. `.venv\Scripts\python scripts\park.py box` moves the arms, one after the other, to the low resting pose. It does not ask first. Watch the wrist cameras.
3. `.\ur poweroff` or the pendants. The brakes hold the arms.
4. Write down which bricks are on. The program won't go on by itself after 2 hours, but `scripts\lego.py status` still lists them.

## 12. Build another picture

1. **Read the bricks off the picture** into a new file, for example `designs/models/tower.yaml`. A person does this, or an AI assistant; the repo has no program for it.

   ```yaml
   name: small tower
   bricks:
     - {at: [0, 0], layer: 0, size: [4, 2], colour: brown}
     - {at: [4, 0], layer: 0, size: [2, 2], colour: blue, or: [red]}   # red may stand in
     - {at: [1, 0], layer: 1, size: [4, 2], colour: red}
   ```

   `at` is the column and row of the brick's first stud: columns run left to right seen from the front, rows front to back.
   Layer 0 is the bottom. `size` is columns by rows: `[4, 2]`, `[2, 4]` (turned) or `[2, 2]`. There are no other bricks.
   Colours: brown, red, blue, yellow, orange, green. The code also knows white, but it is unreliable on the wood.

2. **Know the limits.** Every brick needs something under its middle, or it tips. The fingers need free space on two opposite
   sides, so thick solid blocks are refused. The plate is 32 x 32 studs.

3. **List the bricks on the table**, laid out as in step 5: `.venv\Scripts\python -m urcell.stock --out logs\stock.json --picture logs\stock.png`

4. **Make the design.** This picks the order, shares the work between the arms and centres it on the plate:

   ```powershell
   .venv\Scripts\python -m urcell.design designs/models/tower.yaml --stock logs\stock.json --out designs/tower.yaml --preview designs/tower.png
   ```

   If it can't be built, it says why and what would work. `--propose designs/models/tower-changed.yaml` writes down a changed model when it finds one. It never swaps a brick on its own.

5. **Compare the preview with the picture** and have the person who asked agree to any change.
6. Rehearse it (step 7), then follow steps 6 and 8 with the new design's name: `scripts\lego.py build --design designs/tower.yaml`.

The order and arm shares depend on the bricks lying there. The example above is for the format only; it has not been built.
`designs/models/house.yaml` is a different, smaller house, not the source of `designs/house.yaml`.
