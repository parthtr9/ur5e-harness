# The `ur` command line and Python package

Reference for `urcell`, the layer Claude works through. Start with the [README](../README.md).
Serials, IPs and device ids are examples.

Two arms, **left** and **right** as seen standing at the table. Each arm's serial number is in
`arms.yaml` and checked on every connection, so a swapped IP is refused.

Everything goes through one config file and one command:

```
arms.yaml          the one place each arm is described: IP, speed caps, simulator stand-in
poses.yaml         named joint poses per arm (home, ...), written by ./ur
motions/           recorded motions per arm (motions/left/wave.csv), written by ./ur record
./ur               command line: check, status, bringup, freedrive, go, record, play, stop, sim, ...
urcell/            the Python package behind it (open_arm / open_cell, over ur_rtde)
examples/          read_state.py
sim/seed/          lets URSim start with its safety configuration already confirmed
tests/             unit tests, plus URSim integration tests
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

`./ur` uses `.venv` directly, so there's nothing to activate. Docker is only
needed for the simulator.

### Windows

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[dev,vision]"
.\ur check left right        # .\ur is ur.cmd; same commands as ./ur
```

Each arm has its own Ethernet adapter (`interface` in `arms.yaml`). If the
addresses are gone after a reboot, `.\ur net up` prints the commands to restore
them from an administrator shell.

## Calibrate

```powershell
.\ur calibrate --check       # is it still right? No motion, a few seconds
.\ur calibrate               # both arms, every step, about 6 minutes each
.\ur calibrate right         # just one
```

Before: board flat between the arms, rest of the table clear, both pendants in
**Remote**, both arms at home (`.\ur go home`). Leave the board alone until it finishes.

It checks everything before moving, then for each arm: goes to `cal_start`, wiggles
the wrist to find its camera, takes 18 views of the board, touches the board three
times with closed jaws, and goes home. Last, it checks that the arms agree on where
things are. It passes when each arm finds points on the table within 3 mm and the
arms agree within 4 mm. If a step fails, the arm's old calibration is kept: fix what
it says and run the same command again. `calibration/history.jsonl` keeps the results.

Run it again when a camera, gripper, base, the table or the overhead pole has been
moved or bumped. Moving only the board or the bricks doesn't matter.

## Pick up the blue brick

```powershell
.\ur locate left             # where is the brick? read-only
.\ur pick left --put-back    # Remote mode. Asks before each move
```

- **pick** finds the brick, looks again from straight above, hovers, asks you to
  check the jaws, descends at 30 mm/s and grips. It backs off if it feels more
  than 15 N on the way down or if the jaws come up empty.
- The board can go away after calibration. The table must not move relative to the arm.
- Close any other program using the cameras first.
- Run `.\ur solve left` to redo the maths on the last saved views.

## Hand the brick from one arm to the other

```powershell
.\ur handover --plan-only      # find the brick and plan it all; nothing moves
.\ur handover                  # right picks it up and gives it to left
.\ur handover --from left
```

To repeat the handover that worked (23 December 2026, right to left, twice in a row at `--speed 1.0`, about 75 s each):

1. Both pendants in Remote Control, both grippers initialised, `.\ur go home`.
2. Bare table. **No calibration sheet under the brick**: it slid several cm while the right arm was working low, most
   likely dragged by that arm's cable, and took the brick with it.
3. A straight blue brick, 2 studs (16 mm) wide and 17 to 34 cm long, flat on the right arm's side, close to the seam in
   the middle of the table. It need not be exact; the cameras find and measure it. Used so far: 19 and 25 cm.
4. `.\ur handover --plan-only`, then `.\ur handover --speed 1.0 --photos DIR`.

`--speed` is the joint speed in rad/s; 1.0 is the cap in `arms.yaml`. Gripping, the exchange and laying down always run
at 3 cm/s. `--from left` has not worked on the real arms yet: the one try dropped the brick, before the checks below.

How it copes with what went wrong on the way:

- Lamp reflections: the wrist camera gives the brick's line and angle from the slices that show its whole width, the
  overhead camera its length and its place along that line.
- A brick that moves: a last look just above it, which aims again.
- A brick that sits crooked in the hand: the overhead camera measures the angle and the taker goes to where it is.
- A bad grip: the giver only lets go if both hands measure the same width, to 1.2 mm. Otherwise it puts the brick back.

Both arms at home, brick within reach of the giver. The giver lets go only once the taker's
jaws measure the brick's width. If the taker misses, the giver puts it back.

## Collision guard

Both arms, their grippers and cameras, a held brick, and the overhead camera's pole are on one map
(`urcell/collision.py`). It is always on for the real arms once both are calibrated.

- Before a move: refused if the path comes within 5 cm of any of them. Arms moved together
  (`open_cell`, `ur go home`) are checked for every timing, not just the planned one.
- While moving, and for every `send()` of a stream (policies, teleop, replay): the arm is stopped
  if braking right then would only just keep 3 cm clear. Your code gets a `MotionError`.
- `.\ur guard` is a second, separate watcher that stops both arms whoever drives them. Run it in its
  own window next to any code that calls ur_rtde directly (`arm.ctl`), which skips the first two.
- `.\ur guard --once --picture map.png` prints the closest distances and draws the map over the overhead picture.

It doesn't know about people, cables, or things on the table. For close two-arm work lower
`arm.guard.plan_gap` and `arm.guard.stop_gap` (metres). With one arm unplugged, set `URCELL_GUARD=0`.

## Try it without a robot

```bash
./ur sim up                    # one URSim per arm in arms.yaml, powered on (~20 s; 1 GB image the first time)
./ur --sim check               # every step should say ok
./ur --sim status --watch
./ur --sim pose save left home
./ur --sim home -y             # both simulated arms, together
./ur sim down
```

Each simulated pendant is in the browser: left at http://localhost:6080/vnc.html,
right at :6081. Jog the arm there. Poses saved in simulation go to `poses.sim.yaml`
(not committed) and are never used on a real arm.

## First connection (Linux, one arm)

The arm is at `192.168.20.2` in this example, and the laptop uses `192.168.20.100` on the same cable.

**On the pendant (once):**

1. *Settings > System > Network*: Static Address `192.168.20.2`, netmask
   `255.255.255.0`. If someone changes it, update `arms.yaml` (`ip`, and
   `network.host_ip` if the subnet changes).
2. *Settings > System > Remote Control*: Enable. Then tap **Local** at the top
   right and pick **Remote**. In Local mode this laptop can read the arm but can't
   move it. Switching back to Local on the pendant always takes control back.
3. On newer PolyScope versions, check *Settings > Security > Services*: Dashboard
   Server, RTDE and the Primary/Secondary client interfaces must be enabled. They
   are by default.

**On the laptop:** plug `eth0` into the Ethernet port in the control box.

```bash
./ur net up        # NetworkManager profile "ur5e": eth0 = 192.168.20.100/24; Wi-Fi keeps the internet
./ur check left    # cable -> address -> route -> ports -> dashboard -> RTDE, with the fix for anything that fails
```

The profile doesn't connect automatically. Run `./ur net up` when you switch to the arms
and `./ur net down` to free the port. Not sure of the arm's IP? `./ur scan`
lists every UR controller on the subnet.

## Daily use

```bash
./ur bringup left                  # power on, release brakes (asks first)
./ur status --watch                # joints, TCP pose, robot and safety mode
./ur freedrive left --save home    # hand-guide it, press Enter to lock, save the pose
./ur pose set left upright 90.088 -90 0 -90 179.744 90.198   # or type the six angles (deg)
./ur home                          # every enabled arm to "home", together: shows the move, then asks
./ur go pick left --speed 0.3      # any saved pose
./ur record left wave              # teach a motion by hand (next section)
./ur play left wave --speed 0.5    # and play it back
./ur stop                          # stop whatever is running on every arm
./ur poweroff
```

`./ur -h` lists everything. Commands default to the enabled arms; name arms to
narrow it down (`./ur status left`). Add `--sim` to any command to target the
simulators.

## Teach a motion and play it back

No gripper or camera is needed. Guide the arm through a motion by hand, and it
repeats it.

```bash
./ur record left wave              # freedrive: move to the start, Enter, move through it, Enter
./ur play left wave --speed 0.5    # half speed first; prints a summary and asks
./ur play left wave --loop 3       # full speed, three times
./ur list                          # poses and motions per arm
```

`record` samples the joints at 50 Hz (`--hz`) into `motions/left/wave.csv`. The
file is one row per sample, with time and six joint angles in degrees, so it can
be plotted, edited or generated by a script. `play` first makes an ordinary
joint move to the motion's start pose. Then it streams the recording at its
original timing, scaled by `--speed`.

Before anything moves, `play` checks the whole motion:
- joint range;
- speed: a motion faster than `max_joint_speed` is refused, with the `--speed`
  that would fit;
- the floor (below);
- the controller's own joint limits and safety planes.

The summary shows the duration, the fastest joint and the lowest point. Ctrl-C
brakes the arm at once. In URSim it was still within half a second. Killing the
process outright also stops the arm, because the controller's script halts when
the connection drops (also verified in URSim).

Motions recorded with `--sim` go to `motions.sim/` (not committed) and are never
played on a real arm. URSim can't be hand-guided, so a simulated recording stays
still; write a CSV instead to test playback there.

## From Python

Run scripts with `.venv/bin/python`. Set `URCELL_SIM=1` to target the simulators.

```python
from urcell import open_arm, open_cell

with open_arm("left") as arm:                    # read-only
    print(arm.joints(), arm.tcp_pose())          # rad; [x, y, z, rx, ry, rz] in m and rad

with open_arm("left", control=True) as arm:      # can move
    arm.go("home")                               # a pose from poses.yaml
    q = arm.joints(); q[5] += 0.2
    arm.move_joints(q)                           # default speed from arms.yaml; above the cap is refused
    p = arm.tcp_pose(); p[2] += 0.05
    arm.move_linear(p)                           # straight line

with open_cell(control=True) as cell:            # every enabled arm
    cell.go("home")                              # all at once; Ctrl-C stops all of them
```

Moves block until the arm arrives, and Ctrl-C still works because it stops the
arm first. They raise `MotionError` if the move is interrupted or ends away from
its target, and `LimitError` if the target or speed is out of bounds. To run two
moves at once, pass `wait=False`, then call `arm.wait()`.

Teleop and policies should stream joint targets through `arm.stream()`. It runs
every tick through the same limits as `play`:
- the speed and acceleration caps in `arms.yaml`, braking early so it stops on
  the target;
- the floor;
- the safety mode.

A target more than 20° from the last command is refused as a bug.

```python
with open_arm("left", control=True) as arm:
    with arm.stream(hz=125) as s:     # leaving the block, Ctrl-C included, brakes the arm
        for q in targets:             # rad; call send() once per tick, i.e. at hz
            s.send(q)
        s.settle(targets[-1])         # returns once the arm itself is on the target
```

For anything not wrapped here (force mode, I/O), `arm.ctl` and `arm.rx` are the
raw ur_rtde control and receive interfaces. The `arms.yaml` caps and the floor
don't apply to calls made through them.

## Safety

- **The pendant e-stop is the stop.** `./ur stop` and Ctrl-C are conveniences.
- The speed caps in `arms.yaml` refuse a faster move outright. They don't slow
  it down. Defaults: 0.5 rad/s for joint moves (cap 1.0) and 0.10 m/s for linear
  moves (cap 0.25).
- Every motion command prints the move (per-joint degrees, the largest move,
  and the time) and asks first. `-y` skips the question.
- Every target is checked against the controller's own limits before *any* arm
  moves. Those limits are joint limits and safety planes.
- **The floor.** Joint moves, played motions and streams are refused if the arm's surface would come
  within `min_height` of the table the base stands on, anywhere along the path. The gripper is approximated from
  `tool_length` in `arms.yaml`; the wrist camera and cables are not modelled. Straight-line moves are not covered
  by this check. The other arm and the camera pole are covered by the collision guard above; things on the table are not.
- **The pendant speed slider doesn't slow a played motion.** In URSim, at 30%,
  the arm moved as fast as at 100% and just lagged further behind. Use `--speed`
  to slow playback. The slider does scale `go` and `home`.
- Once an arm stops (pendant stop, `./ur stop`, or a protective stop), Python
  never takes it back on its own. Moves raise until you call
  `arm.take_control()`.
- `poses.yaml` holds the poses of the original cell. Teach your own `home` on each arm before using them.
- The TCP and payload come from the pendant's installation unless `arms.yaml`
  sets them.

## Troubleshooting

`./ur check` names the failing step and prints the fix. The usual ones:

| `check` says | Fix |
|---|---|
| no link | cable, control box powered on, switch powered on |
| traffic would leave via wlan0 | `./ur net up`; the arm's IP must be inside `192.168.20.0/24` |
| no answer (timeout) | controller still booting, or a different IP: read it on the pendant or run `./ur scan` |
| ports closed (refused) | *Settings > Security > Services* on the pendant |
| pendant is in Local mode | switch it to Remote (see First connection, step 2) |
| safety configuration not confirmed | confirm it on the pendant. For URSim, open the web pendant and press the button |
| PROTECTIVE_STOP | clear the cause, then `./ur unlock left` |

When Python says "the control script is not running", someone pressed stop on
the pendant or ran `./ur stop`. Call `arm.take_control()` and retry.

## Simulator notes

- The image is pinned to URSim 5.26.3. In the e-Series simulator, model `UR5`
  *is* the UR5e.
- A fresh URSim sends no RTDE data until someone confirms its safety
  configuration in the GUI. `sim/seed/` holds the files that confirmation writes,
  and `./ur sim up` copies them into each container. If you change `sim.image`
  and `./ur --sim check` reports the configuration as unconfirmed, press
  *Confirm Safety Configuration* in the web pendant once, then recapture the files:
  ```bash
  docker cp urcell-sim-left:/ursim/.urcontrol/safety.conf.UR5 sim/seed/
  docker cp urcell-sim-left:/ursim/programs.UR5/default.installation sim/seed/
  docker cp urcell-sim-left:/ursim/programs.UR5/default.variables sim/seed/
  ```
- URSim accepts commands in Local mode. A real arm doesn't.

## Tests

```bash
.venv/bin/python -m pytest              # unit tests, plus URSim tests when ./ur sim up is running
```

## Notes

- Built on `ur_rtde` 1.6.5, which is pinned. `record` / `play` were only tested in URSim: for the first real
  `play`, use `--speed 0.5` and keep a hand on the e-stop.
- `ur_rtde`'s own remote-control check is flaky: it sometimes passes in Local
  mode. `urcell` turns it off and does its own check against the dashboard.
- ROS 2 isn't used. If the ROS 2 driver is added later, don't run it and an
  `urcell` control connection on the same arm at the same time.
