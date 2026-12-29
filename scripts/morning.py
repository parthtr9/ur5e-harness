"""Is everything ready to go on building? Looks and asks, moves nothing:

    python scripts/morning.py [--design designs/house.yaml] [--on 1-19]        --on: these bricks are on the plate already"""
import argparse
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", default="designs/house.yaml")
    ap.add_argument("--on", default="", metavar="1-19", help="nothing is on if left out")
    a = ap.parse_args(argv)
    todo = look(a.design, a.on)
    print("\nREADY" if not todo else f"\n{len(todo)} thing(s) to do first:\n" + "\n".join(f"  {i}. {t}" for i, t in enumerate(todo, 1)))
    return 1 if todo else 0


def look(plan: str, on: str = "") -> list[str]:
    """Prints how everything is; returns what has to be done first."""
    import cv2
    import numpy as np
    from urcell import net
    from urcell.arm import open_arm
    from urcell.build_two import load_shared, merged, numbers, pictures, plate_place
    from urcell.check import port_state
    from urcell.config import load_config
    from urcell.gripper import Gripper
    from urcell.poses import REAL_FILE, PoseStore
    cfg, poses, todo, joints = load_config(), PoseStore(REAL_FILE), [], {}
    done = numbers(on)

    def good(text): print(f"  ok      {text}", flush=True)

    def fix(text, how):
        if how not in todo:
            todo.append(how)
        print(f"  FIX     {text}\n          -> {how}", flush=True)

    for n in ("left", "right"):
        c = cfg.arm(n)
        print(f"{n} arm")
        if port_state(c.host(False), 30004) != "open":
            if not net.iface_carrier(c.interface):
                fix(f"{n} is off, or its cable is out", f"turn the {n} arm on at its pendant, wait until it has started, then run this again")
            elif net.route_to(c.host(False))[0] != c.interface:
                fix(f"this laptop has no address towards the {n} arm", "run `python -m urcell net up` and paste its commands into an administrator PowerShell")
            else:
                fix(f"{n} doesn't answer", f"wait until the {n} arm has started; is its pendant past the start screen?")
            continue
        with open_arm(n, sim=False, config=cfg) as arm:
            joints[n], mode, safety, remote = arm.joints(), arm.robot_mode(), arm.safety_mode(), arm.dash.is_remote_control()
        good("answers") if mode == "RUNNING" else fix(f"robot mode {mode}", f"power the {n} arm on and release its brakes on the pendant")
        if safety != "NORMAL":
            fix(f"safety {safety}", f"clear it on the {n} pendant, and tell Claude what the Log tab says")
        good("pendant in Remote") if remote else fix("pendant in Local", f"switch the {n} pendant to Remote (top right)")
        near = next((p for p in ("home", "box") if np.abs(joints[n] - poses.get(n, p)).max() < 0.03), None)
        good(f"in pose {near}" + ("; next: python scripts/park.py home" if near == "box" else "")) if near else fix(
            "in neither home nor box", f"after a stop with nothing moved by hand: python scripts/lego.py resume. Else: jaws empty, hand clear of the model, then python -m urcell go home {n}")
        try:
            with Gripper(c.gripper) as g:
                s = g.state()
            if not s.initialized:
                fix("gripper not started up", f"python -m urcell gripper {n} init   (the jaws move)")
            elif s.holding and abs(s.position / 1000 * 0.026 - 0.016) < 0.0015:
                fix("gripper holds a brick", f"hold the brick, then: python -m urcell gripper {n} open")
            else:
                good("gripper ready and empty")
        except Exception as e:
            fix(f"gripper: {e}", "check the USB hub and the 24 V supply")

    print("cameras and table")
    from urcell.stock import Cell
    from urcell.vision import Camera
    cell, image, shift = Cell(), None, None
    for n, serial in (("left wrist", cfg.arm("left").camera), ("right wrist", cfg.arm("right").camera), ("overhead", cell.serial if hasattr(cell, "serial") else "100000000001")):
        try:
            with Camera(serial) as cam:
                time.sleep(1.0)
                image = cam.frame() if n == "overhead" else (cam.frame(), image)[1]
                if n == "overhead":
                    images, shift = pictures(cam), plate_place(cam, cell)
            good(f"{n} camera")
        except Exception as e:
            fix(f"{n} camera: {e}", "check its USB cable, and close other programs that use it")
    if image is not None:
        out = Path("logs") / f"morning-{time.strftime('%Y%m%d-%H%M')}.png"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), image)
        good(f"picture of the table: {out}")
        last = Path("logs/end-of-day-2026-12-25.png")
        if last.exists():
            orb, bf = cv2.ORB_create(3000), cv2.BFMatcher(cv2.NORM_HAMMING, True)
            (k0, d0), (k1, d1) = (orb.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for i in (cv2.imread(str(last)), image))
            m = sorted(bf.match(d0, d1), key=lambda m: m.distance)[:400]
            p, q = (np.float32([k[i].pt for i in idx]) for k, idx in ((k0, [x.queryIdx for x in m]), (k1, [x.trainIdx for x in m])))
            H, same = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            mid = np.array([640.0, 420.0, 1.0])
            moved = float(np.linalg.norm(H @ mid - mid[:2])) if H is not None else 99.0
            good(f"overhead camera where it was ({moved:.1f} px)") if moved < 2.5 else fix(
                f"the overhead camera or the table moved ({moved:.0f} px)", "tell Claude before anything moves")
        else:
            print("  ?       overhead camera: no older picture on this laptop to see whether it moved. The build checks it itself, "
                  "but only while the plate is empty", flush=True)
        if len(done) < 2:                                 # one small brick doesn't show
            from urcell.stock import out_of_place
            if shift is None:
                fix("the white plate isn't in clear, empty view", "take everything off the plate, or say with --on which bricks of the design are on it")
            elif out_of_place(shift):
                fix(f"the plate is {shift[0] * 1000:.0f} mm from where it was calibrated", "don't build: camera, table or plate was moved; calibrate again")
            else:
                good(f"plate empty and where it should be ({shift[0] * 1000:.1f} mm)")
        seen = merged([cell.bricks(i, joints) for i in images])
        design, who = load_shared(plan)
        for n in ("left", "right"):
            need = collections.Counter((b.colour, b.size) for b, w in [x for k, x in enumerate(zip(design, who)) if k not in done] if w == n)
            have = collections.Counter((s.colour, tuple(s.studs)) for s in seen if (s.xy[0] > 0.257) == (n == "left"))
            for (colour, size), k in sorted(need.items()):
                h, name = have[colour, size], f"{colour} {size[1]}x{size[0]}"
                good(f"{n} side: {h} {name} loose, {k} needed") if h >= k else fix(
                    f"{n} side: only {h} {name} loose in view, {k} needed", f"lay {k - h} more {name} on the {n} arm's side (or an arm hides them)")
                if h == k:
                    print(f"  NOTE    {n} side: no spare {name}. If one falls and can't be picked up, a person has to help; lay one more there", flush=True)
    return todo


if __name__ == "__main__":
    sys.exit(main())
