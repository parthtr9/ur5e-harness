"""./ur commands for seeing and grasping: calibrate, solve, touch, locate, pick, gripper."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime

import numpy as np

from .arm import Arm, ArmError, LimitError, open_arm

OVERHEAD = "100000000001"        # D455 above the table
HINTS = ("straight above the board", "tilt it left", "tilt it right", "tilt it toward you", "tilt it away from you",
         "twist the wrist 45 deg", "twist the other way, tilted", "lower and closer, tilted", "from the far side, tilted",
         "twist 90 deg, tilted")


def _real(sim: bool) -> None:
    if sim:
        raise ArmError("this command needs the real cameras and gripper; it has no --sim version")


def _confirm(prompt: str, yes: bool = False) -> bool:
    from .cli import _confirm as ask
    return ask(prompt, yes)


def _others_parked(cfg, name: str) -> None:
    """The path checks assume every other arm is at its home. An arm with no home saved isn't checked."""
    from .poses import REAL_FILE, PoseStore
    poses = PoseStore(REAL_FILE)
    for other in cfg.arms:
        if other == name or "home" not in poses.names(other):
            continue
        with open_arm(other, sim=False, config=cfg) as arm:
            off = float(np.degrees(np.abs(arm.joints() - poses.get(other, "home")).max()))
        if off > 2.0:
            raise ArmError(f"{other} isn't at its home (off by {off:.0f} deg). Run: ur go home {other}")


def _beep(good: bool = True) -> None:
    if sys.platform == "win32":
        import winsound
        winsound.Beep(1200 if good else 400, 150)


def _tcp_offset(arm: Arm) -> np.ndarray:
    from .geometry import from_pose
    from .rtde_probe import read_once
    return from_pose(read_once(arm.host, ["tcp_offset"])["tcp_offset"])


class Stillness:
    """True once the arm has been at rest for hold seconds."""

    def __init__(self, arm: Arm, hold: float = 0.8):
        self.arm, self.hold, self.since, self.q = arm, hold, time.monotonic(), arm.joints()

    def __call__(self) -> bool:
        q = self.arm.joints()
        if np.max(np.abs(self.arm.rx.getActualQd())) > 0.004 or np.max(np.abs(q - self.q)) > 0.0007:
            self.since, self.q = time.monotonic(), q
        return time.monotonic() - self.since > self.hold


def _show(image, lines, good=True) -> int:
    import cv2
    im = image.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 14 + 34 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(im, s, (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 255, 80) if good else (60, 170, 255), 2)
    cv2.imshow("ur", im)
    return cv2.waitKey(1) & 0xFF


# --------------------------------------------------------------------------- calibrate


def cmd_calibrate(cfg, a, sim: bool) -> int:
    """The standard routine, unless --check, --by-hand or --auto asks for one part."""
    _real(sim)
    for name in a.arms:
        cfg.arm(name)
    if a.check:
        from .routine import check
        return 0 if check(cfg) else 1
    if not a.auto and not a.by_hand:
        from .routine import run
        return run(cfg, a.arms, a.speed, a.yes)
    if len(a.arms) != 1:
        raise ArmError("name one arm with --by-hand or --auto")
    a.arm = a.arms[0]
    return _calibrate_one(cfg, a)


def _calibrate_one(cfg, a) -> int:
    import cv2
    from .calibration import DIR, View, is_new_view, save_view
    from .geometry import from_pose, inverse
    from .vision import Camera, VisionError, find_board
    c = cfg.arm(a.arm)
    if not c.camera:
        raise ArmError(f"set arms.{a.arm}.camera in arms.yaml")
    if a.auto:
        return _auto(cfg, a, c)
    print(f"Calibrating {a.arm}. This program only watches; it sends the arm nothing.\n"
          "  1. Tape the board down flat. It must not move until this finishes.\n"
          "  2. Hold the freedrive button on the pendant and move the wrist so the camera sees the board,\n"
          "     about 30 to 60 cm away. Let go of the button and hands off until it beeps, then the next angle.\n"
          "  3. Tilt a lot between views (20 to 40 deg, every direction). Tilt matters more than position.\n"
          "In the window: q finishes early, Esc gives up.")
    folder = DIR / f"{a.arm}-views" / datetime.now().strftime("%Y%m%d-%H%M%S")
    views, last = [], ""
    try:
        with open_arm(a.arm, sim=False, config=cfg) as arm, Camera(c.camera) as cam:
            T_tf = inverse(_tcp_offset(arm))
            folder.mkdir(parents=True)
            (folder / "optics.json").write_text(json.dumps(cam.optics.dict()), encoding="utf-8")
            still = Stillness(arm)
            while len(views) < a.views:
                T = from_pose(arm.tcp_pose()) @ T_tf
                fresh = is_new_view(T, [v.T_base_flange for v in views])
                image = cam.latest()
                if fresh and still():
                    q = arm.joints()
                    image = cam.frame()
                    T = from_pose(arm.tcp_pose()) @ T_tf
                    try:
                        s = find_board(image, cam.optics, min_corners=16)
                        if still() and np.max(np.abs(arm.joints() - q)) < 0.0005:
                            save_view(folder, len(views), image, T, q)
                            views.append(View(T, s.ids, s.uv))
                            last = f"captured {len(views)} ({len(s.ids)} corners)"
                            _beep()
                    except VisionError as e:
                        last = str(e)
                state = "MOVE to a new angle" if not fresh else "let go, hands off..."
                key = _show(image, [f"{len(views)}/{a.views}  {state}", f"next: {HINTS[len(views) % len(HINTS)]}", last], fresh)
                if key == 27:
                    print("gave up; nothing changed")
                    return 1
                if key == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()
    return _solve(cfg, a.arm, folder, overhead=True)


def _auto(cfg, a, c) -> int:
    """The arm takes the views itself: --auto wiggle, then --auto views."""
    from .autocal import AutoViews, Workspace, bench_frame, candidates, choose_route, zones_for
    from .calibration import DIR, load_views, save_view, solve
    from .geometry import inverse
    from .kinematics import flange_pose
    from .vision import Camera, Optics, find_board_steady
    _others_parked(cfg, a.arm)
    root = DIR / f"{a.arm}-auto"
    if a.auto == "wiggle":
        folder = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    else:
        runs = sorted(p.parent for p in root.glob("*/optics.json"))
        if not runs:
            raise ArmError("run it with --auto wiggle first")
        folder = runs[-1]
        optics = Optics.load(json.loads((folder / "optics.json").read_text(encoding="utf-8")))
        first = solve(load_views(folder, optics), optics)
        with Camera(OVERHEAD) as over:
            time.sleep(1.0)
            seen = find_board_steady(over, first.corners)
        pole = (inverse(bench_frame(first.T_base_board)) @ first.T_base_board @ inverse(seen.T_cam_board))[:2, 3]
        print(f"overhead camera pole at ({pole[0] * 1000:.0f}, {pole[1] * 1000:.0f}) mm from the board's corner")
        with open_arm(a.arm, sim=False, config=cfg) as arm:
            q0 = arm.joints()
        ws = Workspace(first.T_flange_cam, first.T_base_board, zones_for(first.T_base_board, pole), q0, c.tool_length)
        why = ws.problem(q0, q0)
        if why:
            raise ArmError(f"where the arm is now is already {why}")
        views = candidates(ws, optics)
        route = choose_route(ws, views, a.views, q0)
        z = [inverse(bench_frame(first.T_base_board)) @ flange_pose(q) for stops in route for q in stops]
        print(f"{len(views)} allowed views, {len(route)} chosen; every path checked")
        if len(route) < 10:
            raise ArmError("too few safe views from here. Freedrive the arm to about 60 cm above the board and retry")
        print("  flange stays within x {:.0f}..{:.0f}, y {:.0f}..{:.0f}, height {:.0f}..{:.0f} mm".format(
            *(f([T[k, 3] * 1000 for T in z]) for k in range(3) for f in (min, max))))
        if a.plan_only:
            return 0
    if not _confirm(f"{a.arm} will move by itself at {a.speed:g} rad/s. Area clear, hand on the e-stop?", a.yes):
        return 1
    with Camera(c.camera) as cam, open_arm(a.arm, control=True, sim=False, config=cfg) as arm:
        if a.auto == "wiggle":
            folder.mkdir(parents=True)
            (folder / "optics.json").write_text(json.dumps(cam.optics.dict()), encoding="utf-8")
        count = [len(list(folder.glob("[0-9][0-9].png")))]

        def on_view(image, v, q):
            save_view(folder, count[0], image, v.T_base_flange, q)
            count[0] += 1
            print(f"  captured ({len(v.ids)} corners)", flush=True)
        auto = AutoViews(arm, cam, _tcp_offset(arm), on_view, a.speed, log=lambda s: print(s, flush=True))
        if a.auto == "views":
            auto.run(ws, route)
        else:
            auto.wiggle()
    if a.auto == "views":
        return _solve(cfg, a.arm, folder, overhead=True)
    with_optics = Optics.load(json.loads((folder / "optics.json").read_text(encoding="utf-8")))
    s = solve(load_views(folder, with_optics), with_optics)
    t = s.T_flange_cam[:3, 3] * 1000
    print(f"first solution: camera at ({t[0]:.0f}, {t[1]:.0f}, {t[2]:.0f}) mm +- {s.camera_std_mm:.1f} on the flange, "
          f"{s.rms_px:.2f} px, table error {s.table_error_mm:.1f} mm")
    return 0


def cmd_solve(cfg, a, sim: bool) -> int:
    from .calibration import DIR, CalibrationError
    runs = sorted((DIR / f"{a.arm}-views").glob("*/optics.json"))
    if not runs:
        raise CalibrationError(f"no saved views for {a.arm}. Run: ur calibrate {a.arm}")
    return _solve(cfg, a.arm, runs[-1].parent, overhead=False)


def _solve(cfg, name: str, folder, overhead: bool) -> int:
    from .calibration import GOOD_MM, Calibration, CalibrationError, load_views, solve
    from .geometry import inverse
    from .vision import BOARD, Camera, Optics, VisionError, find_board_steady
    from dataclasses import replace
    c = cfg.arm(name)
    optics = Optics.load(json.loads((folder / "optics.json").read_text(encoding="utf-8")))
    s = solve(load_views(folder, optics), optics)
    t = s.T_flange_cam[:3, 3] * 1000
    print(f"\n{len(s.used)} views from {folder.name}, {s.rms_px:.2f} px, lens model '{s.lens}'\n"
          f"  camera on the flange: ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm +- {s.camera_std_mm:.2f}\n"
          f"  board height in the base frame: {s.T_base_board[2, 3] * 1000:.1f} mm, "
          f"tilt {np.degrees(np.arccos(min(1, abs(s.T_base_board[2, 2])))):.2f} deg\n"
          f"  board's taped sheets out of line by up to "
          f"{1000 * np.linalg.norm(s.corners - BOARD.corners, axis=1).max():.1f} mm (corrected for)\n"
          f"  error locating points on the table, views left out of the fit: {s.table_error_mm:.2f} mm (95%)")
    if abs(s.board_scale - 1) > 0.004:
        print(f"  warning: the board looks {100 * (s.board_scale - 1):+.1f}% off its nominal size. "
              "Measure 8 squares with a ruler: they should be 400 mm")
    try:
        old = Calibration.load(name)
    except CalibrationError:
        old = None
    cal = Calibration(name, c.serial or "", c.camera, replace(optics, lens=s.lens), s.T_flange_cam, s.T_base_board,
                      s.table_error_mm, tip=old.tip if old else None, overhead=old.overhead if old and not overhead else None, corners=s.corners)
    if overhead:
        try:
            with Camera(OVERHEAD) as cam:
                time.sleep(1.0)
                seen = find_board_steady(cam, s.corners)
                cal.overhead = dict(camera=OVERHEAD, optics=cam.optics, T_base_cam=s.T_base_board @ inverse(seen.T_cam_board))
                print(f"  overhead camera registered from {len(seen.ids)} corners")
        except VisionError as e:
            print(f"  overhead camera skipped: {e}. Picks will start from the wrist camera's view")
    ok = s.table_error_mm <= GOOD_MM
    print(f"saved {cal.save()}\n" + (f"GOOD. Next: ur touch {name}" if ok else
          f"NOT GOOD ENOUGH for a pick (needs {GOOD_MM:.0f} mm). Repeat with more tilt between views"))
    return 0 if ok else 1


# --------------------------------------------------------------------------- touch


def cmd_touch(cfg, a, sim: bool) -> int:
    _real(sim)
    if a.auto:
        return _auto_touch(cfg, a)
    from .calibration import Calibration
    from .console import enter_pressed
    from .geometry import from_pose, inverse
    cal = Calibration.load(a.arm)
    up = cal.T_base_table[:3, 2]
    origin = cal.T_base_table[:3, 3]
    print("Measures how far the fingertips are from the flange. This program only watches.\n"
          "Freedrive the arm until the fingertips just rest on the bare table, gripper pointing straight down\n"
          "(tilt under 3 deg), then press Enter. Three times, turning the wrist between them. Ctrl-C quits.")
    lengths = []
    with open_arm(a.arm, sim=False, config=cfg) as arm:
        T_tf = inverse(_tcp_offset(arm))
        while len(lengths) < 3:
            while not enter_pressed(0.1):
                T = from_pose(arm.tcp_pose()) @ T_tf
                tilt = np.degrees(np.arccos(np.clip(-T[:3, 2] @ up, -1, 1)))
                sys.stdout.write(f"\r  touch {len(lengths) + 1}/3   tilt {tilt:5.1f} deg   ")
                sys.stdout.flush()
            T = from_pose(arm.tcp_pose()) @ T_tf
            tilt = np.degrees(np.arccos(np.clip(-T[:3, 2] @ up, -1, 1)))
            if tilt > 3.0:
                print(f"\n  tilted {tilt:.1f} deg; straighten it and try again")
                continue
            lengths.append(float((T[:3, 3] - origin) @ up / -(T[:3, 2] @ up)))
            print(f"\n  {lengths[-1] * 1000:.1f} mm")
    spread = 1000 * (max(lengths) - min(lengths))
    length = float(np.median(lengths))
    if spread > 2.0 or not 0.08 < length < 0.45:
        raise ArmError(f"touches gave {[round(x * 1000, 1) for x in lengths]} mm; they should agree within 2 mm. Nothing saved")
    return _save_tip(cfg, a, cal, length, spread)


def _save_tip(cfg, a, cal, length: float, spread: float) -> int:
    cal.tip = np.array([0.0, 0.0, length])         # on the flange axis: the adapter centres the gripper
    print(f"fingertips {length * 1000:.1f} mm past the flange (spread {spread:.1f} mm) -> {cal.save()}")
    if length > cfg.arm(a.arm).tool_length:
        print(f"IMPORTANT: raise arms.{a.arm}.tool_length to {length + 0.005:.3f} in arms.yaml (floor check)")
    return 0


def _auto_touch(cfg, a) -> int:
    """The arm closes its jaws and touches the board three times."""
    from .autocal import Workspace, bench_frame, zones_for
    from .calibration import Calibration, CalibrationError
    from .geometry import inverse
    from .gripper import Gripper
    from .touch import LIMITS, Toucher, accept, plan
    _others_parked(cfg, a.arm)
    c, cal = cfg.arm(a.arm), Calibration.load(a.arm)
    if not cal.overhead:
        raise CalibrationError("the overhead camera isn't registered, so its pole can't be avoided")
    pole = (inverse(bench_frame(cal.T_base_board)) @ cal.overhead["T_base_cam"])[:2, 3]
    with open_arm(a.arm, sim=False, config=cfg) as arm:
        _check_cal(arm, cal)
        q0 = arm.joints()
    ws = Workspace(cal.T_flange_cam, cal.T_base_board, zones_for(cal.T_base_board, pole), q0, c.tool_length, LIMITS, np.radians(100))
    if ws.problem(q0, q0):
        raise ArmError(f"where the arm is now is {ws.problem(q0, q0)}. Run: ur go cal_start {a.arm}")
    route = plan(ws, cal)
    print(f"{len(route)} touch spots on the board, {sum(map(len, route))} checked moves", flush=True)
    if a.plan_only:
        return 0
    if not _confirm(f"{a.arm} will close its jaws and touch the board. Area clear, hand on the e-stop?", a.yes):
        return 1
    with Gripper(c.gripper) as g, open_arm(a.arm, control=True, sim=False, config=cfg) as arm:
        print(f"jaws closed: {g.grasp()}", flush=True)
        lengths = Toucher(arm, cal, _tcp_offset(arm), a.speed, log=lambda s: print(s, flush=True)).run(ws, route)
        g.open()
        print(f"jaws open: {g.state()}", flush=True)
    return _save_tip(cfg, a, cal, accept(lengths), 1000 * (max(lengths) - min(lengths)))


# --------------------------------------------------------------------------- locate, pick, gripper


def _check_cal(arm: Arm, cal) -> None:
    if arm.cfg.serial and cal.arm_serial != arm.cfg.serial:
        raise ArmError(f"calibration/{arm.name}.json belongs to controller {cal.arm_serial}, not {arm.cfg.serial}")


def cmd_locate(cfg, a, sim: bool) -> int:
    _real(sim)
    from .calibration import Calibration
    from .pick import Picker, describe
    from .vision import Camera, VisionError
    cal = Calibration.load(a.arm)
    with open_arm(a.arm, sim=False, config=cfg) as arm:
        _check_cal(arm, cal)
        found = 0
        for name in ("overhead", "wrist"):
            if name == "overhead" and not cal.overhead:
                continue
            try:
                with Camera(cal.overhead["camera"] if name == "overhead" else cal.camera) as cam:
                    time.sleep(1.0)
                    p = Picker(arm, cam, None, cal, _tcp_offset(arm), lambda _: False, overhead=cam)
                    b = p.see_overhead() if name == "overhead" else p.see_wrist()
                base = (cal.T_base_table @ np.r_[b.center, 0, 1])[:3] * 1000
                print(f"{name:9} {describe(b)}\n          in {a.arm}'s base frame: ({base[0]:.1f}, {base[1]:.1f}, {base[2]:.1f}) mm")
                found += 1
            except VisionError as e:
                print(f"{name:9} {e}")
    return 0 if found else 1


def _pick_workspace(cal, q0):
    from .autocal import Workspace, bench_frame, zones_for
    from .geometry import inverse
    pole = (inverse(bench_frame(cal.T_base_board)) @ cal.overhead["T_base_cam"])[:2, 3]
    return Workspace(cal.T_flange_cam, cal.T_base_board, zones_for(cal.T_base_board, pole, clearance=0.06), q0, float(cal.tip[2]),
                     np.radians([60, 60, 130, 110, 100, 170]), np.radians(140))


def cmd_pick(cfg, a, sim: bool) -> int:
    _real(sim)
    from contextlib import ExitStack
    from .calibration import Calibration
    from .gripper import Gripper
    from .pick import Picker
    from .vision import Camera
    _others_parked(cfg, a.arm)
    cal = Calibration.load(a.arm)
    c = cfg.arm(a.arm)
    if cal.tip is None:
        raise ArmError(f"the fingertip position is unknown. Run: ur touch {a.arm} --auto")
    if cal.tip[2] > c.tool_length:
        raise ArmError(f"raise arms.{a.arm}.tool_length to {cal.tip[2] + 0.005:.3f} first; the floor check relies on it")
    with ExitStack() as st:
        cam = st.enter_context(Camera(cal.camera))
        over = st.enter_context(Camera(cal.overhead["camera"])) if cal.overhead else None
        grip = st.enter_context(Gripper(c.gripper))
        arm = st.enter_context(open_arm(a.arm, control=True, sim=False, config=cfg))
        _check_cal(arm, cal)
        ws = _pick_workspace(cal, arm.joints()) if cal.overhead else None
        p = Picker(arm, cam, grip, cal, _tcp_offset(arm), lambda s: _confirm(s, a.yes), overhead=over, workspace=ws,
                   joint_speed=a.speed)
        r = p.pick()
        print(f"PICKED UP: holding the brick, jaws at {r.jaw_position}/1000.")
        if a.put_back or a.shift:
            p.place(tuple(x / 1000 for x in a.shift or (0, 0)))
            print("put down.")
    return 0


def cmd_handover(cfg, a, sim: bool) -> int:
    """One arm picks the brick up and gives it to the other."""
    _real(sim)
    from contextlib import ExitStack
    from pathlib import Path
    from .arm import open_cell
    from .calibration import Calibration, away_from_camera
    from .gripper import Gripper
    from .handover import Handover, Planner
    from .pick import Picker
    from .poses import REAL_FILE, PoseStore
    from .vision import Camera
    names = list(cfg.arms)
    if a.giver not in names or len(names) != 2:
        raise ArmError(f"--from must be one of {', '.join(names)}")
    order = [a.giver, next(n for n in names if n != a.giver)]
    cals, poses = {n: Calibration.load(n) for n in order}, PoseStore(REAL_FILE)
    homes, starts = ({n: poses.get(n, p) for n in order} for p in ("home", "cal_start"))
    for n in order:
        if cals[n].tip is None or not cals[n].overhead:
            raise ArmError(f"{n} isn't fully calibrated. Run: ur calibrate {n}")
    with ExitStack() as st:
        cell = st.enter_context(open_cell(order, control=not a.plan_only, sim=False, config=cfg))
        for n in order:
            _check_cal(cell[n], cals[n])
            if np.abs(cell[n].joints() - homes[n]).max() > np.radians(2):
                raise ArmError(f"{n} isn't at home. Run: ur go home {n}")
        over = st.enter_context(Camera(OVERHEAD))
        wrist = None if a.plan_only else st.enter_context(Camera(cals[order[0]].camera))
        guard = cell[order[0]].guard
        if guard is None:
            from types import SimpleNamespace
            from .collision import Scene
            if not a.plan_only:
                raise ArmError("a handover needs the collision guard (is URCELL_GUARD=0 set?)")
            guard = SimpleNamespace(scene=Scene.load(cfg))
        pickers = {}
        for n in order:
            grip = None if a.plan_only else st.enter_context(Gripper(cfg.arm(n).gripper))
            if grip and not grip.state().initialized:
                raise ArmError(f"{n}'s gripper needs starting up: ur gripper {n} init")
            pickers[n] = Picker(cell[n], wrist if n == order[0] else None, grip, cals[n], _tcp_offset(cell[n]), lambda s: True,
                                overhead=over, workspace=_pick_workspace(cals[n], starts[n]), joint_speed=a.speed,
                                log=lambda s: print(s, flush=True))
        folder = Path(a.photos) if a.photos else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

        def photo(name):
            if folder:
                import cv2
                cv2.imwrite(str(folder / f"{name}.png"), over.frame())
        length = pickers[order[0]].measure()
        planner = Planner(guard.scene, {n: away_from_camera(cals[n].T_flange_cam) for n in order}, starts, homes,
                          {n: (cfg.arm(n).min_height or 0.0, cfg.arm(n).tool_length) for n in order}, length)
        h = Handover(pickers[order[0]], pickers[order[1]], planner, guard, a.speed, lambda s: print(s, flush=True), photo)
        h.rehearse()
        if a.plan_only:
            return 0
        if not _confirm(f"{order[0]} will pick up the brick and give it to {order[1]}. Area clear, hand on the e-stop?", a.yes):
            return 1
        h.run()
        print(f"HANDED OVER: {order[0]} -> {order[1]}, brick on {order[1]}'s side, both arms home.")
    return 0


def cmd_build(cfg, a, sim: bool) -> int:
    """Build a design out of loose 2x4 bricks on the taped baseplate. Looks once, at the start; a run that stopped goes on
    from what it had seen and done."""
    _real(sim)
    from contextlib import ExitStack
    from . import keep_going
    from .collision import Scene
    from .studs import Seen
    from .build import HOVER, Builder, Notes, build_start, learned_offset, load_design, plate_grid, rehearse, save_plate
    from .calibration import Calibration
    from .gripper import Gripper
    from .pick import Picker
    from .poses import REAL_FILE, PoseStore
    from .routine import transit
    from .vision import Camera
    bricks = load_design(a.design)
    if a.done is not None and not 0 <= a.done < len(bricks):
        raise ArmError(f"--done must be 0 to {len(bricks) - 1}")
    cal = Calibration.load(a.arm)
    if cal.tip is None or not cal.overhead:
        raise ArmError(f"{a.arm} isn't fully calibrated. Run: ur calibrate {a.arm}")
    _others_parked(cfg, a.arm)
    plate, z = plate_grid(cal)
    if not a.plan_only and not keep_going.is_worker():
        if not _confirm(f"{a.arm} will press bricks onto the plate, and go on by itself a few seconds after a broken link. "
                        "Area clear, hand on the e-stop?", a.yes):
            return 1
        args = [x for x in ("--look" if a.look else "", "-y") if x] + ["--arm", a.arm, "--bricks", str(a.bricks), "--speed", str(a.speed)]
        args += ["--done", str(a.done)] if a.done is not None else []
        return keep_going.run([sys.executable, "-u", "-m", "urcell", "build", a.design, *args], [cfg.arm(a.arm).host(False)])
    if keep_going.is_worker():
        keep_going.watch_links()
    notes = Notes(a.arm, cal, bricks)
    if keep_going.started_again():                        # what the first try saw and did counts, whatever it was told
        known = notes.load()
        if not known and not notes.fresh():               # done already, or lost: never build a second one unasked
            raise ArmError("there is nothing to go on with; not starting a new build by itself")
    else:
        known = not a.look and notes.load() and a.done in (None, notes.done)
        if not known and not a.plan_only:
            notes.begin()
    if known:
        print(f"going on after brick {notes.done}, from what was seen before (--look looks again)", flush=True)
    else:
        notes = Notes(a.arm, cal, bricks)
        notes.done = a.done or 0
    last = min(len(bricks), notes.done + a.bricks)
    start = build_start(PoseStore(REAL_FILE), a.arm)
    ws = _pick_workspace(cal, start)
    if (scene := Scene.load(cfg)) is not None:
        ws.own = scene.alone(a.arm)
    with open_arm(a.arm, sim=False, config=cfg) as arm:
        q, low = arm.joints(), False
        if known:                                         # over the table, or stopped halfway down: go_on goes up first
            b = Builder(Picker(arm, None, None, cal, _tcp_offset(arm), lambda s: False), plate, z)
            low = b.height() < notes.plate_z + HOVER
    if not known:
        with Gripper(cfg.arm(a.arm).gripper) as grip:
            if Builder.has_brick(grip.state()):
                raise ArmError(f"{a.arm} is holding a brick. Take it out first: ur gripper {a.arm} open")
        seen_above = _loose_from_above(cfg, a, cal, plate, last - notes.done, {d.colour for d in bricks}, {d.size for d in bricks})
        roughs = [s.xy for s in seen_above]
    if not a.plan_only and not low and (not known or ws.problem(q, q)):
        transit(cfg, a.arm, "build_start" if "build_start" in PoseStore(REAL_FILE).names(a.arm) else "cal_start", a.speed)
    with ExitStack() as st:
        arm = st.enter_context(open_arm(a.arm, control=not a.plan_only, sim=False, config=cfg))
        _check_cal(arm, cal)
        cam = None if a.plan_only else st.enter_context(Camera(cal.camera))
        grip = None if a.plan_only else st.enter_context(Gripper(cfg.arm(a.arm).gripper))
        p = Picker(arm, cam, grip, cal, _tcp_offset(arm), lambda s: True, workspace=ws, joint_speed=a.speed,
                   log=lambda s: print(s, flush=True))
        b = Builder(p, plate, z, learned_offset(a.arm))
        b.built = list(bricks[:notes.done])
        b.seen = [Seen(x.center, x.colour, x.yaw, x.studs) for x in notes.loose] if known else seen_above
        if known:
            b.grid, b.plate_z = notes.grid, notes.plate_z
            on = notes.hand is not None and notes.hand[0] == "let go"
            left = bricks[notes.done + on:]
            if len(notes.loose) < last - notes.done - on:
                raise ArmError("not enough loose bricks were seen last time. Add some and use --look")
            rehearse(b, left[:len(notes.loose)], [x.center for x in notes.loose])
        else:
            todo = bricks[notes.done:]                    # find one for every brick of the design, if there are that many
            try:
                chosen = rehearse(b, todo, roughs)
            except LimitError:
                todo = bricks[notes.done:last]
                chosen = rehearse(b, todo, roughs)
            spare = [r for k, r in enumerate(roughs) if k not in chosen]
            roughs = [roughs[k] for k in chosen]
            turn, dist, same = b.one_view(todo[0], roughs)
            print(f"every grip and place is in reach; {'one camera angle sees everything' if same else 'it takes several camera angles'} "
                  f"({turn} deg, {dist * 1000:.0f} mm)", flush=True)
        if a.plan_only:
            return 0
        t0 = time.monotonic()
        if not known:
            seen = b.look_round(todo[0], roughs, spare)
            notes.loose = [seen[k] for k in rehearse(b, todo, [x.center for x in seen])]
            notes.grid, notes.plate_z = b.grid, b.plate_z
            notes.save()
            save_plate(felt={**_plate("felt"), a.arm: b.plate_z})
            print(f"looked at the plate and {len(roughs)} bricks in {time.monotonic() - t0:.0f} s", flush=True)

        def note(state, T):
            if state == "let go":
                notes.loose.pop(0)                        # that one is used up
            notes.hand = (state, T) if state else None
            if state is None:
                notes.done += 1
            notes.save()
        b.note = note
        if known:
            b.rise()
        while notes.done < last:
            n, began = notes.done, time.monotonic()
            print(f"--- brick {n + 1} of {len(bricks)}", flush=True)
            if notes.hand:
                r = b.go_on(bricks[n], notes.hand, notes.loose[0] if notes.hand[0] == "held" else None)
            else:
                r = b.place(bricks[n], notes.loose[0])
            save_plate(learned={**_plate("learned"), a.arm: b.learned.tolist()})
            print(f"BRICK {n + 1} IS ON: top {r.height_error * 1000:+.1f} mm, {time.monotonic() - began:.0f} s ("
                  + ", ".join(f"{k} {v:.1f}" for k, v in b.laps.items()) + ")", flush=True)
        print(f"{last} of {len(bricks)} bricks are on; {time.monotonic() - t0:.0f} s in all", flush=True)
    if notes.done == len(bricks):
        notes.forget()
    transit(cfg, a.arm, "home", a.speed)
    return 0


def _loose_from_above(cfg, a, cal, plate, needed: int, wanted, sizes) -> list:
    """(Rough place, colour) of what looks like loose bricks on the table, nearest to the plate first."""
    from .geometry import inverse
    from .pick import Picker
    from .routine import transit
    from .studs import coloured_bricks
    from .vision import Camera
    if not a.plan_only:
        transit(cfg, a.arm, "home", a.speed)              # out of the overhead camera's view
    with Camera(cal.overhead["camera"]) as over:
        time.sleep(1.0)
        seen = coloured_bricks(over.frame(), cal.overhead["optics"], inverse(cal.T_base_table) @ cal.overhead["T_base_cam"], wanted, sizes)
    on_table, middle = Picker(None, None, None, cal, np.eye(4), lambda s: False).on_table, plate.at(15.5, 15.5)
    away = sorted((b for b in seen if on_table(b[0]) and np.linalg.norm(b[0] - middle) > 0.15), key=lambda b: np.linalg.norm(b[0] - middle))
    print(f"{len(away)} things on the table look like loose bricks, {needed} needed", flush=True)
    if len(away) < needed:
        raise ArmError("not enough loose bricks in view")
    return away


def _plate(what: str) -> dict:
    from .build import PLATE_FILE
    return json.loads(PLATE_FILE.read_text(encoding="utf-8")).get(what, {})


def cmd_gripper(cfg, a, sim: bool) -> int:
    _real(sim)
    from .gripper import Gripper
    c = cfg.arm(a.arm)
    if not c.gripper:
        raise ArmError(f"set arms.{a.arm}.gripper in arms.yaml")
    with Gripper(c.gripper) as g:
        if a.action != "status":
            if not _confirm(f"{a.action} {a.arm}'s jaws? Keep fingers clear.", a.yes):
                return 1
            {"init": g.initialize, "open": g.open, "close": g.grasp}[a.action]()
        print(f"{a.arm}: {g.state()}")
    return 0


def cmd_guard(cfg, a, sim: bool) -> int:
    """Watch both arms and stop them before they hit each other or the pole."""
    _real(sim)
    from .collision import Others, Scene, draw, patrol
    if not a.once and not a.picture:
        print("Watching. Stops both arms if they are about to hit each other, the pole or their own tool. Ctrl-C ends it.")
        return 1 if patrol(cfg, a.seconds) else 0
    scene = Scene.load(cfg)
    if scene is None:
        raise ArmError("the collision map needs every arm calibrated: ur calibrate")
    others = Others(cfg, list(scene.bases))
    try:
        time.sleep(0.1)
        joints = {n: q for n, (q, _) in others.state().items()}
    finally:
        others.close()
    print(f"closest: {scene.nearest(joints)}")
    g, label, own = scene.gaps(joints)
    for what, pick in (("arm to arm", [not o and " and the " not in s for s, o in zip(label, own)]),
                       ("arm to pole or overhead camera", [" and the " in s for s in label])):
        k = int(np.argmin(np.where(pick, g[0], np.inf)))
        print(f"  {what}: {label[k]} {g[0, k] * 1000:.0f} mm apart")
    if a.picture:
        import cv2
        from .calibration import Calibration
        from .vision import Camera
        name = next(n for n in scene.bases if Calibration.load(n).overhead)
        cal = Calibration.load(name)
        with Camera(OVERHEAD) as cam:
            image = cam.frame()
        cv2.imwrite(a.picture, draw(scene, joints, image, scene.bases[name] @ cal.overhead["T_base_cam"], cal.overhead["optics"]))
        print(f"map drawn over the overhead picture: {a.picture}")
    return 0


def add_commands(add) -> None:
    sp = add("guard", cmd_guard, "watch both arms and stop them before a collision, whoever drives them")
    sp.add_argument("--once", action="store_true", help="only print how close things are now")
    sp.add_argument("--picture", metavar="FILE", help="draw the collision map over the overhead picture")
    sp.add_argument("--seconds", type=float, help="stop watching after this long")
    sp = add("calibrate", cmd_calibrate, "the standard calibration: every step, one arm after the other")
    sp.add_argument("arms", metavar="ARM", nargs="*", help="default: every enabled arm")
    sp.add_argument("--check", action="store_true", help="no motion: is the saved calibration still right?")
    sp.add_argument("--by-hand", action="store_true", help="only the camera step, you guiding the wrist")
    sp.add_argument("--views", type=int, default=18)
    sp.add_argument("--auto", choices=["wiggle", "views"], help="only that camera step")
    sp.add_argument("--plan-only", action="store_true", help="with --auto views: plan and check, don't move")
    sp.add_argument("--speed", type=float, default=0.25, help="joint speed for --auto, rad/s")
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("solve", cmd_solve, "redo the calibration maths on the last saved views")
    sp.add_argument("arm", metavar="ARM")
    sp = add("touch", cmd_touch, "measure the fingertips by resting them on the table (by hand, or --auto)")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("--auto", action="store_true", help="the arm closes its jaws and touches the board itself")
    sp.add_argument("--plan-only", action="store_true", help="with --auto: plan and check, don't move")
    sp.add_argument("--speed", type=float, default=0.25, help="joint speed for --auto, rad/s")
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("locate", cmd_locate, "where the blue brick is (read-only)")
    sp.add_argument("arm", metavar="ARM")
    sp = add("pick", cmd_pick, "pick up the blue brick; asks before each move")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("--put-back", action="store_true", help="then put it down where it was")
    sp.add_argument("--shift", nargs=2, type=float, metavar=("DX", "DY"), help="put it down this many mm away")
    sp.add_argument("--speed", type=float, default=0.25, help="joint speed, rad/s")
    sp.add_argument("-y", "--yes", action="store_true", help="don't ask before each move")
    sp = add("handover", cmd_handover, "one arm picks up the blue brick and gives it to the other")
    sp.add_argument("--from", dest="giver", default="right", metavar="ARM", help="the arm that picks it up (default right)")
    sp.add_argument("--plan-only", action="store_true", help="find the brick and plan everything; no motion")
    sp.add_argument("--photos", metavar="DIR", help="save an overhead picture of every step")
    sp.add_argument("--speed", type=float, default=0.25, help="joint speed, rad/s")
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("build", cmd_build, "build a design from loose 2x4 LEGO bricks on the baseplate")
    sp.add_argument("design", metavar="FILE", help="for example designs/pyramid.yaml")
    sp.add_argument("--arm", default="left")
    sp.add_argument("--bricks", type=int, default=99, metavar="N", help="stop after this many")
    sp.add_argument("--done", type=int, metavar="N", help="the first N are already on the plate (default: as remembered, else 0)")
    sp.add_argument("--look", action="store_true", help="forget what an earlier run saw: something on the table was moved")
    sp.add_argument("--plan-only", action="store_true", help="find the bricks and check every reach; no motion")
    sp.add_argument("--speed", type=float, default=1.0, help="joint speed between the slow parts, rad/s")
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("gripper", cmd_gripper, "gripper status, start-up (init), open or close")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("action", choices=["status", "init", "open", "close"])
    sp.add_argument("-y", "--yes", action="store_true")
