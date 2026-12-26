"""The standard calibration: `ur calibrate`, for one arm or all of them, one after another.

For each arm: check everything is ready -> go to cal_start -> wiggle -> views -> fingertip
touches -> home. Then every calibrated arm is compared through the overhead camera, which
is what two-arm work depends on. If anything fails, the arm's previous calibration is kept.

`ur calibrate --check` does only the comparison: no motion, a few seconds.
"""

from __future__ import annotations

import json
import time
from argparse import Namespace
from datetime import datetime

import numpy as np

from .arm import ArmError, open_arm
from .calibration import DIR, GOOD_MM, Calibration, CalibrationError, on_plane
from .geometry import inverse
from .poses import REAL_FILE, PoseError, PoseStore

AT = np.radians(2.0)            # this close to a pose counts as being there
AGREE_MM = 4.0                  # two arms may place the same point this far apart
MOVED_MM = 4.0                  # the board this far from where it was calibrated: worth a note, no more
MOVED_PX = 1.0                  # the tabletop this far from its reference picture: the overhead camera or table moved
REFERENCE = "overhead.png"      # that picture, blank outside the tabletop
TABLE = (-0.30, 0.85, -0.46, 0.04)      # the tabletop between the arms, x and y in the bench frame, m
AREA = np.array([[0.0, 0.0], [0.45, 0.0], [0.0, -0.30], [0.45, -0.30], [0.22, -0.15], [0.55, -0.15], [-0.05, -0.15]])


# --------------------------------------------------------------------------- comparing the arms


def _to_bench(cal: Calibration) -> np.ndarray:
    from .autocal import bench_frame
    return inverse(bench_frame(cal.T_base_board)) @ cal.overhead["T_base_cam"]


def disagreement_mm(a: Calibration, b: Calibration) -> float:
    """The most two arms differ on where a point on the table is, seen by the overhead camera they share."""
    from .geometry import apply
    T = inverse(_to_bench(a))
    p = apply(T, np.column_stack([AREA, np.zeros(len(AREA))]))
    return 1000 * float(np.linalg.norm(on_plane(p / p[:, 2:], _to_bench(b)) - AREA, axis=1).max())


def moved_mm(cal: Calibration, ids: np.ndarray, uv: np.ndarray) -> float:
    """How far the board looks from where it was when this arm was calibrated."""
    from .vision import BOARD
    found = on_plane(cal.overhead["optics"].rays(uv), _to_bench(cal))
    board = BOARD.corners if cal.corners is None else cal.corners
    expect = board[np.asarray(ids)][:, :2] * [1, -1]
    return 1000 * float(np.median(np.linalg.norm(found - expect, axis=1)))


def table_only(image: np.ndarray, cal: Calibration) -> np.ndarray:
    """The image with everything but the tabletop blanked: no people, and nothing that may move but bricks and board."""
    import cv2
    from .geometry import apply
    x0, x1, y0, y1 = TABLE
    p = apply(inverse(_to_bench(cal)), np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]))
    o = cal.overhead["optics"]
    uv = p[:, :2] / p[:, 2:] * [o.fx, o.fy] + [o.cx, o.cy]
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, uv.round().astype(np.int32), 255)
    return cv2.bitwise_and(image, image, mask=mask)


def table_shift_px(before: np.ndarray, now: np.ndarray, skip: np.ndarray | None = None) -> float | None:
    """How far the wood grain moved in the image, or None if too little of it can be followed. skip: pixels of the board."""
    import cv2
    a, b = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (before, now))
    use = cv2.erode((before.max(axis=2) > 0).astype(np.uint8) * 255, np.ones((25, 25), np.uint8))
    for uv in skip if skip is not None else ():
        cv2.circle(use, tuple(int(v) for v in np.round(uv)), 60, 0, -1)
    p = cv2.goodFeaturesToTrack(a, 400, 0.005, 6, mask=use)
    if p is None:
        return None
    opt = dict(winSize=(31, 31), maxLevel=3)
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opt)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opt)
    good = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm(back - p, axis=2)[:, 0] < 0.3)
    if good.sum() < 40:
        return None
    return float(np.linalg.norm(np.median((q - p)[good, 0], axis=0)))


def judge(cals: dict[str, Calibration], ids=None, uv=None, shift_px=None) -> tuple[bool, list[str]]:
    ok, lines = True, []
    if shift_px is not None:
        ok = shift_px <= MOVED_PX
        lines.append(f"  {'ok  ' if ok else 'FAIL'}  overhead camera and table " + (f"haven't moved ({shift_px:.1f} px)" if ok else
                     f"moved ({shift_px:.1f} px)\n        fix: ur calibrate   (every arm)"))

    def say(good, text, fix=""):
        nonlocal ok
        ok = ok and good
        lines.append(f"  {'ok  ' if good else 'FAIL'}  {text}" + ("" if good or not fix else f"\n        fix: {fix}"))
    for name, c in cals.items():
        again = f"ur calibrate {name}"
        say(c.table_error_mm <= GOOD_MM, f"{name}: finds points on the table within {c.table_error_mm:.1f} mm", again)
        say(c.tip is not None, f"{name}: fingertips " + ("not measured" if c.tip is None else f"{c.tip[2] * 1000:.1f} mm past the flange"), again)
        say(bool(c.overhead), f"{name}: overhead camera " + ("registered" if c.overhead else "not registered"), again)
        if c.overhead and ids is not None:
            d = moved_mm(c, ids, uv)
            if d > MOVED_MM:
                lines.append(f"  note  the board has moved {d:.0f} mm since {name} was calibrated; that alone does no harm")
    have = [n for n in cals if cals[n].overhead]
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            d = disagreement_mm(cals[a], cals[b])
            say(d <= AGREE_MM, f"{a} and {b} agree on where things are within {d:.1f} mm", "ur calibrate   (both arms, board left alone)")
    return ok, lines


def check(cfg, renew: bool = False) -> bool:
    """Read-only: is the saved calibration still right? renew: take the reference picture again, after calibrating."""
    import cv2
    from .manip_cli import OVERHEAD
    from .vision import BOARD, Camera, VisionError, find_board_steady
    cals = {}
    for name in cfg.arms:
        try:
            cals[name] = Calibration.load(name)
        except CalibrationError as e:
            print(f"  --    {e}")
    if not cals:
        return False
    ids = uv = shift = None
    ref, file = next((c for c in cals.values() if c.overhead), None), DIR / REFERENCE
    try:
        with Camera(OVERHEAD) as cam:
            image = cam.frame()
            try:
                s = find_board_steady(cam, BOARD.corners)
                ids, uv = s.ids, s.uv
            except VisionError:
                pass                                       # the board may be put away
        if ref and (renew or not file.exists()):
            cv2.imwrite(str(file), table_only(image, ref))
            print(f"  saved the reference picture of the table, {file.name}")
        elif ref:
            before = cv2.imread(str(file))
            shift = table_shift_px(before, image, uv)
            if shift is None:
                print("  --    can't see enough of the table to tell whether the overhead camera moved. Arms at home, light on?")
    except VisionError as e:
        print(f"  --    can't tell whether anything moved: {e}")
    ok, lines = judge(cals, ids, uv, shift)
    print("\n".join(lines))
    return ok


# --------------------------------------------------------------------------- moving between saved poses


def transit(cfg, name: str, pose: str, speed: float) -> None:
    """To a saved pose by a checked path. The other arms must be at home."""
    from .autocal import AutoViews, Workspace, zones_for
    goal = PoseStore(REAL_FILE).get(name, pose)
    with open_arm(name, sim=False, config=cfg) as arm:
        q = arm.joints()
    if np.abs(q - goal).max() < AT:
        return
    try:
        cal = Calibration.load(name)
        if not cal.overhead:
            raise CalibrationError("no overhead camera")
    except CalibrationError:
        raise ArmError(f"{name} has no calibration yet to check a path with. Freedrive it to its {pose} pose "
                       f"(or save one there: ur pose save {name} {pose}) and run this again") from None
    for clearance in (0.12, 0.05):         # the smaller one lets it leave from just above a brick
        zones = zones_for(cal.T_base_board, _to_bench(cal)[:2, 3], pole_radius=0.10, ceiling=1.40, clearance=clearance)
        ws = Workspace(cal.T_flange_cam, cal.T_base_board, zones, goal, cfg.arm(name).tool_length,
                       np.radians([400] * 6), np.radians(300))
        stops = ws.connect(q, goal)
        if stops:
            break
    if stops is None:
        raise ArmError(f"no clear path for {name} to {pose}: {ws.problem(q, q) or ws.problem(goal, goal) or ws.problem(q, goal)}. "
                       "Freedrive it closer")
    print(f"{name} -> {pose}", flush=True)
    with open_arm(name, control=True, sim=False, config=cfg) as arm:
        mover = AutoViews(arm, None, np.eye(4), None, speed, log=lambda s: print(s, flush=True))
        for s in stops:
            mover.move(s)


def _away(cfg) -> list[str]:
    """Arms that have a home and aren't at it."""
    poses, out = PoseStore(REAL_FILE), []
    for name in cfg.arms:
        if "home" in poses.names(name):
            with open_arm(name, sim=False, config=cfg) as arm:
                if np.abs(arm.joints() - poses.get(name, "home")).max() > AT:
                    out.append(name)
    return out


# --------------------------------------------------------------------------- the routine


def preflight(cfg, names) -> None:
    """Everything that would stop the routine later, found before anything moves."""
    from .gripper import Gripper
    from .vision import Camera
    from .manip_cli import OVERHEAD
    bad, poses = [], PoseStore(REAL_FILE)
    for name in names:
        c = cfg.arm(name)
        for p in ("home", "cal_start"):
            if p not in poses.names(name):
                bad.append(f"{name} has no saved pose {p}: ur pose save {name} {p}")
        if not c.camera or not c.gripper:
            bad.append(f"set camera and gripper for {name} in arms.yaml")
            continue
        with open_arm(name, sim=False, config=cfg) as arm:
            if arm.robot_mode() != "RUNNING":
                bad.append(f"{name} is {arm.robot_mode()}: ur bringup {name}")
            if arm.safety_mode() != "NORMAL":
                bad.append(f"{name}'s safety is {arm.safety_mode()}: look at its pendant")
            if arm.dash.is_remote_control() is False:
                bad.append(f"{name}'s pendant is in Local: switch it to Remote")
        try:
            with Gripper(c.gripper) as g:
                g.state()
        except ArmError as e:
            bad.append(f"{name}'s gripper: {e}")
    for who, serial in [(f"{n}'s wrist", cfg.arm(n).camera) for n in names if cfg.arm(n).camera] + [("overhead", OVERHEAD)]:
        try:
            with Camera(serial):
                pass
        except ArmError as e:
            bad.append(f"{who} camera: {e}")
    if bad:
        raise ArmError("not ready, nothing has moved:\n  - " + "\n  - ".join(bad))


def one_arm(cfg, name: str, speed: float) -> None:
    from .gripper import Gripper
    from .manip_cli import _auto, _auto_touch
    file = DIR / f"{name}.json"
    before = file.read_bytes() if file.exists() else None
    step = Namespace(arm=name, views=18, plan_only=False, speed=speed, yes=True, auto="wiggle")
    done = False
    try:
        with Gripper(cfg.arm(name).gripper) as g:
            if not g.state().initialized:
                print(f"{name}'s gripper was powered off; starting it up", flush=True)
                g.initialize()
            g.open()
        transit(cfg, name, "cal_start", speed)
        _auto(cfg, step, cfg.arm(name))
        step.auto = "views"
        for last in (False, True):
            rc = _auto(cfg, step, cfg.arm(name))
            if rc == 0 and Calibration.load(name).overhead:
                break
            if last:
                raise CalibrationError(f"{name}: still not good enough after two rounds of views. Is the board flat, taped "
                                       "down and evenly lit?")
            print("one more round of views to tighten it", flush=True)
        _auto_touch(cfg, step)
        done = True
    finally:
        if not done and before is not None:
            file.write_bytes(before)
            print(f"{name}: stopped early; its previous calibration is kept", flush=True)
    transit(cfg, name, "home", speed)


def run(cfg, names, speed: float, yes: bool) -> int:
    from .manip_cli import _confirm
    names = list(names or [n for n, c in cfg.arms.items() if c.enabled])
    t0 = time.monotonic()
    print(f"Standard calibration: {', then '.join(names)}. About 6 minutes an arm.\n"
          "The board lies flat between the arms and must not move until this finishes. Nothing else on the table there.")
    preflight(cfg, names)
    away = _away(cfg)
    if len(away) > 1:
        raise ArmError(f"{' and '.join(away)} are both away from home, so no path can be checked. Bring one home by freedrive")
    if not _confirm("The arms will move by themselves. Area clear, hand on the e-stop?", yes):
        return 1
    if away and away[0] != names[0]:
        transit(cfg, away[0], "home", speed)
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        one_arm(cfg, name, speed)
    print("\n=== check ===", flush=True)
    ok = check(cfg, renew=set(names) >= {n for n, c in cfg.arms.items() if c.enabled})
    with (DIR / "history.jsonl").open("a", encoding="utf-8") as f:
        for name in names:
            c = Calibration.load(name)
            f.write(json.dumps(dict(when=datetime.now().isoformat(timespec="seconds"), arm=name, ok=ok,
                                    table_error_mm=round(c.table_error_mm, 2), tip_mm=round(float(c.tip[2]) * 1000, 2))) + "\n")
    print(f"\n{'CALIBRATED' if ok else 'NOT GOOD: see FAIL above'} ({(time.monotonic() - t0) / 60:.0f} min)")
    return 0 if ok else 1
