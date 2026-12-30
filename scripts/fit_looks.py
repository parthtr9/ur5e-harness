"""What each wrist camera gets wrong, from its own close-ups of loose bricks: `python scripts/fit_looks.py [--since 2026-12-28] [--write]`.

One picture shows up to nine bricks. The same brick, lying still, is seen at slightly different places from different sides; what that depends on is
the camera's place on the flange being off by a mm or two and half a degree. Fits seen = true + a + M f in the camera's axes (urcell.build.look_fix)
and says how far apart sightings of one brick are before and after, every session judged by a fit without it. No arm, no camera: it reads
logs/looks. Pictures of every brick come from `python -m urcell.build_two DESIGN --looks-only 2`; after a new calibration make new ones."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urcell.build import FIX_FILE, GLIMPSE, LOOKED, LOW, PATCH  # noqa: E402
from urcell.calibration import Calibration  # noqa: E402
from urcell.geometry import inverse  # noqa: E402
from urcell.studs import find_brick_2x4  # noqa: E402
from urcell.vision import VisionError  # noqa: E402


def sessions(folder: Path, since: float) -> list[list[dict]]:
    """Close-ups of one arm taken one after the other: nothing on the table moved meanwhile."""
    out = []
    for f in sorted(glob.glob(str(folder / "*.json")), key=os.path.getmtime):
        t = os.path.getmtime(f)
        if t < since:
            continue
        d, arm = json.loads(Path(f).read_text(encoding="utf-8")), os.path.basename(f).split("-")[1]
        if d["colour"] is None:
            continue
        shot = dict(t=t, arm=arm, png=f[:-5] + ".png", T=np.array(d["T"]), rough=np.array(d["rough"]), colour=d["colour"], studs=tuple(d["studs"]))
        if out and out[-1][-1]["arm"] == arm and t - out[-1][-1]["t"] < 40:
            out[-1].append(shot)
        else:
            out.append([shot])
    return [s for s in out if len(s) > 4]


def sightings(session: list[dict], optics) -> dict[int, list[tuple]]:
    """brick -> [(place seen, table <- camera)]"""
    import cv2
    bricks, out = [], defaultdict(list)
    for s in session:
        if all(np.linalg.norm(b["rough"] - s["rough"]) > 0.02 for b in bricks):
            bricks.append(s)
    for s in session:
        image = cv2.imread(s["png"])
        for k, b in enumerate(bricks):
            p = (inverse(s["T"]) @ np.r_[b["rough"], 0.01, 1])[:3]
            u, v, m = p[0] / p[2] * optics.fx + optics.cx, p[1] / p[2] * optics.fy + optics.cy, PATCH / p[2] * optics.fx
            if image is None or not (m < u < optics.width - m and m < v < optics.height * LOW):
                continue
            try:
                at = find_brick_2x4(image, optics, s["T"], b["rough"], studs=b["studs"], colour=b["colour"])
            except VisionError:
                continue
            if at.match >= GLIMPSE and np.linalg.norm(at.center - b["rough"]) < 0.012:
                out[k].append((at.center, s["T"]))
    return {k: v for k, v in out.items() if len(v) > 1}


def rows(seen: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([np.hstack([T[:2, :2], np.kron(T[:2, :2].T @ (c - T[:2, 3]), T[:2, :2]).reshape(2, 4)]) for c, T in seen])
    return X, np.array([c for c, _ in seen])


def fit(groups: list[tuple]) -> np.ndarray:
    """[a (2), M's columns (2 + 2)]. Sightings far from the others count little."""
    A = np.vstack([(X - X.mean(0)).reshape(-1, 6) for X, _ in groups])
    y, w = np.concatenate([(c - c.mean(0)).ravel() for _, c in groups]), 1.0
    for _ in range(6):
        w = np.broadcast_to(w, y.shape)
        k = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        w = np.sqrt(np.minimum(1, 0.0003 / np.maximum(np.abs(y - A @ k), 1e-6)))
    return k


def spread(groups: list[tuple], k=None) -> np.ndarray:
    out = []
    for X, c in groups:
        c = c if k is None else c - X @ k
        out += list(np.linalg.norm(c - np.median(c, 0), axis=1) * 1000)
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--looks", default=str(LOOKED), help="the folder with the close-ups")
    ap.add_argument("--since", default="2026-12-28", help="only pictures from this day on: taken with the calibration that is in use now")
    ap.add_argument("--write", action="store_true", help=f"use it from now on ({FIX_FILE.name})")
    a = ap.parse_args()
    all_, out = sessions(Path(a.looks), time.mktime(time.strptime(a.since, "%Y-%m-%d"))), {}
    for arm in ("left", "right"):
        cal = Calibration.load(arm)
        per = [[rows(v) for v in sightings(s, cal.optics).values()] for s in all_ if s[0]["arm"] == arm]
        per = [g for g in per if g]
        if len(per) < 2:
            print(f"{arm}: {len(per)} sessions with close-ups; at least 2 are needed")
            continue
        raw = np.concatenate([spread(g) for g in per])
        kept = np.concatenate([spread(g, fit([x for j, o in enumerate(per) if j != i for x in o])) for i, g in enumerate(per)])
        k = fit([x for g in per for x in g])
        say = lambda x: " / ".join(f"{p:.2f}" for p in np.percentile(x, (50, 95)))
        print(f"{arm}: {len(raw)} sightings in {len(per)} sessions; from the middle of all sightings of a brick, mm (half / 95 of 100): {say(raw)}, corrected {say(kept)}")
        if np.percentile(kept, 95) < 0.8 * np.percentile(raw, 95):
            out[arm] = dict(a=k[:2].tolist(), M=[[k[2], k[4]], [k[3], k[5]]], T_flange_cam=np.asarray(cal.T_flange_cam).tolist(),
                            sightings=len(raw), made=time.strftime("%Y-%m-%d %H:%M"))
        else:
            print(f"  {arm}: not better enough; left as it is")
    if a.write and out:
        old = json.loads(FIX_FILE.read_text(encoding="utf-8")) if FIX_FILE.exists() else {}
        FIX_FILE.write_text(json.dumps({**old, **out}, indent=1), encoding="utf-8")
        print(f"written: {FIX_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
