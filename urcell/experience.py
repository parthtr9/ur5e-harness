"""What earlier builds taught, kept from one build to the next.

    learn()    reads logs/build.log after a build and keeps one record of it in experience/builds.json (in git, unlike the log)
    lessons()  says before the next one: is this proven, which speed was best, which bricks gave trouble, what put it right

A design counts as VERIFIED only after two whole builds from an empty plate with no help from anybody, by the program as it is now.
Change the program or the design and it has to be earned again. Nothing here moves an arm or changes how one moves.

The idea of records that carry evidence, and of that rule, comes from RAX (github.com/robot-agent-exploration/rax); no code was taken."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from .config import REPO_ROOT

FILE = REPO_ROOT / "experience" / "builds.json"
PROOFS = 2                   # whole builds without help until it is verified
RUN = re.compile(r"run: (\S+) (\S+) speed (\S+) code (\S+) (build|looks)")
LINE = re.compile(r"(\d\d:\d\d:\d\d)  (.*)")
TROUBLE = re.compile(r"(left|right):\s+brick (\d+): (.*?)\. Putting it right")
ON = re.compile(r"BRICK (\d+) IS ON \((left|right)\)")
COUNT = re.compile(r"(\d+) of (\d+) bricks are on")
KINDS = [                                                 # what the log says -> what was wrong
    (r"isn't fully on|too high|mm up", "not all the way on"),
    (r"studs weren't found", "studs not found"),
    (r"get hold of it|no brick where it was put|nothing in the jaws|found it on the table|it lies on the plate|another one instead|meant for later", "lost it or couldn't grip it"),
    (r"touched something on the way down", "touched something on the way down"),
    (r"unreachable|no path", "couldn't get there"),
]
CURES = [                                                 # what the log says -> what the arm did about it
    (r"pressing both ends", "pressed both ends"),
    (r"taking it off", "took it off and put it on again"),
    (r"taking another one instead|taking one that was meant for later", "used another brick"),
    (r"found it on the table", "found it on the table"),
    (r"it lies on the plate", "went for it on the plate"),
    (r"coming down .* away from the brick beside it", "came down beside its neighbour"),
]


def kind(text: str) -> str:
    return next((k for sign, k in KINDS if re.search(sign, text)), text[:60])


def code(design: str | Path, root: Path = REPO_ROOT) -> str:
    """A fingerprint of the program and the design. Comments and line ends don't count."""
    h = hashlib.sha256()
    for f in sorted((root / "urcell").glob("*.py")):
        if f.name != Path(__file__).name:
            h.update(f.name.encode() + ast.dump(ast.parse(f.read_text(encoding="utf-8"))).encode())
    for f in (root / "arms.yaml", Path(design) if Path(design).exists() else root / design):
        h.update("\n".join(f.read_text(encoding="utf-8").splitlines()).encode())
    return h.hexdigest()[:10]


def run_line(design: str, speed: float, looks: bool = False) -> str:
    """The worker says this first, so that its log can be read later."""
    return f"run: {datetime.now():%Y-%m-%d} {Path(design).stem} speed {speed:g} code {code(design)} {'looks' if looks else 'build'}"


class _Arm:
    """What one arm is busy putting right."""

    def __init__(self):
        self.open, self.last = None, None


def _section(lines: list[str]) -> dict | None:
    """One start of the program: from its start line up to the next. None if no brick was up for building."""
    facts = next((m for x in lines if (m := RUN.search(x))), None)
    if facts is None or facts[5] == "looks":
        return None
    out = dict(design=facts[2], speed=float(facts[3]), code=facts[4], start_on=0, on=None, of=None, asked=0, again=0, matches=False, tries=[])
    at, first, arms = datetime.fromisoformat(facts[1]), None, defaultdict(_Arm)

    def close(arm: _Arm, worked: bool, brick: int | None = None) -> None:
        if arm.open:
            t, arm.open = arm.open, None
            t["brick"] = t["brick"] or brick
            out["tries"].append({**t, "did": t["did"] or ["tried again"], "worked": worked})
            arm.last = None if worked else t

    for line in lines:
        if not (m := LINE.match(line)):
            continue
        clock, text = datetime.combine(at.date(), datetime.strptime(m[1], "%H:%M:%S").time()), m[2]
        if first is not None and clock < at - timedelta(hours=12):       # past midnight
            clock += timedelta(days=1)
        first, at = first or clock, clock
        if text.startswith("already on: ") and out["on"] is None and not out["again"]:      # after its own restart it says so too
            out["start_on"] = text.count(",") + 1
        elif c := COUNT.search(text):
            out["on"], out["of"] = int(c[1]), int(c[2])
        elif "PLEASE HELP" in text:
            out["asked"] += 1
        elif text.startswith(("HANDS OFF", "going on from the last step")):
            out["again"] += 1
        elif "THE MODEL MATCHES" in text:
            out["matches"] = True
        elif b := ON.search(text):
            close(arms[b[2]], True, int(b[1]))
            arms[b[2]].last = None
        elif t := TROUBLE.search(text):
            close(arms[t[1]], False, int(t[2]))
            arms[t[1]].open = dict(brick=int(t[2]), what=kind(t[3]), did=[])
        elif g := re.match(r"(left|right):\s+giving up on", text):
            close(arms[g[1]], False)
        elif (who := re.match(r"(left|right):", text)) and (did := next((d for sign, d in CURES if re.search(sign, text)), None)):
            arm = arms[who[1]]
            if arm.open is None:                          # put right on the spot, or a second start at the same trouble
                arm.open = dict(brick=arm.last["brick"], what=arm.last["what"], did=[]) if arm.last else dict(brick=None, what=kind(text), did=[])
            if did not in arm.open["did"]:
                arm.open["did"].append(did)
    for arm in arms.values():
        close(arm, False)
    if out["on"] is None:
        return None
    return {**out, "start": first.isoformat(), "end": at.isoformat()}


def read(text: str) -> list[dict]:
    """The builds in a log. Starts that went on with the same model are one build."""
    parts, builds = re.split(r"(?m)^(?=\d\d:\d\d:\d\d  =+ start$)", text), []
    for s in filter(None, (_section(p.splitlines()) for p in parts)):
        old = builds[-1] if builds else None
        if old and not old["matches"] and old["design"] == s["design"] and s["start_on"] and s["start_on"] >= old["on"] - 3:
            old["by_hand"] += 1
            old["asked"], old["again"], old["tries"] = old["asked"] + s["asked"], old["again"] + s["again"], old["tries"] + s["tries"]
            old.update({k: s[k] for k in ("on", "of", "matches", "end")})
            old["speed"] = max(old["speed"], s["speed"])
            if old["code"] != s["code"]:                  # repaired half way: proof of neither
                old["code"] = "mixed"
        else:
            builds.append({**s, "by_hand": 0})
    return builds


def load(file: Path = FILE) -> list[dict]:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []


def save(builds: list[dict], file: Path = FILE) -> None:
    file.parent.mkdir(exist_ok=True)
    new = file.with_suffix(".new")
    new.write_text("[\n" + ",\n".join(json.dumps(b, ensure_ascii=False) for b in builds) + "\n]\n", encoding="utf-8")       # a line each, for git
    os.replace(new, file)


def learn(log: Path, file: Path = FILE) -> list[dict]:
    """Add what the log has. A build already kept is brought up to date; what people said about it stays."""
    kept = {b["start"]: b for b in load(file)}
    for b in read(log.read_text(encoding="utf-8", errors="replace")) if log.exists() else []:
        said = {k: v for k, v in kept.get(b["start"], {}).items() if k in ("notes", "touched")}
        kept[b["start"]] = {**b, **said}
    builds = [kept[k] for k in sorted(kept)]
    if builds != load(file):
        save(builds, file)
    return builds


def note(text: str, touched: bool = False, file: Path = FILE) -> dict | None:
    """What a person saw, kept with the last build. touched: somebody helped, so it proves nothing."""
    builds = load(file)
    if not builds:
        return None
    b = builds[-1]
    b["notes"] = [*b.get("notes", []), text]
    b["touched"] = b.get("touched", False) or touched
    save(builds, file)
    return b


def whole(b: dict) -> bool:
    return b["matches"] and not b["start_on"] and b["on"] == b["of"]


def alone(b: dict) -> bool:
    return whole(b) and not (b["by_hand"] or b["asked"] or b.get("touched"))


def minutes(b: dict) -> float:
    return (datetime.fromisoformat(b["end"]) - datetime.fromisoformat(b["start"])).total_seconds() / 60


def best_speed(builds: list[dict], design: str) -> float | None:
    """The speed at which whole builds took the least time per brick; this design's if there are any."""
    done = [b for b in builds if whole(b)]
    by = defaultdict(list)
    for b in [b for b in done if b["design"] == Path(design).stem] or done:
        by[b["speed"]].append(minutes(b) / b["of"])
    return min(by, key=lambda v: (median(by[v]), v)) if by else None


def proven(builds: list[dict], design: str, now: str) -> str:
    mine = [b for b in builds if b["design"] == Path(design).stem]
    done, good = [b for b in mine if whole(b)], [b for b in mine if alone(b)]
    new = [b for b in good if b["code"] == now]
    if len(new) >= PROOFS:
        return f"VERIFIED: {len(new)} whole builds without help, by the program as it is now"
    return (f"not verified yet: {len(done)} whole builds, {len(good)} of them without help, {len(new)} of those by the program as it is now "
            f"({PROOFS} needed)")


def lessons(builds: list[dict], design: str, now: str) -> list[str]:
    mine = [b for b in builds if b["design"] == Path(design).stem]
    out = [proven(builds, design, now)]
    for b in [b for b in mine if whole(b)][-3:]:
        out.append(f"{b['start'][:10]} at speed {b['speed']:g}: {minutes(b):.1f} min, restarts by hand: {b['by_hand']}, "
                   f"bricks with trouble: {len({t['brick'] for t in b['tries']})}")
    where = defaultdict(set)
    for i, b in enumerate(mine):
        for t in b["tries"]:
            if t["brick"]:
                where[t["brick"]].add(i)
    if often := sorted(k for k, v in where.items() if len(v) > 1):
        out.append("keep an eye on: " + ", ".join(f"brick {k} (trouble in {len(where[k])} builds)" for k in often))
    tally = defaultdict(Counter)                          # over all designs: it is the same hands and bricks
    for b in builds:
        for t in b["tries"]:
            tally[t["what"]][(", ".join(t["did"]), t["worked"])] += 1
    for what, c in sorted(tally.items(), key=lambda x: -sum(x[1].values())):
        ways = sorted({d for d, _ in c}, key=lambda d: (-c[d, True], c[d, False]))
        out.append(f"{what}: " + "; ".join(f"{d} worked {c[d, True]} of {c[d, True] + c[d, False]}" for d in ways))
    out += [f"seen on {b['start'][:10]}: {x}" for b in mine[-3:] for x in b.get("notes", [])]
    return out
