"""From a model read off a picture to a design both arms can build: `python -m urcell.design MODEL.yaml --stock stock.json`.

Whoever looks at the picture writes down what is there, in any order and without arms:

  name: little wall
  bricks:
    - {at: [0, 0], layer: 0, size: [4, 2], colour: brown}
    - {at: [4, 0], layer: 0, size: [2, 2], colour: blue, or: [red, brown]}      # these may stand in
    - {at: [0, 2], layer: 0, size: [2, 4], colour: red, or: any}                # turned; any colour may stand in

at: [column, row] of its first stud, from any corner: the model is put in the middle of the plate. Columns run left to right
seen from the front (the camera pole's side), rows from front to back, layer 0 is the bottom. size: [columns, rows].

This then checks the model against the loose bricks there are, finds an order in which every brick rests on something and
leaves the fingers room, shares the work between the arms, and draws it. A colour or a brick is only ever swapped if the
model allows it with `or`; otherwise it is refused, with what would work instead.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np

from .build import JAWS, PLATE_FILE, PLATE_STUDS, SIZES, Brick, BuildError, check_design
from .studs import BRICK, COLOURS, PITCH

ARMS = ("left", "right")
TRIES = 12                   # building orders looked at for one in which the arms take turns
EDGE = PLATE_STUDS / 2 * PITCH + 0.02      # m from the plate's middle: nearer loose bricks belong to no arm (build_two.share_out)
Kind = tuple[str, tuple[int, int]]         # colour, studs along and across


# ----------------------------------------------------------------------------------------- what goes in


class NoOrder(BuildError):
    """instead: the bricks of a changed model that can be built, if one was found."""

    def __init__(self, text: str, instead: list[Brick] | None = None):
        super().__init__(text)
        self.instead = instead


@dataclass(frozen=True)
class Part:
    """One brick of the model as it was read off the picture."""
    brick: Brick
    others: tuple[str, ...] = ()           # colours that may stand in for its own

    def __str__(self) -> str:
        return describe(self.brick)


def describe(b: Brick) -> str:
    turned = ", turned" if b.rows > b.cols else ""
    return f"{b.colour or 'any'} {b.size[1]}x{b.size[0]}{turned} at column {b.col}, row {b.row}, layer {b.layer}"


def named(parts: list[Part], i: int) -> str:
    return f"brick {i + 1} ({parts[i]})"


def as_line(b: Brick, others: Iterable[str] = ()) -> str:
    """The way it is written in a model file."""
    more = f", or: [{', '.join(others)}]" if others else ""
    return f"- {{at: [{b.col}, {b.row}], layer: {b.layer}, size: [{b.cols}, {b.rows}], colour: {b.colour}{more}}}"


def _whole(x) -> int:
    if isinstance(x, bool) or int(x) != x:
        raise ValueError(f"{x} is not a whole number")
    return int(x)


def load_model(path) -> tuple[str, list[Part]]:
    """(name, bricks in the order they were written). Everything wrong with single bricks is reported at once."""
    import yaml
    try:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        rows = list(d["bricks"])
    except (yaml.YAMLError, KeyError, TypeError) as e:
        raise BuildError(f"{path}: needs a list called bricks ({type(e).__name__}: {e})") from None
    parts, bad = [], []
    for n, b in enumerate(rows, 1):
        try:
            if extra := set(b) - {"at", "layer", "size", "colour", "color", "or"}:
                raise ValueError(f"doesn't know {', '.join(sorted(map(str, extra)))}")
            colour, others = b.get("colour", b.get("color")), b.get("or", [])
            if colour in (None, "any"):
                colour, others = None, "any"
            others = list(COLOURS) if others == "any" else [others] if isinstance(others, str) else list(others)
            if wrong := [str(c) for c in [colour, *others] if c is not None and c not in COLOURS]:
                raise ValueError(f"no such colour: {', '.join(wrong)}. Known: {', '.join(COLOURS)}")
            (col, row), (cols, deep) = map(_whole, b["at"]), map(_whole, b.get("size", (4, 2)))
            k = Brick(col, row, _whole(b["layer"]), cols, deep, colour)
            if k.size not in SIZES:
                raise ValueError(f"size {cols} by {deep}; there are only " + ", ".join(f"{w}x{n}" for n, w in SIZES))
            if k.layer < 0:
                raise ValueError("a layer below the plate")
            parts.append(Part(k, tuple(c for c in others if c != colour)))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            bad.append(f"brick {n}: {'no ' + str(e.args[0]) if isinstance(e, KeyError) else e}")
    if bad:
        raise BuildError(f"{path}:\n  " + "\n  ".join(bad))
    if not parts:
        raise BuildError(f"{path}: no bricks")
    return str(d.get("name") or Path(path).stem), parts


@dataclass(frozen=True)
class Stock:
    """The loose bricks, by the arm that will fetch them."""
    by_arm: dict[str, Counter]             # arm -> how many of each kind
    unusable: int = 0                      # seen, but no arm can take them where they lie
    locked: tuple[str, ...] = ()           # bricks so close together that each needs the other gone first, in words

    @property
    def all(self) -> Counter:
        return sum((self.by_arm[a] for a in ARMS), Counter())


def plate_middle(path: Path = PLATE_FILE) -> float:
    """Bench x of the plate's middle."""
    return float(json.loads(path.read_text(encoding="utf-8"))["T_bench_plate"][0][3])


def load_stock(path, middle: float | None = None) -> Stock:
    """A list of {"colour", "studs", "xy" (bench, m), "yaw", "arms"}. A brick counts for the arm on whose side it lies, as
    build_two shares them out, and only if that arm can use it there. "after": {arm: [numbers of bricks to be taken first]} may be given."""
    middle = plate_middle() if middle is None else middle
    try:
        seen, mine = json.loads(Path(path).read_text(encoding="utf-8")), {}
        for i, b in enumerate(seen):
            x = float(b["xy"][0]) - middle
            arm = "left" if x > EDGE else "right" if x < -EDGE else None
            if arm in b["arms"]:
                mine[i] = (arm, (str(b["colour"]), (int(max(b["studs"])), int(min(b["studs"])))), set(b.get("after", {}).get(arm, ())))
        free: set[int] = set()
        while new := {i for i, (_, _, first) in mine.items() if i not in free and first <= free}:
            free |= new
        locked = tuple(f"{seen[i]['colour']} {mine[i][1][1][1]}x{mine[i][1][1][0]} at ({seen[i]['xy'][0] * 100:.0f}, {seen[i]['xy'][1] * 100:.0f}) cm"
                       for i in mine if i not in free)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise BuildError(f"{path}: not a stock list ({type(e).__name__}: {e})") from None
    return Stock({a: Counter(mine[i][1] for i in free if mine[i][0] == a) for a in ARMS}, len(seen) - len(mine), locked)


# ----------------------------------------------------------------------------------------- is it there


def choose(parts: list[Part], stock: Stock) -> tuple[list[Brick | None], Counter]:
    """(every brick in the colour it will really have, None where nothing allowed is left; what stays over). As few
    stand-ins as possible."""
    from scipy.optimize import linear_sum_assignment
    pieces = list(stock.all.elements())
    cost = np.full((len(parts), len(pieces) + len(parts)), 1e6)
    for i, p in enumerate(parts):
        liked = [p.brick.colour, *p.others]
        for j, (colour, studs) in enumerate(pieces):
            if studs == p.brick.size and colour in liked:
                # no wish at all: from what there is most of
                cost[i, j] = liked.index(colour) if p.brick.colour else 1 - stock.all[colour, studs] / 1000
    got = dict(zip(*linear_sum_assignment(cost)))
    out = [replace(p.brick, colour=pieces[got[i]][0]) if cost[i, got[i]] < 1e5 else None for i, p in enumerate(parts)]
    return out, stock.all - Counter((b.colour, b.size) for b in out if b)


def halves(b: Brick, colour: str | None = None) -> list[Brick]:
    """A 2x4 as two 2x2s."""
    colour = colour or b.colour
    a = replace(b, cols=2, rows=2, colour=colour)
    return [a, replace(a, col=b.col + 2) if b.cols > b.rows else replace(a, row=b.row + 2)]


def instead(parts: list[Part], chosen: list[Brick | None], over: Counter) -> tuple[list[str], bool]:
    """What to propose for the bricks that aren't there: (a line for each, does the whole model work that way)."""
    now, lines, fine, over = {i: [b] for i, b in enumerate(chosen) if b}, [], True, Counter(over)
    for i in (i for i, b in enumerate(chosen) if b is None):
        b, ways = parts[i].brick, []
        spare = sorted((c for (c, s), n in over.items() if n > 0 and s == b.size), key=lambda c: -over[c, b.size])
        small = sorted((c for (c, s), n in over.items() if n > 1 and s == (2, 2)), key=lambda c: -over[c, (2, 2)])
        if b.size == (4, 2) and b.colour in small:
            ways.append((f"two {b.colour} 2x2s side by side", halves(b)))
        ways += [(f"a {c} one", [replace(b, colour=c)]) for c in spare]
        if b.size == (4, 2):
            ways += [(f"two {c} 2x2s side by side", halves(b, c)) for c in small if c != b.colour]
        rest = [k for put in now.values() for k in put] + [p.brick for k, p in enumerate(parts) if k > i and chosen[k] is None]
        way = next((w for w in ways if works(rest + w[1])), None)
        if way is None:
            fine = False
            lines.append(f"{named(parts, i)}: nothing on the table can stand in for it. Put one there, or leave it out")
            continue
        now[i] = way[1]
        over -= Counter((k.colour, k.size) for k in way[1])
        lines.append(f"{named(parts, i)}: {way[0]} would work\n" + "\n".join("      " + as_line(k) for k in way[1]))
    return lines, fine


def check_stock(parts: list[Part], stock: Stock) -> list[Brick]:
    """The bricks in their real colours. Raises with what is missing and what could be used instead."""
    chosen, over = choose(parts, stock)
    if all(chosen):
        return chosen
    need = Counter((p.brick.colour or "any", p.brick.size) for p in parts)
    short = Counter((parts[i].brick.colour or "any", parts[i].brick.size) for i, b in enumerate(chosen) if b is None)
    said = [f"{n} more {c} {s[1]}x{s[0]} (the model has {need[c, s]}, the arms can take {stock.all[c, s] if c != 'any' else 'no more'})"
            for (c, s), n in short.items()]
    lines, fine = instead(parts, chosen, over)
    raise BuildError("not enough bricks. Missing: " + "; ".join(said)
                     + (f"\n  {stock.unusable} more were seen where no arm can take them" if stock.unusable else "")
                     + (f"\n  too close together for the fingers, so none of them can be taken; move them apart: {'; '.join(stock.locked)}" if stock.locked else "")
                     + "\nInstead (nothing was changed; put it in the model if it is all right):\n  " + "\n  ".join(lines)
                     + ("\nWith all of these the model can be built." if fine else ""))


# ----------------------------------------------------------------------------------------- in which order


def check_shape(parts: list[Part]) -> None:
    """What no building order could mend: two bricks in one place, one with nothing under its middle, too big for the plate."""
    bricks = [p.brick for p in parts]
    for i, b in enumerate(bricks):
        for j in range(i):
            if bricks[j].layer == b.layer and bricks[j].studs() & b.studs():
                raise BuildError(f"{named(parts, j)} and {named(parts, i)} are in the same place")
    for what, a, n in (("columns", 0, "cols"), ("rows", 1, "rows")):
        lo = min((b.col, b.row)[a] for b in bricks)
        hi = max((b.col, b.row)[a] + getattr(b, n) for b in bricks)
        if hi - lo > PLATE_STUDS:
            raise BuildError(f"the model is {hi - lo} {what} long and the plate has {PLATE_STUDS}")
    if min(b.layer for b in bricks):
        raise BuildError(f"nothing stands on the plate: the lowest brick is on layer {min(b.layer for b in bricks)}, and the bottom is layer 0")
    for i, b in enumerate(bricks):
        if not rests(b, bricks):
            under = [o for o in bricks if o.layer == b.layer - 1 and o.studs() & b.studs()]
            why = "is only held at one end, so it would tip when pressed" if under else "has nothing under it"
            raise BuildError(f"{named(parts, i)} {why}.\n" + smallest_change(parts, [i]))


def rests(b: Brick, bricks: list[Brick]) -> bool:
    """The support rule of build.check_design, with everything under it there already."""
    if not b.layer:
        return True
    held = set().union(*(o.studs() for o in bricks if o.layer == b.layer - 1)) & b.studs()
    return bool(held) and all(min(x) <= m <= max(x) for x, m, along in zip(zip(*held), b.middle, (b.cols >= b.rows, b.rows >= b.cols)) if along)


def between(b: Brick, there: list[Brick]) -> bool:
    """Would it go down between two others, end to end? It fits, but with 0.1 mm to spare at each end."""
    b, there = (b.over(), [o.over() for o in there]) if b.turn else (b, there)
    beside = [o for o in there if o.layer == b.layer and o.row < b.row + b.rows and b.row < o.row + o.rows]
    return any(o.col + o.cols == b.col for o in beside) and any(o.col == b.col + b.cols for o in beside)


def grips(b: Brick, there: list[Brick]) -> list[float]:
    """The ways check_design allows to grip it that also leave room for the real jaws. When they let go, the open fingers reach
    31 mm from the brick's middle, nearly 3 studs past its side, but take up only 24 mm along it."""
    out = []
    for t in b.finger_turns(there):
        k, others = (b.over(), [o.over() for o in there]) if t else (b, there)
        c, r = k.col + k.cols / 2, k.row + k.rows / 2
        along, across, side = JAWS[1] / PITCH, JAWS[0] / PITCH, k.rows / 2
        if not any(o.layer >= k.layer and o.col < c + along and c - along < o.col + o.cols
                   and (r + side < o.row + o.rows and o.row < r + across or o.row < r - side and r - across < o.row + o.rows) for o in others):
            out.append(t)
    return out


def take_apart(bricks: list[Brick], rng: random.Random | None = None) -> tuple[list[int], list[int]]:
    """(building order, those that can't be got in), found backwards: from the finished model, take off a brick that has
    nothing above it and room for the fingers. Fewer bricks never leave less room, so taking any one off never spoils it for
    another: if this gets stuck, there is no order at all."""
    left, off = list(range(len(bricks))), []
    middle = np.mean([b.middle for b in bricks], axis=0) if bricks else None
    luck = [rng.random() if rng else 0.0 for _ in bricks]
    while left:
        free = []
        for i in left:
            rest = [bricks[k] for k in left if k != i]
            if not any(o.layer > bricks[i].layer and o.studs() & bricks[i].studs() for o in rest) and grips(bricks[i], rest):
                free.append((-bricks[i].layer, between(bricks[i], rest),
                             luck[i] if rng else -float(np.linalg.norm(np.subtract(bricks[i].middle, middle))), i))
        if not free:
            break
        off.append(min(free)[-1])                         # the top layer first, the outside before the middle
        left.remove(off[-1])
    return off[::-1], left


def works(bricks: list[Brick]) -> bool:
    return all(rests(b, bricks) for b in bricks) and not overlap(bricks) and not take_apart(bricks)[1]


def overlap(bricks: list[Brick]) -> bool:
    cells = Counter((b.layer, *s) for b in bricks for s in b.studs())
    return any(n > 1 for n in cells.values())


def smallest_change(parts: list[Part], suspects: list[int]) -> str:
    """One brick moved a little, split or left out, whichever makes the whole model buildable."""
    bricks = [p.brick for p in parts]

    def tried(i, new): return works([*bricks[:i], *new, *bricks[i + 1:]])
    for far in (1, 2, 3):
        for i in suspects:
            for name, dc, dr in (("right", far, 0), ("left", -far, 0), ("back", 0, far), ("forward", 0, -far)):
                k = replace(bricks[i], col=bricks[i].col + dc, row=bricks[i].row + dr)
                if tried(i, [k]):
                    return f"Smallest change: move {named(parts, i)} {far} stud{'s' * (far > 1)} {name}:\n      {as_line(k, parts[i].others)}"
    for i in suspects:
        if bricks[i].size == (4, 2) and tried(i, halves(bricks[i])):
            return f"Smallest change: make {named(parts, i)} out of two 2x2s:\n" + "\n".join("      " + as_line(k) for k in halves(bricks[i]))
    for i in sorted(suspects, key=lambda i: -bricks[i].layer):
        if tried(i, []):
            return f"Smallest change: leave out {named(parts, i)}"
    kept, out = [i for i in range(len(bricks)) if i not in suspects], []
    for i in sorted(suspects, key=lambda i: bricks[i].layer):         # no single one does it: put back what goes
        (kept if works([bricks[k] for k in [*kept, i]]) else out).append(i)
    # bricks that stand on those left out go too
    while loose := [i for i in kept if not rests(bricks[i], [bricks[k] for k in kept])]:
        kept, out = [i for i in kept if i not in loose], out + loose
    return "No single change is enough. It works without " + ", ".join(named(parts, i) for i in sorted(out))


def check_order(parts: list[Part]) -> None:
    """Raises if the bricks can't be put on one after the other."""
    bricks = [p.brick for p in parts]
    _, stuck = take_apart(bricks)
    if not stuck:
        return
    low = min(stuck, key=lambda i: (len([o for o in stuck if bricks[o].layer > bricks[i].layer and bricks[o].studs() & bricks[i].studs()]), i))
    near = [k for k in stuck if k != low and bricks[k].layer >= bricks[low].layer and not grips(bricks[low], [bricks[k]])]
    why = f"right beside {' and '.join(named(parts, k) for k in near[:2])}" if near else "with bricks on both its sides"
    raise BuildError(f"no building order works: {named(parts, low)} is {why}. A 2x4 can only be gripped by its two long sides, and the fingers "
                     "need nearly 3 free studs next to each of them; whichever of these bricks goes on last has none.")


def as_wall(bricks: list[Brick]) -> int | None:
    """The front row of a wall two studs deep on which some bricks lie across, one stud out at the front and the back. None: it isn't one."""
    front = Counter(b.row for b in bricks if b.cols >= b.rows)
    if len(front) != 1:
        return None
    row, odd = next(iter(front)), min(b.col for b in bricks) % 2
    return row if all(b.col % 2 == odd and b.row == (row if b.cols >= b.rows else row - 1) for b in bricks) else None


def rebuilt(parts: list[Part], have: Counter) -> tuple[list[Brick], int] | None:
    """The same wall seen from the front, cut up differently: in every layer the same places filled, with bricks the fingers can
    set and that are there, and as few places as possible (2 studs wide) in another colour. (bricks, places that change colour)"""
    bricks = [p.brick for p in parts]
    row = as_wall(bricks)
    if row is None or any(b.colour is None for b in bricks):
        return None
    kinds = [k for k, n in have.items() if n > 0]
    seen = {(b.layer, c): b.colour for b in bricks for c in range(b.col, b.col + b.cols, 2)}
    ways = {(0,) * len(kinds): (0.0, [])}                 # how many of each kind are used -> cost, bricks
    for layer in range(max(b.layer for b in bricks) + 1):
        cells = sorted(c for z, c in seen if z == layer)
        below = [Brick(c, row, layer - 1, 2, 2) for z, c in seen if z == layer - 1]
        # from the left: (places filled, column of the last brick across, how many of each kind) -> cost, bricks
        at = {(0, -99, (0,) * len(kinds)): (0.0, [])}
        whole = {}
        while at:
            new = {}
            for (k, last, used), (cost, put) in at.items():
                if k == len(cells):
                    if cost < whole.get(used, (np.inf,))[0]:
                        whole[used] = (cost, put)
                    continue
                for j, (colour, size) in enumerate(kinds):
                    if used[j] == have[kinds[j]]:
                        continue
                    more = tuple(n + (i == j) for i, n in enumerate(used))
                    for b in ([Brick(cells[k], row, layer, 2, 2, colour)] if size == (2, 2) else
                              [Brick(cells[k], row, layer, 4, 2, colour), Brick(cells[k], row - 1, layer, 2, 4, colour)]):
                        n = b.cols // 2
                        if cells[k:k + n] != [b.col + 2 * i for i in range(n)] or b.turn and b.col - last < 6 or not rests(b, below):
                            continue                      # two across closer than that: whichever goes second has no room
                        c = cost + sum(seen[layer, x] != colour for x in range(b.col, b.col + b.cols, 2)) + (b not in bricks) * 0.01
                        key = (k + n, b.col if b.turn else last, more)
                        if c < new.get(key, (np.inf,))[0]:
                            new[key] = (c, [*put, b])
            at = new
        new = {}
        for (u, (a, x)), (v, (c, y)) in itertools.product(ways.items(), whole.items()):
            t = tuple(m + n for m, n in zip(u, v))
            if all(n <= have[k] for n, k in zip(t, kinds)) and a + c < new.get(t, (np.inf,))[0]:
                new[t] = (a + c, x + y)
        ways = new
    good = sorted(ways.values(), key=lambda w: w[0])
    best = next((w for w in good[:50] if works(w[1])), None)
    return (best[1], math.floor(best[0] + 0.5)) if best else None


def suggestion(parts: list[Part], stock: Stock) -> tuple[str, list[Brick] | None]:
    """What to do about a model without a building order, and the changed model if it is more than one brick."""
    if (new := rebuilt(parts, stock.all)) is not None:
        old = {p.brick for p in parts}
        return (f"The same wall can be built if some of it is cut up differently: {len(new[0])} bricks instead of {len(parts)}, the same outline "
                f"from the front, {len([b for b in new[0] if b not in old])} bricks not as in the model, {new[1]} places (2 studs wide) in another "
                "colour. It looks different from the side. Nothing was changed; --propose FILE writes it down as a model to look at"), new[0]
    _, stuck = take_apart([p.brick for p in parts])
    return smallest_change(parts, stuck), None


# ----------------------------------------------------------------------------------------- which arm


def share(bricks: list[Brick], stock: Stock) -> tuple[list[str], int, float] | None:
    """(an arm for each brick, in building order; how often one arm has to go twice running; how far they reach across) with the bricks each arm has on
    its side. Of equally good ways, each arm works on its own side of the model."""
    kinds = list(dict.fromkeys((b.colour, b.size) for b in bricks))
    have = {a: [stock.by_arm[a][k] for k in kinds] for a in ARMS}
    middle = float(np.mean([b.middle[0] for b in bricks]))
    ways = {(None, (0,) * len(kinds)): (0.0, ())}         # last arm, how many of each kind left has used -> cost, arms
    seen = [0] * len(kinds)
    for b in bricks:
        k, new = kinds.index((b.colour, b.size)), {}
        for (last, used), (cost, arms) in ways.items():
            for a in ARMS:
                mine = used[k] if a == "left" else seen[k] - used[k]
                if mine >= have[a][k]:
                    continue
                u = tuple(x + (a == "left" and j == k) for j, x in enumerate(used))
                across = max(0.0, (middle - b.middle[0]) * (1 if a == "left" else -1))          # columns run towards the left arm
                c = cost + (a == last) + across * 1e-4
                if c < new.get((a, u), (np.inf,))[0]:
                    new[a, u] = (c, (*arms, a))
        ways, seen[k] = new, seen[k] + 1
    if not ways:
        return None
    cost, arms = min(ways.values())
    repeats = sum(x == y for x, y in zip(arms, arms[1:]))
    return list(arms), repeats, round(cost - repeats, 6)


def to_plate(bricks: list[Brick], at: tuple[int, int] | None = None) -> list[Brick]:
    """In the middle of the plate, which both arms reach best; at: its first column and row instead."""
    c, r = min(b.col for b in bricks), min(b.row for b in bricks)
    if at is None:
        at = ((PLATE_STUDS - max(b.col + b.cols for b in bricks) + c) // 2, (PLATE_STUDS - max(b.row + b.rows for b in bricks) + r) // 2)
    return [replace(b, col=b.col - c + at[0], row=b.row - r + at[1]) for b in bricks]


@dataclass
class Planned:
    name: str
    bricks: list[Brick]                    # in building order, on the plate
    arms: list[str]
    source: list[int]                      # which brick of the model each one is
    swapped: list[str]                     # colours that stand in, in words
    repeats: int                           # how often one arm goes twice running

    @property
    def steps_back(self) -> int:
        """How often it goes back to a lower layer; 0: strictly layer by layer."""
        return sum(b.layer < a.layer for a, b in zip(self.bricks, self.bricks[1:]))

    @property
    def tight(self) -> list[int]:
        """Bricks build_two may grip a way that check_design allows and the open jaws have no room for."""
        return [n for n, b in enumerate(self.bricks, 1) if grips(b, self.bricks[:n - 1]) != b.finger_turns(self.bricks[:n - 1])]


def plan(name: str, parts: list[Part], stock: Stock, at: tuple[int, int] | None = None) -> Planned:
    check_shape(parts)
    try:
        check_order(parts)
    except BuildError as e:
        text, new = suggestion(parts, stock)
        raise NoOrder(f"{e}\n{text}", new) from None
    real = check_stock(parts, stock)
    placed, best = to_plate(real, at), None
    for t in range(TRIES):
        order, _ = take_apart(placed, random.Random(t) if t else None)
        arms, repeats, across = share([placed[i] for i in order], stock)
        rough = sum(between(placed[i], [placed[k] for k in order[:n]]) for n, i in enumerate(order))
        if best is None or (repeats, rough, across) < best[0]:
            best = ((repeats, rough, across), order, arms)
    (repeats, *_), order, arms = best
    out = [placed[i] for i in order]
    check_design(out)                                     # the builder's own rules have the last word
    swapped = [f"{named(parts, i)} will be {b.colour}" for i, b in enumerate(real) if parts[i].brick.colour not in (None, b.colour)]
    return Planned(name, out, arms, order, swapped, repeats)


def write(p: Planned, path) -> Path:
    """The design file for build_two, read back before it takes its place."""
    from .build_two import load_shared
    path = Path(path)
    lines = ["# Made by urcell.design: in building order, in the middle of the plate. Change the model and run it again rather than this.",
             *(f"# stands in: {s}" for s in p.swapped), f"name: {json.dumps(p.name, ensure_ascii=False)}", "bricks:"]
    for n, (b, a, i) in enumerate(zip(p.bricks, p.arms, p.source), 1):
        lines.append(f"  - {{at: [{b.col}, {b.row}], layer: {b.layer}, size: [{b.cols}, {b.rows}], colour: {b.colour}, arm: {a}}}"
                     f"  # {n}, brick {i + 1} of the model")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    try:
        new.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if load_shared(new) != (p.bricks, p.arms):
            raise BuildError("the design doesn't read back as it was planned")
        os.replace(new, path)
    finally:
        new.unlink(missing_ok=True)
    return path


# ----------------------------------------------------------------------------------------- a drawing

PAINT = {"blue": (190, 95, 25), "red": (35, 30, 200), "orange": (25, 125, 245), "yellow": (45, 200, 245), "brown": (45, 75, 120),
         "green": (70, 145, 45), "white": (240, 240, 240), "black": (50, 50, 50)}      # BGR
INK, PAPER = (40, 40, 40), (250, 250, 250)
HIGH = BRICK / PITCH                       # a layer, in studs


class _View:
    """Bricks drawn stud by stud, back to front, so what is in front always covers what is behind. Remembers which brick shows
    where, to put its number on a part that can be seen."""

    def __init__(self, bricks, labels, across, up, faces, size):
        """across, up: (3,) how a step in column, row, layer moves on paper, in studs. faces: which sides show."""
        self.bricks, self.labels, self.A, self.faces = bricks, labels, np.array([across, np.negative(up)], float), faces
        P = np.array([[c, r, h] for b in bricks for c in (b.col, b.col + b.cols) for r in (b.row, b.row + b.rows)
                      for h in (b.layer, b.layer + 1.25)], float) @ self.A.T
        lo, hi = P.min(0), P.max(0)
        w, h = size
        self.s = min((w - 40) / (hi[0] - lo[0]), (h - 40) / (hi[1] - lo[1]), 46.0)
        self.o = np.array([w, h]) / 2 - (lo + hi) / 2 * self.s
        self.im, self.who = np.full((h, w, 3), PAPER, np.uint8), np.full((h, w), -1, np.int32)

    def at(self, *p) -> np.ndarray:
        return np.array(p, float) @ self.A.T * self.s + self.o

    def draw(self) -> np.ndarray:
        import cv2
        cells = sorted(((b.layer, -r, c, r, i) for i, b in enumerate(self.bricks) for c, r in b.studs()),
                       key=lambda x: x[:3])
        fixed = lambda q: np.rint(np.array(q) * 16).astype(np.int32)
        for layer, _, c, r, i in cells:
            b, own = self.bricks[i], np.array(PAINT.get(self.bricks[i].colour, (170, 170, 170)), float)
            x, y, z, X, Y, Z = c, r, layer, c + 1, r + 1, layer + 1
            sides = {"front": ([(x, y, z), (X, y, z), (X, y, Z), (x, y, Z)], 0.82, r == b.row, (c == b.col + b.cols - 1, c == b.col, True, True)),
                     "side": ([(X, y, z), (X, Y, z), (X, Y, Z), (X, y, Z)], 0.62, c == b.col + b.cols - 1,
                              (r == b.row + b.rows - 1, r == b.row, True, True)),
                     "top": ([(x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z)], 1.0, True, None)}
            for name in self.faces:
                corners, light, shown, edge = sides[name]
                if not shown:
                    continue
                q, tone = [self.at(*p) for p in corners], tuple(float(v) for v in own * light)
                cv2.fillPoly(self.im, [fixed(q)], tone, cv2.LINE_AA, 4)
                cv2.fillPoly(self.who, [np.rint(q).astype(np.int32)], i)
                if name == "top":
                    lines = [(0, 1, r == b.row), (1, 2, c == b.col + b.cols - 1), (2, 3, r == b.row + b.rows - 1), (3, 0, c == b.col)]
                else:
                    lines = [(1, 2, edge[0]), (3, 0, edge[1]), (0, 1, True), (2, 3, True)]
                for m, n, on in lines:
                    if on:
                        cv2.line(self.im, *map(tuple, fixed([q[m], q[n]])), INK, 1, cv2.LINE_AA, 4)
            self._stud(c, r, Z, own)
        self._numbers()
        return self.im

    def _stud(self, c, r, z, own) -> None:
        import cv2
        if self.faces == ("front",):
            a, b = self.at(c + 0.2, r, z), self.at(c + 0.8, r, z + 0.2 / 1.2)
            cv2.rectangle(self.im, tuple(np.rint([a[0], b[1]]).astype(int)), tuple(np.rint([b[0], a[1]]).astype(int)), tuple(own * 0.82), -1)
            cv2.rectangle(self.im, tuple(np.rint([a[0], b[1]]).astype(int)), tuple(np.rint([b[0], a[1]]).astype(int)), INK, 1, cv2.LINE_AA)
            return
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        q = np.array([self.at(c + 0.5 + 0.3 * np.cos(k), r + 0.5 + 0.3 * np.sin(k), z + 0.05) for k in t])
        q = np.rint(q * 16).astype(np.int32)
        cv2.fillPoly(self.im, [q], tuple(np.minimum(own * 1.12 + 8, 255)), cv2.LINE_AA, 4)
        cv2.polylines(self.im, [q], True, tuple(own * 0.6), 1, cv2.LINE_AA, 4)

    def _numbers(self) -> None:
        import cv2
        for i, text in enumerate(self.labels):
            shown = cv2.copyMakeBorder((self.who == i).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            d = cv2.distanceTransform(shown, cv2.DIST_L2, 5)
            _, room, _, (x, y) = cv2.minMaxLoc(d)
            if room < 5:
                continue                                  # hidden here; the layers show it
            size = float(np.clip(room / 22, 0.35, 0.8))
            _text(self.im, text, (x - 1, y - 1), size, middle=True, on=PAINT.get(self.bricks[i].colour, (170, 170, 170)))


def _text(im, text, at, size=0.5, middle=False, on=None) -> None:
    import cv2
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    x, y = (int(at[0] - w / 2), int(at[1] + h / 2)) if middle else at
    dark = on is None or np.dot(on, (0.11, 0.59, 0.3)) > 130
    if on is not None:
        cv2.rectangle(im, (x - 3, y - h - 3), (x + w + 2, y + 3), on, -1)
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, INK if dark else (255, 255, 255), 1, cv2.LINE_AA)


def preview(p: Planned) -> np.ndarray:
    """Front, top and angled view, and every layer from above. Each brick has its place in the building order and L or R for
    the arm that puts it on."""
    labels = [f"{n}{a[0].upper()}" for n, a in enumerate(p.arms, 1)]

    def panel(title, size, bricks=p.bricks, tags=labels, **kw):
        im = _View(bricks, tags, size=(size[0], size[1] - 30), **kw).draw()
        head = np.full((30, size[0], 3), 232, np.uint8)
        _text(head, title, (10, 20))
        im = np.vstack([head, im])
        im[:, -1] = im[-1] = 200
        return im
    top = dict(across=(1, 0, 0), up=(0, 1, 0), faces=("top",))
    rows = [np.hstack([panel("front", (700, 430), across=(1, 0, 0), up=(0, 0, HIGH), faces=("front",)),
                       panel("top (front at the bottom)", (700, 430), **top)])]
    layers, sheets = sorted({b.layer for b in p.bricks}), []
    for z in layers:
        some = [i for i, b in enumerate(p.bricks) if b.layer == z]
        sheets.append(panel(f"layer {z} from above", (350, 260), [p.bricks[i] for i in some], [labels[i] for i in some], **top))
    while len(sheets) % 4:
        sheets.append(np.full_like(sheets[0], PAPER[0]))
    a = np.radians(28)
    rows.append(panel("from the front right, above", (1400, 560), across=(np.cos(a), np.sin(a), 0),
                      up=(-np.sin(a) * 0.55, np.cos(a) * 0.55, HIGH * 0.85), faces=("front", "side", "top")))
    rows += [np.hstack(sheets[i:i + 4]) for i in range(0, len(sheets), 4)]
    head = np.full((44, 1400, 3), PAPER, np.uint8)
    much = Counter(f"{b.colour} {b.size[1]}x{b.size[0]}" for b in p.bricks)
    _text(head, f"{p.name}: {len(p.bricks)} bricks (" + ", ".join(f"{n} {k}" for k, n in much.items()) + "). Number: building order. L, R: the arm",
          (10, 28), 0.55)
    return np.vstack([head, *rows])


def save_preview(p: Planned, path) -> Path:
    import cv2
    ok, png = cv2.imencode(".png", preview(p))
    if not ok:
        raise BuildError("the preview could not be drawn")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png.tobytes())
    return path


# ----------------------------------------------------------------------------------------- the command


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m urcell.design", description=__doc__.split("\n")[0])
    ap.add_argument("model", help="the bricks read off the picture")
    ap.add_argument("--stock", required=True, help="the loose bricks on the table, a JSON list")
    ap.add_argument("--out", help="write the design for build_two here")
    ap.add_argument("--preview", metavar="PNG", help="draw it")
    ap.add_argument("--propose", metavar="MODEL", help="if it can't be built but a changed one can, write that model here")
    ap.add_argument("--at", metavar="COLUMN,ROW", help="the model's first column and row on the plate (default: in the middle)")
    a = ap.parse_args(argv)
    try:
        at = None
        if a.at:
            try:
                c, r = a.at.split(",")
                at = int(c), int(r)
            except ValueError:
                raise BuildError("--at takes a column and a row, for example 12,14") from None
        if Path(a.model).resolve() in [Path(x).resolve() for x in (a.out, a.propose) if x]:
            raise BuildError("this would overwrite the model")
        name, parts = load_model(a.model)
        stock = load_stock(a.stock)
        p = plan(name, parts, stock, at)
        for s in p.swapped:
            print(f"stands in: {s}")
        for n, (b, arm) in enumerate(zip(p.bricks, p.arms), 1):
            print(f"{n:3d}  {arm:5s}  {describe(b)}")
        print(f"{p.name}: {len(p.bricks)} bricks, {p.arms.count('left')} by the left arm and {p.arms.count('right')} by the right; "
              + (f"one arm goes twice running {p.repeats} times" if p.repeats else "the arms take turns throughout"))
        print("layer by layer" if not p.steps_back else f"not quite layer by layer: {p.steps_back} times back to a lower one")
        for arm in ARMS:
            used = Counter((b.colour, b.size) for b, w in zip(p.bricks, p.arms) if w == arm)
            print(f"{arm} arm: " + ", ".join(f"{n} of {stock.by_arm[arm][k]} {k[0]} {k[1][1]}x{k[1][0]}" for k, n in used.items()))
        if p.tight:
            print(f"careful: brick {', '.join(map(str, p.tight))} may be gripped a way that leaves the open fingers no room")
        if a.out:
            print(f"wrote {write(p, a.out)}")
        if a.preview:
            print(f"drew {save_preview(p, a.preview)}: compare it with the picture before anything moves")
    except (BuildError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        if a.propose and getattr(e, "instead", None):
            Path(a.propose).write_text("# Proposed by urcell.design, not what the picture shows. To be agreed on first.\n"
                                       f"name: {json.dumps(name + ', changed', ensure_ascii=False)}\nbricks:\n"
                                       + "".join(f"  {as_line(b)}\n" for b in e.instead), encoding="utf-8")
            print(f"wrote the changed model: {a.propose}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
