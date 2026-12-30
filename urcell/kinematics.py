"""UR5e forward kinematics: where each joint is, for floor checks.

Uses Universal Robots' published DH parameters for the UR5e. Checked against
arm1: for its folded pose this puts the flange at (34, 48, 282) mm and the
controller reported (35, 48, 282) mm.

Floor checks use the arm's surface, not its joint centres: each point carries a
sphere (RADII) big enough to cover the links next to it. The radii were fitted
to Universal Robots' UR5e collision meshes (Universal_Robots_ROS2_Description,
meshes/ur5e/collision/*.stl, placed by its URDF): over 20,000 random poses the
fitted radii were 61 mm (upper arm), 59 (forearm), 65 (wrist 1), 65 (wrist 2)
and 44 (wrist 3), and RADII rounds each up. The resulting height is never above
the mesh's real lowest point, and is typically 1-2 mm below it (up to ~2 cm
below with the wrist stretched out sideways). A mounted tool is approximated by
two spheres along the flange axis when tool_length is set in arms.yaml.
Heights are from the base's mounting surface.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

D = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
A = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)

# Frame origins after each joint. The shoulder never moves (always 162.5 mm up), so
# floor checks look at the rest.
POINT_NAMES = ("shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3", "flange")
RADII = np.array([0.065, 0.062, 0.066, 0.066, 0.066, 0.045])   # m, covering the links on either side
CHECKED = slice(1, 6)


# A mounted gripper, as spheres along the flange axis: (name, fraction of tool_length, radius in m).
TOOL = (("gripper", 0.5, 0.055), ("tool tip", 1.0, 0.015))


def joint_points(q: Sequence[float]) -> np.ndarray:
    """(6, 3) positions in metres of shoulder, elbow, wrist 1-3 and flange, in the base frame."""
    return _chain(q)[0]


def flange_pose(q: Sequence[float]) -> np.ndarray:
    """Nominal 4x4 flange pose in the base frame."""
    return _chain(q)[1]


_TURN = [(math.cos(x), math.sin(x)) for x in ALPHA]


def chain(q: Sequence[float]) -> tuple[list[tuple], tuple]:
    """In plain numbers, seven times faster than with 4x4 arrays this small, and planning asks for it 100,000s of times: every frame's
    (x, y, z) origin, base first, and its z axis; and the flange's rotation, row by row."""
    a, b, c, d, e, f, g, h, i = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0         # rotation so far
    x = y = z = 0.0
    out = [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    for k in range(6):
        th = float(q[k])
        ct, st, (ca, sa) = math.cos(th), math.sin(th), _TURN[k]
        px, py, pz = A[k] * ct, A[k] * st, D[k]
        x, y, z = x + a * px + b * py + c * pz, y + d * px + e * py + f * pz, z + g * px + h * py + i * pz
        m, n, r, s = -st * ca, st * sa, ct * ca, -ct * sa
        a, b, c = a * ct + b * st, a * m + b * r + c * sa, a * n + b * s + c * ca
        d, e, f = d * ct + e * st, d * m + e * r + f * sa, d * n + e * s + f * ca
        g, h, i = g * ct + h * st, g * m + h * r + i * sa, g * n + h * s + i * ca
        out.append(((x, y, z), (c, f, i)))
    return out, (a, b, c, d, e, f, g, h, i)


def chains(qs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For many configurations (N, 6) at once: every frame's origin, base first (N, 7, 3), its z axis (N, 7, 3), and the flange's
    rotation (N, 3, 3)."""
    qs = np.atleast_2d(np.asarray(qs, float))
    n = len(qs)
    o, zs = np.zeros((n, 7, 3)), np.empty((n, 7, 3))
    if n == 1:
        frames, R = chain(qs[0])
        return np.array([[p for p, _ in frames]]), np.array([[z for _, z in frames]]), np.array(R).reshape(1, 3, 3)
    c, s = np.cos(qs)[:, :, None], np.sin(qs)[:, :, None]
    X, Y, Z = (np.tile(e, (n, 1)) for e in np.eye(3))
    zs[:, 0] = Z
    for k in range(6):
        ca, sa = _TURN[k]
        X, across = c[:, k] * X + s[:, k] * Y, c[:, k] * Y - s[:, k] * X
        o[:, k + 1] = o[:, k] + A[k] * X + D[k] * Z
        Y, Z = ca * across + sa * Z, ca * Z - sa * across
        zs[:, k + 1] = Z
    return o, zs, np.stack([X, Y, Z], 2)


def _chain(q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    frames, (a, b, c, d, e, f, g, h, i) = chain(q)
    p = [o for o, _ in frames[1:]]
    x, y, z = p[5]
    return np.array(p), np.array([[a, b, c, x], [d, e, f, y], [g, h, i, z], [0.0, 0.0, 0.0, 1.0]])


def lowest_point(q: Sequence[float], tool_length: float = 0.0) -> tuple[float, str]:
    """(height in m, name) of the lowest point of the arm's moving surface, and which joint it is near."""
    points, flange = _chain(q)
    z = points[CHECKED, 2] - RADII[CHECKED]
    i = int(np.argmin(z))
    best = float(z[i]), POINT_NAMES[1 + i]
    if tool_length > 0:
        for name, frac, radius in TOOL:
            h = float(flange[2, 3] + flange[2, 2] * tool_length * frac - radius)
            best = min(best, (h, name))
    return best


def lowest_on_path(qs: Sequence[Sequence[float]], tool_length: float = 0.0) -> tuple[float, str, int]:
    """(height, name, index) of the lowest surface point over a sequence of joint configurations."""
    best = (math.inf, "", -1)
    for k, q in enumerate(qs):
        h, name = lowest_point(q, tool_length)
        if h < best[0]:
            best = (h, name, k)
    return best


def joint_line(q0: Sequence[float], q1: Sequence[float], n: int = 40) -> np.ndarray:
    """Points along a moveJ: the controller interpolates joints linearly, so this is its real path."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return q0 + s * (q1 - q0)
