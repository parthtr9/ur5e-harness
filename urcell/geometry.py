"""4x4 rigid transforms. T_a_b takes points in frame b to frame a. Metres and radians."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .arm import _rotvec_to_matrix


def transform(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def from_pose(p: Sequence[float]) -> np.ndarray:
    """UR pose [x, y, z, rx, ry, rz] -> 4x4."""
    return transform(_rotvec_to_matrix(p[3:]), p[:3])


def to_pose(T: np.ndarray) -> np.ndarray:
    """4x4 -> UR pose."""
    import cv2
    return np.r_[T[:3, 3], cv2.Rodrigues(T[:3, :3])[0].ravel()]


def inverse(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3].T
    return transform(R, -R @ T[:3, 3])


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def angle_between(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra[:3, :3].T @ Rb[:3, :3]) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, float(c))))
