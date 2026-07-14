"""Continuous-domain collision check for Tier-A.

INVARIANT 3 (adapted): ``TREE_R`` is *imported*, never re-declared, from
``env.constants`` -- the single source of truth the base kit and oracle share.
This module's collision test operates on continuous ``(x, y)`` positions
rather than a discretised grid (there is no grid in this track), but it is
built on the exact same radius.
"""

from __future__ import annotations

import numpy as np

from env.constants import TREE_R
from env_attitude.constants import TREE_H

__all__ = ["TREE_R", "TREE_H", "horizontal_distance_to_nearest_tree", "collides"]


def horizontal_distance_to_nearest_tree(xy: tuple[float, float], trees: np.ndarray) -> float:
    """Distance from a world point to the nearest tree centre, ignoring z."""
    if len(trees) == 0:
        return float("inf")
    d = trees - np.asarray(xy)
    return float(np.min(np.hypot(d[:, 0], d[:, 1])))


def collides(xy: tuple[float, float], z: float, trees: np.ndarray,
             tree_r: float = TREE_R, tree_h: float = TREE_H) -> bool:
    """True iff the point (xy, z) is inside a tree's trunk cylinder."""
    if not (0.0 <= z <= tree_h):
        return False
    return horizontal_distance_to_nearest_tree(xy, trees) < tree_r
