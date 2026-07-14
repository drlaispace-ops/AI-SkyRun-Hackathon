"""Tier-A 3D LIDAR checks: body-frame rotation and ray/cylinder geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from env.constants import TREE_R
from env_attitude.lidar3d import (
    LIDAR_RANGE_3D,
    N_RAYS_3D,
    body_bearings,
    endpoints3d,
    scan3d,
)


def test_no_trees_returns_max_range_on_every_ray():
    d = scan3d((5.0, 5.0, 1.6), 0.0, 0.0, 0.0, np.zeros((0, 2)))
    assert np.allclose(d, LIDAR_RANGE_3D)


def test_forward_ray_hits_a_tree_directly_ahead():
    trees = np.array([[5.0, 5.0]])
    d = scan3d((3.0, 5.0, 1.6), 0.0, 0.0, 0.0, trees)
    assert d[0] == pytest.approx(2.0 - TREE_R, abs=1e-6)


def test_yaw_rotates_the_whole_ray_ring_with_the_body():
    """A 90deg yaw should turn the forward ray away from a tree that used to
    be directly ahead -- the sensor is body-fixed, not world-fixed."""
    trees = np.array([[5.0, 5.0]])
    d = scan3d((3.0, 5.0, 1.6), 0.0, 0.0, math.pi / 2, trees)
    assert d[0] == pytest.approx(LIDAR_RANGE_3D)


def test_tree_above_trunk_height_is_not_hit():
    trees = np.array([[5.0, 5.0]])
    d = scan3d((3.0, 5.0, 10.0), 0.0, 0.0, 0.0, trees)
    assert d[0] == pytest.approx(LIDAR_RANGE_3D)


def test_body_bearings_cover_a_full_ring_starting_at_zero():
    b = body_bearings(N_RAYS_3D)
    assert len(b) == N_RAYS_3D
    assert b[0] == pytest.approx(0.0)
    assert b[-1] == pytest.approx(2 * math.pi * (N_RAYS_3D - 1) / N_RAYS_3D)


def test_endpoints_are_consistent_with_scan_distances():
    trees = np.array([[5.0, 5.0]])
    origin = np.array([3.0, 5.0, 1.6])
    d = scan3d(origin, 0.0, 0.0, 0.0, trees)
    ends = endpoints3d(origin, 0.0, 0.0, 0.0, d)
    assert ends.shape == (N_RAYS_3D, 3)
    dist_back = np.linalg.norm(ends - origin, axis=1)
    assert np.allclose(dist_back, d)


def test_scan_never_exceeds_max_range():
    rng = np.random.default_rng(0)
    trees = rng.uniform(0, 10, size=(6, 2))
    for _ in range(5):
        origin = rng.uniform(1, 9, size=2).tolist() + [1.6]
        phi, theta, psi = rng.uniform(-0.3, 0.3, size=3)
        d = scan3d(origin, phi, theta, psi, trees)
        assert np.all(d <= LIDAR_RANGE_3D + 1e-9)
        assert np.all(d > 0.0)
