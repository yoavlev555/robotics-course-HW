"""Checks for grid.py on the real saved map."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap

NPZ = Path.home() / 'robotics-course-HW/build/hw02/demo_map/raw_map.npz'
# The saved map lives in build/ (not in git). On another machine, skip instead of failing.
if not NPZ.exists():
    pytest.skip('raw_map.npz not found: run read_map.py first', allow_module_level=True)


@pytest.fixture
def m():
    return GridMap.from_npz(NPZ)


def test_metadata(m):
    assert (m.height, m.width) == (240, 320)
    assert m.resolution == pytest.approx(0.025)


def test_known_points(m):
    assert tuple(m.world_to_grid(0.0125, 0.0125)) == (0, 0)
    assert tuple(m.world_to_grid(1.0, 3.0)) == (120, 40)      # row = Y, col = X
    assert tuple(m.world_to_grid(2.5, 1.0)) == (40, 100)      # the example you solved
    assert m.grid_to_world(120, 40) == pytest.approx((1.0125, 3.0125))


def test_round_trip(m):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 8, 1000), rng.uniform(0, 6, 1000)
    r, c = m.world_to_grid(x, y)
    xb, yb = m.grid_to_world(r, c)
    assert np.all(np.abs(xb - x) <= m.resolution / 2 + 1e-9)
    assert np.all(np.abs(yb - y) <= m.resolution / 2 + 1e-9)


def test_bounds(m):
    assert m.in_bounds(*m.world_to_grid(7.99, 5.99))
    assert not m.in_bounds(*m.world_to_grid(8.0, 3.0))
    assert not m.in_bounds(*m.world_to_grid(-0.01, 3.0))


def test_map_contents(m):
    assert m.data[m.world_to_grid(1.0, 3.0)] == 0       # start is free
    assert m.data[m.world_to_grid(7.0, 3.0)] == 0       # goal is free
    assert m.data[0, 0] == 100                           # boundary is occupied