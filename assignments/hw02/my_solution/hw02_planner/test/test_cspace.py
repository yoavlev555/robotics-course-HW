"""Checks for cspace.py: on the saved 'wide' map, and on small synthetic maps."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace, is_free

NPZ = Path.home() / 'robotics-course-HW/build/hw02/demo_map/raw_map.npz'


@pytest.fixture
def maps():
    """Raw 'wide' map + its C-space. Skips (not fails) if the saved map is missing."""
    # The saved map lives in build/ (not in git). On another machine, skip instead of failing.
    if not NPZ.exists():
        pytest.skip('raw_map.npz not found: run read_map.py first')
    raw = GridMap.from_npz(NPZ)
    return raw, build_cspace(raw)


# ---------- Tests on the real saved map ----------

def test_same_metadata(maps):
    raw, cs = maps
    assert cs.data.shape == raw.data.shape
    assert cs.resolution == raw.resolution
    assert (cs.origin_x, cs.origin_y) == (raw.origin_x, raw.origin_y)


def test_inflation_only_grows(maps):
    raw, cs = maps
    assert np.all(cs.data[raw.data != 0] == 100)                # every obstacle stays an obstacle
    assert np.count_nonzero(cs.data) > np.count_nonzero(raw.data)  # and more cells are blocked


def test_start_goal_free(maps):
    _, cs = maps
    assert is_free(cs, 1.0, 3.0)
    assert is_free(cs, 7.0, 3.0)


def test_walls_inflated(maps):
    _, cs = maps
    assert not is_free(cs, 0.2, 3.0)     # 0.2 m from the left wall: too close
    assert is_free(cs, 0.5, 3.0)         # 0.5 m from the wall: fine


def test_pillar_inflated(maps):
    _, cs = maps
    assert not is_free(cs, 3.0, 2.75)    # 0.20 m above a pillar's edge: too close
    assert is_free(cs, 3.0, 3.0)         # middle of a 0.90 m gap: fine


def test_outside_map_not_free(maps):
    _, cs = maps
    assert not is_free(cs, -1.0, 3.0)
    assert not is_free(cs, 8.5, 3.0)


def test_vectorized(maps):
    _, cs = maps
    xs = np.array([1.0, 0.2, 7.0])
    ys = np.array([3.0, 3.0, 3.0])
    assert list(is_free(cs, xs, ys)) == [True, False, True]


# ---------- Tests on small synthetic maps (always run) ----------

def test_unknown_is_blocked():
    data = np.zeros((100, 100), dtype=np.int8)
    data[50, 50] = -1                     # one unknown cell in an empty room
    cs = build_cspace(GridMap(data, 0.025, (0.0, 0.0)))
    assert cs.data[50, 50] == 100
    assert cs.data[50, 50 + 10] == 100    # 0.25 m away: inside the 0.30 inflation
    assert cs.data[50, 50 + 14] == 0      # 0.35 m away: outside it


def test_empty_room():
    data = np.zeros((100, 100), dtype=np.int8)   # no walls at all in the data
    cs = build_cspace(GridMap(data, 0.025, (0.0, 0.0)))
    assert cs.data[50, 50] == 0           # center of the room: free
    assert cs.data[50, 0] == 100          # map edge still blocked (outside = wall)
    assert cs.data[50, 5] == 100          # 0.14 m from the edge: too close