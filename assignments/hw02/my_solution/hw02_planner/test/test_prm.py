"""Checks for prm.py."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace, is_free
from hw02_planner.prm import sample_free_configurations, points_along_segment, is_edge_free

NPZ = Path.home() / 'robotics-course-HW/build/hw02/demo_map/raw_map.npz'


@pytest.fixture
def cspace():
    """C-space of the saved 'wide' map. Skips (not fails) if the saved map is missing."""
    if not NPZ.exists():
        pytest.skip('raw_map.npz not found: run read_map.py first')
    return build_cspace(GridMap.from_npz(NPZ))


# ---------- Step 1: sampling ----------

def test_samples_are_free(cspace):
    samples, _ = sample_free_configurations(cspace, 500, np.random.default_rng(0))
    assert np.all(is_free(cspace, samples[:, 0], samples[:, 1]))


def test_sample_count_and_bounds(cspace):
    samples, attempts = sample_free_configurations(cspace, 500, np.random.default_rng(0))
    assert samples.shape == (500, 2)
    assert attempts >= 500                                    # some points were rejected
    assert np.all((samples[:, 0] >= 0) & (samples[:, 0] <= 8))
    assert np.all((samples[:, 1] >= 0) & (samples[:, 1] <= 6))


def test_same_seed_same_samples(cspace):
    a, _ = sample_free_configurations(cspace, 300, np.random.default_rng(1))
    b, _ = sample_free_configurations(cspace, 300, np.random.default_rng(1))
    c, _ = sample_free_configurations(cspace, 300, np.random.default_rng(2))
    assert np.array_equal(a, b)          # reproducible
    assert not np.array_equal(a, c)      # a different seed gives different points


def test_budget_on_fully_blocked_map():
    data = np.full((100, 100), 100, dtype=np.int8)           # everything occupied
    blocked = build_cspace(GridMap(data, 0.025, (0.0, 0.0)))
    samples, attempts = sample_free_configurations(
        blocked, 50, np.random.default_rng(0), max_attempts=2000)
    assert len(samples) == 0             # nothing free to find...
    assert attempts == 2000              # ...and it stopped exactly at the budget


# ---------- Step 2: edge checking ----------

def test_segment_points():
    pts = points_along_segment((2.0, 1.0), (4.0, 3.0), 0.1)
    assert np.allclose(pts[0], (2.0, 1.0))
    assert np.allclose(pts[-1], (4.0, 3.0))
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.all(gaps <= 0.1 + 1e-12)


def test_zero_length_segment():
    pts = points_along_segment((1.0, 1.0), (1.0, 1.0), 0.1)
    assert pts.shape == (2, 2)


def test_edge_through_pillar_rejected(cspace):
    # both ends are free, the pillar at (3, 2.15) is in between
    assert is_free(cspace, 2.0, 2.15)
    assert is_free(cspace, 4.0, 2.15)
    assert not is_edge_free(cspace, (2.0, 2.15), (4.0, 2.15))


def test_edge_through_gap_accepted(cspace):
    assert is_edge_free(cspace, (2.0, 3.0), (4.0, 3.0))


def test_edge_leaving_map_rejected(cspace):
    assert not is_edge_free(cspace, (1.0, 3.0), (-0.5, 3.0))


def test_large_step_can_miss_obstacle(cspace):
    # with a 2 m step only the two free endpoints get checked
    assert is_edge_free(cspace, (2.0, 2.15), (4.0, 2.15), step=2.0)