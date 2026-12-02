"""Checks for prm.py."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace, is_free
from hw02_planner.prm import sample_free_configurations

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