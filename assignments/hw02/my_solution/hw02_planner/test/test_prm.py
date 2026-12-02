"""Checks for prm.py."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace, is_free
from hw02_planner.prm import (sample_free_configurations, points_along_segment, is_edge_free, neighbor_candidates, connect_roadmap, build_adjacency, build_prm)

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



# ---------- Step 3: roadmap ----------

def test_neighbor_candidates_small():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [2.4, 0.0], [10.0, 0.0]])
    pairs = neighbor_candidates(nodes, k=1, max_distance=1.5)
    # node 3 is farther than 1.5 m from everyone, so it gets no pair
    assert {tuple(p) for p in pairs} == {(0, 1), (1, 2)}


def test_pairs_unique_and_ordered():
    nodes = np.random.default_rng(0).uniform(0, 5, (200, 2))
    pairs = neighbor_candidates(nodes, k=8, max_distance=1.0)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    assert len({tuple(p) for p in pairs}) == len(pairs)


def test_connect_rejects_edges_through_pillar(cspace):
    nodes = np.array([[2.0, 2.15], [4.0, 2.15], [2.0, 3.0], [4.0, 3.0]])
    all_pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    edges, costs = connect_roadmap(cspace, nodes, all_pairs)
    # (0,1), (0,3) and (1,2) cross the pillar at (3, 2.15)
    assert {tuple(e) for e in edges} == {(0, 2), (1, 3), (2, 3)}
    assert np.allclose(sorted(costs), [0.85, 0.85, 2.0])


def test_adjacency_both_directions():
    edges = np.array([[0, 1], [1, 2]])
    adjacency = build_adjacency(3, edges, np.array([1.0, 2.0]))
    assert adjacency[0] == [(1, 1.0)]
    assert sorted(adjacency[1]) == [(0, 1.0), (2, 2.0)]
    assert adjacency[2] == [(1, 2.0)]


def test_build_prm(cspace):
    roadmap = build_prm(cspace, 400, k=10, max_distance=1.5, rng=np.random.default_rng(0))
    assert len(roadmap.nodes) == 400
    assert len(roadmap.edges) > 0
    assert np.all(roadmap.costs <= 1.5 + 1e-9)
    lengths = np.linalg.norm(roadmap.nodes[roadmap.edges[:, 0]] - roadmap.nodes[roadmap.edges[:, 1]], axis=1)
    assert np.allclose(roadmap.costs, lengths)
    for i, j in roadmap.edges[:50]:
        assert is_edge_free(cspace, roadmap.nodes[i], roadmap.nodes[j])


def test_build_prm_reproducible(cspace):
    a = build_prm(cspace, 300, k=10, max_distance=1.5, rng=np.random.default_rng(1))
    b = build_prm(cspace, 300, k=10, max_distance=1.5, rng=np.random.default_rng(1))
    assert np.array_equal(a.edges, b.edges)