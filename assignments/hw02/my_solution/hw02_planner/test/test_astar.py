"""A* on small hand-made graphs."""
import numpy as np
from hw02_planner.astar import astar
from hw02_planner.prm import build_adjacency


def graph(nodes, edges):
    nodes = np.array(nodes, dtype=float)
    edges = np.array(edges)
    costs = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
    return nodes, build_adjacency(len(nodes), edges, costs)


def test_picks_cheaper_route():
    # 0 -> 1 -> 3 costs 2.83, 0 -> 2 -> 3 costs 2.24
    nodes, adjacency = graph([(0, 0), (1, 1), (1, -0.5), (2, 0)], [(0, 1), (1, 3), (0, 2), (2, 3)])
    path, cost = astar(nodes, adjacency, 0, 3)
    assert path == [0, 2, 3]
    assert np.isclose(cost, 2 * np.hypot(1, 0.5))


def test_unreachable_goal():
    nodes, adjacency = graph([(0, 0), (1, 0), (5, 5)], [(0, 1)])
    assert astar(nodes, adjacency, 0, 2) == (None, float('inf'))


def test_start_is_goal():
    nodes, adjacency = graph([(0, 0), (1, 0)], [(0, 1)])
    assert astar(nodes, adjacency, 0, 0) == ([0], 0.0)