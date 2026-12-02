"""Probabilistic roadmap (PRM) over the configuration space."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from hw02_planner.cspace import is_free

def random_points_in_map(cspace, count, rng):
    """Uniform random (x, y) points over the whole map area, shape (count, 2)."""
    x_min, y_min = cspace.origin_x, cspace.origin_y
    x_max = x_min + cspace.width * cspace.resolution
    y_max = y_min + cspace.height * cspace.resolution
    xs = rng.uniform(x_min, x_max, count)
    ys = rng.uniform(y_min, y_max, count)
    return np.column_stack([xs, ys])


def sample_free_configurations(cspace, n_samples, rng, max_attempts=None, batch_size=500):
    """Rejection sampling of up to n_samples free configurations.

    Gives up after max_attempts draws, even if fewer points were found.
    Returns (samples, attempts).
    """
    if max_attempts is None:
        max_attempts = 20 * n_samples

    kept = []
    n_kept = 0
    attempts = 0
    while n_kept < n_samples and attempts < max_attempts:
        # draw in batches, the last one is cut so the budget is never exceeded
        count = min(batch_size, max_attempts - attempts)
        points = random_points_in_map(cspace, count, rng)
        attempts += count

        free = is_free(cspace, points[:, 0], points[:, 1])
        kept.append(points[free])
        n_kept += int(free.sum())

    samples = np.vstack(kept) if kept else np.empty((0, 2))
    return samples[:n_samples], attempts


def points_along_segment(p, q, step):
    """Points from p to q, both ends included, at most `step` metres apart. Shape (n, 2)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    length = np.linalg.norm(q - p)
    n = max(2, int(np.ceil(length / step)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    # linear interpolation q(s) = (1 - s) * p + s * q
    return (1.0 - s) * p + s * q


def is_edge_free(cspace, p, q, step=None):
    """True if the whole straight segment p-q is in free space and inside the map."""
    if step is None:
        # quarter of a cell, so a cell can only be missed if the segment
        # crosses it for less than that
        step = cspace.resolution / 4
    points = points_along_segment(p, q, step)
    return bool(np.all(is_free(cspace, points[:, 0], points[:, 1])))


@dataclass
class Roadmap:
    nodes: np.ndarray      # (n, 2) free configurations
    edges: np.ndarray      # (m, 2) node index pairs, i < j
    costs: np.ndarray      # (m,) edge lengths in metres
    adjacency: list        # adjacency[i] = [(j, cost), ...]
    attempts: int          # sampling draws used


def neighbor_candidates(nodes, k, max_distance):
    """Pairs (i, j), i < j, where j is one of the k nearest nodes of i, closer than max_distance."""
    if len(nodes) < 2:
        return np.empty((0, 2), dtype=int)
    tree = cKDTree(nodes)
    # k + 1 because every node finds itself first
    k_query = min(k + 1, len(nodes))
    distances, indices = tree.query(nodes, k=k_query, distance_upper_bound=max_distance)

    pairs = set()
    for i in range(len(nodes)):
        for dist, j in zip(distances[i], indices[i]):
            # neighbours beyond max_distance come back with distance inf
            if j == i or not np.isfinite(dist):
                continue
            # store each undirected pair once
            pairs.add((min(i, int(j)), max(i, int(j))))
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def connect_roadmap(cspace, nodes, pairs):
    """Keep the candidate pairs whose straight segment is collision free. Returns (edges, costs)."""
    edges = []
    costs = []
    for i, j in pairs:
        if is_edge_free(cspace, nodes[i], nodes[j]):
            edges.append((i, j))
            costs.append(float(np.linalg.norm(nodes[i] - nodes[j])))
    return np.array(edges, dtype=int).reshape(-1, 2), np.array(costs, dtype=float)


def build_adjacency(n_nodes, edges, costs):
    """adjacency[i] = list of (neighbour, cost). Each edge is added in both directions."""
    adjacency = [[] for _ in range(n_nodes)]
    for (i, j), cost in zip(edges, costs):
        adjacency[i].append((int(j), float(cost)))
        adjacency[j].append((int(i), float(cost)))
    return adjacency


def build_prm(cspace, n_samples, k, max_distance, rng):
    """Sample free configurations and connect nearby ones into a roadmap."""
    nodes, attempts = sample_free_configurations(cspace, n_samples, rng)
    pairs = neighbor_candidates(nodes, k, max_distance)
    edges, costs = connect_roadmap(cspace, nodes, pairs)
    adjacency = build_adjacency(len(nodes), edges, costs)
    return Roadmap(nodes, edges, costs, adjacency, attempts)