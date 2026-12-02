"""Planning pipeline: roadmap, start/goal connection and A*, with a bounded retry policy."""
import time
from dataclasses import dataclass

import numpy as np

from hw02_planner.astar import astar
from hw02_planner.cspace import is_free
from hw02_planner.prm import Roadmap, build_prm, is_edge_free


@dataclass
class PlanResult:
    found: bool
    route: np.ndarray | None      # (p, 2) waypoints from start to goal, in metres
    length: float                 # route length in metres, inf if not found
    roadmap: Roadmap | None       # last roadmap that was built
    tries: int                    # roadmaps built
    n_samples: int                # samples in the last roadmap
    planning_time: float          # seconds
    message: str


def attach_point(cspace, roadmap, point, k, max_distance):
    """Add `point` as a node and connect it to up to k nearby nodes with free edges.

    Returns the index of the new node. It may end up with no edges at all.
    """
    point = np.asarray(point, dtype=float)
    new_index = len(roadmap.nodes)
    distances = np.linalg.norm(roadmap.nodes - point, axis=1)

    connections = []
    for j in np.argsort(distances)[:k]:
        if distances[j] >= max_distance:
            break
        if is_edge_free(cspace, point, roadmap.nodes[j]):
            connections.append((int(j), float(distances[j])))

    roadmap.nodes = np.vstack([roadmap.nodes, point])
    roadmap.adjacency.append([])
    for j, cost in connections:
        roadmap.adjacency[new_index].append((j, cost))
        roadmap.adjacency[j].append((new_index, cost))
    if connections:
        roadmap.edges = np.vstack([roadmap.edges, [[j, new_index] for j, _ in connections]])
        roadmap.costs = np.concatenate([roadmap.costs, [cost for _, cost in connections]])
    return new_index


def plan_route(cspace, start, goal, seed, n_samples=1000, k=15, max_distance=1.5, max_tries=3):
    """Build a PRM, connect start and goal, and search it with A*.

    If no path is found the roadmap is rebuilt with twice the samples, at most max_tries times.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    def result(found, route, length, roadmap, tries, samples, message):
        return PlanResult(found, route, length, roadmap, tries, samples,
                          time.perf_counter() - t0, message)

    if not is_free(cspace, start[0], start[1]):
        return result(False, None, float('inf'), None, 0, 0, 'start is not in free configuration space')
    if not is_free(cspace, goal[0], goal[1]):
        return result(False, None, float('inf'), None, 0, 0, 'goal is not in free configuration space')

    samples = n_samples
    roadmap = None
    for attempt in range(1, max_tries + 1):
        roadmap = build_prm(cspace, samples, k, max_distance, rng)
        start_node = attach_point(cspace, roadmap, start, k, max_distance)
        goal_node = attach_point(cspace, roadmap, goal, k, max_distance)
        path, length = astar(roadmap.nodes, roadmap.adjacency, start_node, goal_node)
        if path is not None:
            return result(True, roadmap.nodes[path], length, roadmap, attempt, samples,
                          f'path found on try {attempt} with {samples} samples')
        if attempt < max_tries:
            samples *= 2

    return result(False, None, float('inf'), roadmap, max_tries, samples,
                  f'no roadmap path after {max_tries} tries (last one with {samples} samples)')