"""A* search on the roadmap graph."""
import heapq

import numpy as np


def euclidean(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def reconstruct_path(came_from, goal):
    """Follow the parent links back from the goal. Returns node indices from start to goal."""
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def astar(nodes, adjacency, start, goal):
    """Least-cost path between two roadmap nodes.

    Edge cost is the edge length, the heuristic is the straight-line distance to the goal.
    Returns (node indices, total cost), or (None, inf) if the goal cannot be reached.
    """
    g_cost = {start: 0.0}
    came_from = {}
    # priority queue ordered by f = g + h
    open_heap = [(euclidean(nodes[start], nodes[goal]), start)]
    closed = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            return reconstruct_path(came_from, goal), g_cost[goal]
        if current in closed:
            # an older entry of a node that was already expanded with a lower cost
            continue
        closed.add(current)

        for neighbour, edge_cost in adjacency[current]:
            if neighbour in closed:
                continue
            new_cost = g_cost[current] + edge_cost
            if new_cost < g_cost.get(neighbour, np.inf):
                g_cost[neighbour] = new_cost
                came_from[neighbour] = current
                f = new_cost + euclidean(nodes[neighbour], nodes[goal])
                heapq.heappush(open_heap, (f, neighbour))

    return None, float('inf')