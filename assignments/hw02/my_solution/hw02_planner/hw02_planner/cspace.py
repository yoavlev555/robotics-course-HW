"""cspace.py — build the configuration space (C-space) from the raw map.

Idea (lecture 5, slide 6): shrink the robot to its center point and
inflate every obstacle by the robot radius. Then "is the robot safe here?"
becomes "is this one cell free?".

Pure numpy/scipy, no ROS.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from hw02_planner.grid import GridMap, FREE, OCCUPIED

# ---- Robot geometry (from the assignment) ----
ROBOT_RADIUS = 0.25                                   # real footprint, wheels included
SAFETY_MARGIN = 0.05                                  # extra safety distance
PLANNING_RADIUS = ROBOT_RADIUS + SAFETY_MARGIN        # 0.30 m: we plan with this


def blocked_cells(grid_map):
    """True for every cell the robot center may NOT be in, before inflation.

    Anything that is not FREE counts: OCCUPIED (100) and UNKNOWN (-1).
    """
    # Unknown = occupied: we never drive where nobody has looked
    return grid_map.data != FREE


def add_outside_wall(blocked):
    """Surround the map with one ring of blocked cells: outside the map = wall."""
    # Even if a map had no wall on its border, we must never plan outside it
    return np.pad(blocked, pad_width=1, mode='constant', constant_values=True)


def distance_to_obstacles(blocked, resolution):
    """For every cell: distance in METRES from its center to the nearest blocked cell center."""
    padded = add_outside_wall(blocked)
    # distance_transform_edt measures, for each True cell, the distance to the
    # nearest False cell. So we pass "free" (~padded), and get distance to blocked.
    distance_in_cells = distance_transform_edt(~padded)
    # Remove the extra ring we added, and convert cells -> metres
    return distance_in_cells[1:-1, 1:-1] * resolution


def inflation_threshold(radius, resolution):
    """How close a cell center may be to an occupied cell center before it is unsafe."""
    # + half a cell diagonal: an occupied cell is a square, the obstacle may be in its corner
    half_diagonal = resolution * np.sqrt(2) / 2
    return radius + half_diagonal                     # 0.30 + 0.018 = 0.318 m


def build_cspace(grid_map, radius=PLANNING_RADIUS):
    """Main function: raw map -> C-space map (same size, resolution and origin).

    A cell is OCCUPIED in C-space if the robot center there would be
    closer than `radius` to any obstacle, unknown cell or the map edge.
    """
    blocked = blocked_cells(grid_map)
    distance = distance_to_obstacles(blocked, grid_map.resolution)
    threshold = inflation_threshold(radius, grid_map.resolution)

    # The inflation itself: too close to an obstacle -> C_obs
    in_cobs = distance <= threshold

    cspace_data = np.where(in_cobs, OCCUPIED, FREE)
    # Same metadata as the raw map (required for /hw02/cspace)
    return GridMap(cspace_data, grid_map.resolution, (grid_map.origin_x, grid_map.origin_y))


def is_free(cspace, x, y):
    """True where the robot CENTER at (x, y) metres is safe (in C_free).

    Works for one point or for arrays of many points. Points outside the map are NOT free.
    """
    row, col = cspace.world_to_grid(x, y)
    inside = cspace.in_bounds(row, col)
    # Clip only so that indexing never crashes; outside points are rejected by `inside` anyway
    row_safe = np.clip(row, 0, cspace.height - 1)
    col_safe = np.clip(col, 0, cspace.width - 1)
    return inside & (cspace.data[row_safe, col_safe] == FREE)