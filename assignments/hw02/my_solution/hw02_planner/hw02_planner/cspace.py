"""Configuration space for a disc robot: obstacles inflated by the robot radius."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from hw02_planner.grid import GridMap, FREE, OCCUPIED

ROBOT_RADIUS = 0.25
SAFETY_MARGIN = 0.05
PLANNING_RADIUS = ROBOT_RADIUS + SAFETY_MARGIN   # 0.30 m


def blocked_cells(grid_map):
    """Cells the robot may not touch: occupied and unknown."""
    return grid_map.data != FREE


def add_outside_wall(blocked):
    """Pad the map with one ring of blocked cells, so the map edge acts as a wall."""
    return np.pad(blocked, pad_width=1, mode='constant', constant_values=True)


def distance_to_obstacles(blocked, resolution):
    """Distance in metres from every cell center to the nearest blocked cell center."""
    padded = add_outside_wall(blocked)
    # edt measures, for each nonzero cell, the distance to the nearest zero cell,
    # so it gets the free cells as input
    distance_in_cells = distance_transform_edt(~padded)
    # drop the padding ring again
    return distance_in_cells[1:-1, 1:-1] * resolution


def inflation_threshold(radius, resolution):
    """Minimum distance allowed between a free cell center and an occupied cell center."""
    # the obstacle can be anywhere inside an occupied cell, including its corner,
    # so half the cell diagonal is added to the radius
    half_diagonal = resolution * np.sqrt(2) / 2
    return radius + half_diagonal


def build_cspace(grid_map, radius=PLANNING_RADIUS):
    """Inflate the raw map by `radius`. Keeps the size, resolution and origin of the input."""
    blocked = blocked_cells(grid_map)
    distance = distance_to_obstacles(blocked, grid_map.resolution)
    too_close = distance <= inflation_threshold(radius, grid_map.resolution)
    cspace_data = np.where(too_close, OCCUPIED, FREE)
    return GridMap(cspace_data, grid_map.resolution, (grid_map.origin_x, grid_map.origin_y))


def is_free(cspace, x, y):
    """True where a robot center at (x, y) is collision free. Outside the map is not free."""
    row, col = cspace.world_to_grid(x, y)
    inside = cspace.in_bounds(row, col)
    # clip just to keep the indexing valid, points outside are rejected by `inside`
    row = np.clip(row, 0, cspace.height - 1)
    col = np.clip(col, 0, cspace.width - 1)
    return inside & (cspace.data[row, col] == FREE)