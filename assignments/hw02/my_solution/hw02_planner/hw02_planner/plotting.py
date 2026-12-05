"""Figures of the raw map, the configuration space, the roadmap and the route."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from hw02_planner.grid import FREE


def map_extent(grid_map):
    """(x_min, x_max, y_min, y_max) of the map in metres."""
    x0, y0 = grid_map.origin_x, grid_map.origin_y
    return (x0, x0 + grid_map.width * grid_map.resolution,
            y0, y0 + grid_map.height * grid_map.resolution)


def draw_occupancy(ax, grid_map, color, alpha=1.0):
    """Draw the non-free cells of a map in a single color, free cells transparent."""
    blocked = (grid_map.data != FREE).astype(float)
    rgba = np.zeros(blocked.shape + (4,))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = blocked * alpha
    # origin='lower' puts row 0 (y = 0) at the bottom, extent maps cells to metres
    ax.imshow(rgba, origin='lower', extent=map_extent(grid_map), interpolation='nearest')


def draw_roadmap(ax, roadmap):
    """Samples as small dots and accepted edges as thin lines."""
    if len(roadmap.edges):
        # (m, 2, 2): the two endpoints of every edge
        segments = roadmap.nodes[roadmap.edges]
        ax.add_collection(LineCollection(segments, colors='tab:blue', linewidths=0.4, alpha=0.5))
    ax.plot(roadmap.nodes[:, 0], roadmap.nodes[:, 1], '.', color='tab:blue', markersize=2,
            label=f'roadmap ({len(roadmap.nodes)} nodes, {len(roadmap.edges)} edges)')


def draw_start_goal(ax, start, goal):
    ax.plot(start[0], start[1], 'o', color='tab:green', markersize=9, label='start')
    ax.plot(goal[0], goal[1], '*', color='tab:red', markersize=14, label='goal')


def draw_path(ax, route):
    """The selected route as a thick line through its waypoints."""
    route = np.asarray(route)
    ax.plot(route[:, 0], route[:, 1], '-o', color='tab:orange', linewidth=2.5, markersize=4,
            label='planned path')


def setup_axes(ax, grid_map, title):
    x_min, x_max, y_min, y_max = map_extent(grid_map)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)


def save_planning_figure(path, raw_map, cspace, roadmap, start, goal, route=None, title=''):
    """Left: physical map. Right: C-space with the roadmap, start/goal and the route if any."""
    fig = Figure(figsize=(14, 5.5))
    left, right = fig.subplots(1, 2)

    draw_occupancy(left, raw_map, 'black')
    draw_start_goal(left, start, goal)
    setup_axes(left, raw_map, 'physical map')

    # C-obstacles in gray, the physical obstacles on top in black
    draw_occupancy(right, cspace, 'gray', alpha=0.6)
    draw_occupancy(right, raw_map, 'black')
    draw_roadmap(right, roadmap)
    if route is not None:
        draw_path(right, route)
    draw_start_goal(right, start, goal)
    setup_axes(right, cspace, 'configuration space and roadmap')
    right.legend(loc='upper right', fontsize=8)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)