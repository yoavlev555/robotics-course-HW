"""Conversions between planner data and ROS messages (no running ROS graph needed)."""
import numpy as np
from nav_msgs.msg import OccupancyGrid
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace
from hw02_planner.prm import build_prm
from hw02_planner.planner_node import grid_from_msg, cspace_to_msg, roadmap_to_markers, route_to_path


def make_map_msg():
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.resolution = 0.025
    msg.info.width, msg.info.height = 160, 120
    data = np.zeros((120, 160), dtype=np.int8)
    data[50:70, 70:90] = 100
    msg.data = data.flatten().tolist()
    return msg


def test_grid_round_trip():
    msg = make_map_msg()
    grid = grid_from_msg(msg)
    assert grid.data.shape == (120, 160)
    assert grid.data[60, 80] == 100 and grid.data[0, 0] == 0
    out = cspace_to_msg(build_cspace(grid), msg, msg.header.stamp)
    assert out.info.width == 160 and out.info.height == 120
    assert out.header.frame_id == 'map'
    assert len(out.data) == 160 * 120


def test_markers_and_path():
    cspace = build_cspace(grid_from_msg(make_map_msg()))
    roadmap = build_prm(cspace, 50, k=5, max_distance=1.0, rng=np.random.default_rng(0))
    markers = roadmap_to_markers(roadmap, make_map_msg().header.stamp)
    assert len(markers.markers[0].points) == len(roadmap.nodes)
    assert len(markers.markers[1].points) == 2 * len(roadmap.edges)
    path = route_to_path([(0.5, 1.5), (2.0, 2.6)], make_map_msg().header.stamp)
    assert len(path.poses) == 2 and path.header.frame_id == 'map'
    assert len(route_to_path([], make_map_msg().header.stamp).poses) == 0