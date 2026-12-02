"""End-to-end planning on the three saved rooms."""
from pathlib import Path
import numpy as np
import pytest
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace
from hw02_planner.planner import plan_route
from hw02_planner.prm import is_edge_free

MAPS = Path.home() / 'robotics-course-HW/build/hw02/demo_map'
START, GOAL = (1.0, 3.0), (7.0, 3.0)


def load(layout):
    path = MAPS / f'raw_map_{layout}.npz'
    # the saved maps are under build/, which is not committed
    if not path.exists():
        pytest.skip(f'{path.name} not found: save it with read_map.py first')
    return build_cspace(GridMap.from_npz(path))


def check_route(cspace, plan):
    assert plan.found
    assert np.allclose(plan.route[0], START)
    assert np.allclose(plan.route[-1], GOAL)
    for a, b in zip(plan.route[:-1], plan.route[1:]):
        assert is_edge_free(cspace, a, b)
    segment_lengths = np.linalg.norm(np.diff(plan.route, axis=0), axis=1)
    assert np.isclose(plan.length, segment_lengths.sum())


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_wide(seed):
    cspace = load('wide')
    plan = plan_route(cspace, START, GOAL, seed)
    check_route(cspace, plan)
    assert plan.length >= 6.0                    # can't beat the straight line


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_mixed_goes_up_then_down(seed):
    cspace = load('mixed')
    plan = plan_route(cspace, START, GOAL, seed)
    check_route(cspace, plan)
    # the only openings are above y = 3 at x = 3 and below y = 3 at x = 5
    assert plan.route[:, 1].max() > 3.3
    assert plan.route[:, 1].min() < 2.7


def test_blocked_reports_no_path():
    cspace = load('blocked')
    plan = plan_route(cspace, START, GOAL, 0)
    assert not plan.found
    assert plan.route is None
    assert plan.tries == 3


def test_reproducible():
    cspace = load('mixed')
    a = plan_route(cspace, START, GOAL, 1)
    b = plan_route(cspace, START, GOAL, 1)
    assert np.array_equal(a.route, b.route)


def test_start_inside_obstacle():
    cspace = load('wide')
    plan = plan_route(cspace, (0.1, 3.0), GOAL, 0)
    assert not plan.found
    assert 'start' in plan.message