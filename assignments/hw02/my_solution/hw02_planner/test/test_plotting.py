"""The planning figure is written to disk without errors."""
import numpy as np
from hw02_planner.grid import GridMap
from hw02_planner.cspace import build_cspace
from hw02_planner.prm import build_prm
from hw02_planner.plotting import save_planning_figure


def test_save_planning_figure(tmp_path):
    data = np.zeros((120, 160), dtype=np.int8)
    data[50:70, 70:90] = 100                          # one square obstacle
    raw = GridMap(data, 0.025, (0.0, 0.0))
    cspace = build_cspace(raw)
    roadmap = build_prm(cspace, 100, k=8, max_distance=1.0, rng=np.random.default_rng(0))
    out = tmp_path / 'figure.png'
    save_planning_figure(out, raw, cspace, roadmap, (0.5, 1.5), (3.5, 1.5),
                         route=[(0.5, 1.5), (2.0, 2.6), (3.5, 1.5)])
    assert out.exists() and out.stat().st_size > 0