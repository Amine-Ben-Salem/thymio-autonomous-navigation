"""A whole run of main.py replayed from its log (src/run_replay.py, report section 8.6).

Run from the repository root:   python -m pytest notebooks/test_run_replay.py -q
"""

import os
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt  # noqa: E402

from src.filtering.demo import DEFAULT_LOG, REAL_KIDNAPPING_LOG  # noqa: E402
from src.run_replay import load_map, planned_path, whole_run  # noqa: E402


@pytest.fixture(autouse=True)
def no_plots(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))


def test_path_planned_from_the_start_to_the_goal():
    world, goal = load_map(DEFAULT_LOG)
    _, _, path = planned_path(world, (101.4, 683.3), goal)
    assert path is not None and np.allclose(path[0], (101.4, 683.3)) and np.allclose(path[-1], goal)


@pytest.mark.parametrize("log, restarts", [(DEFAULT_LOG, 0), (REAL_KIDNAPPING_LOG, 1)])
def test_whole_run_reaches_the_goal(log, restarts):
    r = whole_run(log)
    _, goal = load_map(log)
    end = r.pose[~np.isnan(r.pose[:, 0])][-1]
    assert np.hypot(end[0] - goal[0], end[1] - goal[1]) < 30          # main.py stops within 30 mm
    assert r.event.count("reset") == restarts
