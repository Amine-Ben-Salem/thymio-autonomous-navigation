"""Demonstrators of the Kalman filter (src/filtering/demo.py, report section 5.13), on the saved runs of main.py.

Run from the repository root:
    python -m pytest notebooks/test_filter_demo.py -q
"""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.filtering import demo  # noqa: E402


@pytest.fixture
def no_plots(monkeypatch):
    """The figures and their text are not shown."""
    monkeypatch.setattr(demo, "_show", lambda jpeg, text: None)


def test_demonstrators_run_on_the_saved_runs(no_plots):
    r = demo.hidden_camera(demo.DEFAULT_LOG, 20, 10)
    assert r.hidden.sum() > 0 and "camera" in r.event
    r = demo.kidnapping(demo.DEFAULT_LOG, at=30, shift=(200, 0, 0))
    assert r.event.count("rejected") == 2 and r.event.count("reset") == 1
    r = demo.kidnapping(demo.REAL_KIDNAPPING_LOG)
    assert "reset" in r.event


def test_a_small_shift_is_absorbed_without_restart(no_plots):
    r = demo.kidnapping(demo.DEFAULT_LOG, at=30, shift=(15, 0, 0))
    assert "reset" not in r.event


@pytest.mark.parametrize("hide, shift, at", [((20.0, 10.0), None, None), ((3.0, 40.0), None, None),
                                              (None, (200.0, 50.0, 10.0), 30.0)])
def test_the_fast_replay_gives_the_full_replay(hide, shift, at):
    """Replayer starts from the tracker kept before the first iteration that changes: same filter as replay()."""
    full = demo.replay(demo.DEFAULT_LOG, hide=[hide] if hide else (), shift=shift, at=at)
    fast = demo.Replayer(demo.DEFAULT_LOG).run(hide=hide, shift=shift, at=at)
    assert full.event == fast.event
    for a, b in ((full.pose, fast.pose), (full.cov, fast.cov), (full.odometry, fast.odometry), (full.d2, fast.d2)):
        assert np.allclose(a, b, equal_nan=True)


def test_a_new_figure_is_fast_enough_to_follow_a_slider():
    """About 20-40 ms on a laptop; matplotlib took about half a second (a generous bound against slow machines)."""
    rp = demo.Replayer(demo.DEFAULT_LOG)
    times = []
    for start in np.arange(5.0, 50.0, 5.0):
        t = time.perf_counter()
        demo._hidden_camera_image(rp, start, 10.0)
        times.append(time.perf_counter() - t)
    assert np.median(times) < 0.15


@pytest.fixture
def shown(monkeypatch):
    """What the widgets display (the box of controls, figure and text), without a notebook."""
    pytest.importorskip("ipywidgets")
    import IPython.display
    objs = []
    monkeypatch.setattr(IPython.display, "display", lambda *o: objs.extend(o))
    return objs


def parts(box):
    """(controls, Image widget, HTML widget) of a demonstrator widget."""
    *rows, image, text = box.children
    return [c for row in rows for c in row.children], image, text


def test_moving_a_slider_redraws_the_figure_and_the_text(shown):
    demo.hidden_camera_widget(demo.DEFAULT_LOG)
    (start, duration), image, text = parts(shown[0])
    first = bytes(image.value)                                    # ipywidgets keeps a memoryview
    assert first.startswith(b"\xff\xd8") and "Camera hidden 10.0 s" in text.value   # a JPEG
    start.value, duration.value = 30.0, 5.0
    assert bytes(image.value) != first and "Camera hidden 5.0 s" in text.value


def test_one_drawing_per_burst_of_slider_moves_with_the_last_values(shown, monkeypatch):
    """A drawing is scheduled at the first move; the moves that follow before it runs only change its values."""
    scheduled, drawn = [], []
    monkeypatch.setattr(demo, "_call_later", scheduled.append)
    monkeypatch.setattr(demo, "_hidden_camera_image",
                        lambda rp, start, duration, margin=4.0: (drawn.append((start, duration)) or b"jpg", "", None))

    demo.hidden_camera_widget(demo.DEFAULT_LOG)
    (start, duration), image, _ = parts(shown[0])
    assert drawn == [(20.0, 10.0)] and bytes(image.value) == b"jpg"   # the first figure, at once
    for t in (21.0, 22.0, 23.0):
        start.value = t
    duration.value = 5.0
    assert len(scheduled) == 1                                    # four moves, one drawing
    scheduled[0]()
    assert drawn[-1] == (23.0, 5.0)                               # with the last values


def test_the_real_kidnapping_disables_the_sliders(shown):
    demo.kidnapping_widget()
    (menu, at, dx, dy, dtheta), image, text = parts(shown[0])
    assert "restarted" in text.value and not at.disabled          # 200 mm at 30 s: a restart
    before = text.value
    menu.value = demo.REAL_KIDNAPPING
    assert at.disabled and dx.disabled                             # the real one, recorded by main.py
    assert text.value != before and "restarted" in text.value
