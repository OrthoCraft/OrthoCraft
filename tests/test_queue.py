import time
from datetime import datetime

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from photogrammetry.core import power
from photogrammetry.core.options import DenseOptions
from photogrammetry.core.project import (CameraResult, Photo, Products, Project)
from photogrammetry.ui import process_page, queue_window
from photogrammetry.ui.state import AppState


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """A queue over steps that only write a small file. ran: (step, dense scale it was given)."""
    app = QApplication.instance() or QApplication([])
    ran, slept, awake = [], [], []

    def step(key, name):
        def run(project, folder, progress):
            progress(0.5, "Working")
            ran.append((key, DenseOptions.of(project).scale))
            if key in queue.fail:
                raise ValueError("The disk is full")
            while key in queue.hold:
                time.sleep(0.01)
                progress(0.6, "Working")
            made = tmp_path / key
            made.write_text("x")
            products = Products(**vars(project.products))
            setattr(products, name, str(made))
            return products, project.results
        return run

    names = {"sparse": "sparse", "dense": "dense", "ortho": "orthomosaic"}
    for stage in queue_window.STEPS:
        monkeypatch.setattr(stage, "run", step(stage.key, names[stage.key]))
    monkeypatch.setattr(power, "keep_awake", lambda on: awake.append(on))
    monkeypatch.setattr(power, "sleep", lambda: slept.append("sleep") or True)
    monkeypatch.setattr(power, "shut_down", lambda: slept.append("off") or True)
    for name in ("critical", "warning", "information", "question", "exec"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: pytest.fail("a box was shown"))
    state = AppState()
    project = Project(photos=[Photo(str(tmp_path / f"{i}.jpg")) for i in range(3)])
    project.results.model = {"origin": [0, 0, 0]}
    project.results.cameras = [CameraResult("0.jpg", True, [0, 0, 0], [0, 0, 0])]
    DenseOptions(scale=0.25).store(project)
    state.set_project(project, tmp_path / "p.pgproj")
    page = process_page.ProcessPage(state)
    saves = []
    window = queue_window.QueueWindow(state, page, lambda: saves.append(1) or queue.saved, page)
    page.queue_active = lambda: window.active
    window.fail, window.hold, window.saved = set(), set(), True
    queue = window
    window.ran, window.slept, window.awake, window.saves = ran, slept, awake, saves

    def until(done, seconds=10):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)
        assert done()

    window.until = until
    window.open()
    yield window
    window.hold.clear()
    page.cancel(wait=True)
    window.close()


def test_steps_run_in_order_and_each_is_saved(queue):
    assert [s.isChecked() for s in queue.switches.values()] == [True] * 3
    queue.start()
    assert queue.page.queue_button.text() == "Show Overnight Queue"
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert [k for k, _ in queue.ran] == ["sparse", "dense", "ortho"]
    assert set(queue.status.values()) == {"done"} and len(queue.saves) == 3
    assert queue.awake == [True, False] and queue.slept == []
    assert not queue.state.project.settings.get("ortho_not_current")
    queue.close()
    queue.open()  # everything is current now, so nothing is on
    assert not any(s.isChecked() for s in queue.switches.values())
    assert not queue.start_button.isEnabled()


def test_settings_are_held_from_the_start(queue):
    queue.hold.add("sparse")
    queue.start()
    queue.until(lambda: queue.ran)
    DenseOptions(scale=1.0).store(queue.state.project)
    queue.hold.clear()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert dict(queue.ran)["dense"] == 0.25
    assert DenseOptions.of(queue.state.project).scale == 1.0  # the panel keeps the new choice
    assert queue.state.project.settings["dense_used"]["scale"] == 0.25


def test_a_failed_step_stops_the_rest_without_a_box(queue):
    queue.fail.add("dense")
    queue.after.setCurrentIndex(1)
    queue.start()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert queue.status == {"sparse": "done", "dense": "failed", "ortho": "skipped"}
    assert "disk is full" in queue.details["dense"]
    assert queue._rest_at is not None  # still goes to sleep, after the countdown
    queue._rest_at = 0
    queue._tick()
    assert queue.slept == ["sleep"]


def test_stopping(queue):
    queue.hold.add("dense")
    queue.after.setCurrentIndex(2)
    queue.start()
    queue.until(lambda: len(queue.ran) == 2)
    queue.stop()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert queue.status == {"sparse": "done", "dense": "cancelled", "ortho": "skipped"}
    assert queue._rest_at is None and queue.slept == []  # never after being stopped by hand


def test_stop_after_this_step(queue):
    queue.hold.add("sparse")
    queue.start()
    queue.until(lambda: queue.ran)
    queue._ask_stop_after()
    queue.hold.clear()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert [k for k, _ in queue.ran] == ["sparse"]
    assert queue.status["dense"] == "skipped"


def test_an_unsaved_project_keeps_the_pc_on(queue):
    queue.saved = False
    queue.after.setCurrentIndex(2)
    queue.start()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert queue.status["sparse"] == "failed" and queue._rest_at is None


def test_closing_the_countdown_calls_it_off(queue):
    queue.after.setCurrentIndex(2)
    queue.start()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert queue._rest_at is not None
    queue.close()
    assert queue._rest_at is None and queue.slept == [] and queue.awake[-1] is False


def test_waiting_for_a_time(queue):
    now = datetime(2026, 12, 25, 21, 0)
    assert queue_window.next_time(22, 0, now) == datetime(2026, 12, 25, 22, 0)
    assert queue_window.next_time(20, 30, now) == datetime(2026, 12, 26, 20, 30)
    queue.when.setCurrentIndex(1)
    queue.start()
    assert queue.phase == queue_window.WAITING and not queue.ran and queue.awake == [True]
    queue._start_at = datetime(2000, 1, 1)
    queue._tick()
    queue.until(lambda: queue.phase == queue_window.ENDED)
    assert len(queue.ran) == 3


def test_opening_another_project_ends_the_queue(queue):
    queue.when.setCurrentIndex(1)
    queue.start()
    queue.state.set_project(Project(), None)
    assert queue.phase == queue_window.SETUP and not queue.active
    assert not queue.page.queue_button.isEnabled()  # not calibrated


def test_settings_are_locked_while_a_step_runs(queue):
    page = queue.page
    queue.hold.add("dense")
    page.show_section("dense")
    assert page.run(queue_window.STEPS[1])
    queue.until(lambda: queue.ran)
    assert not any(w.isEnabled() for w in (page.options_panel, page.ortho_panel,
                                           page.splat_panel, page.preview_switch,
                                           page.dense_panel.more))
    assert page.dense_panel.view_report.isEnabled()
    queue.hold.clear()
    queue.until(lambda: not page.busy)
    assert all(w.isEnabled() for w in (page.options_panel, page.ortho_panel, page.splat_panel,
                                       page.preview_switch, page.dense_panel.more))
