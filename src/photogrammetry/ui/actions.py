"""Jobs started from more than one page, with their log messages."""

from __future__ import annotations

import time
from collections import Counter

from PySide6.QtWidgets import QMessageBox, QWidget

from photogrammetry.core.changes import calibration_replaced
from photogrammetry.core.log import DONE, ERROR, INFO, explain
from photogrammetry.core.preview import needs_preview, preview_is_current
from photogrammetry.core.project import GroundPoint
from photogrammetry.pipeline import align, automark, ortho

from .state import AppState
from .workers import Cancelled, run_task


def reoptimize(state: AppState, parent: QWidget) -> bool:
    """Fit the calibrated cameras to the marks and control as they are now."""
    if state.processing:
        QMessageBox.information(parent, "Re-optimize", "Wait for processing to finish first.")
        return False
    state.save_now.emit()
    folder = align.work_folder(state.path)
    state.add_log(INFO, "Re-optimize started.", opens="Re-optimize")
    failed, started = [], time.monotonic()

    def work(progress):
        try:
            return align.optimize(state.project, folder, progress)
        except Exception as exc:
            failed.append(exc)
            raise

    result = run_task(parent, "Re-optimizing", work, cancellable=True)
    if result is not None:
        state.project.products, state.project.results = result
        calibration_replaced(state.project, time.monotonic() - started)
        state.add_log(DONE, "Re-optimize finished.", closes="Re-optimize")
        if preview_is_current(state.project):
            state.add_log(INFO, "Made the low resolution preview orthomosaic for the quality report.")
        state.touch(state.products_changed)
        state.save_now.emit()
        return True
    if failed and not isinstance(failed[0], Cancelled):
        state.add_log(ERROR, explain("Re-optimize", failed[0]), closes="Re-optimize")
    else:
        state.add_log(INFO, "Re-optimize was cancelled.", closes="Re-optimize")
    return False


def ensure_preview(state: AppState, parent: QWidget) -> None:
    """Make the report's low resolution orthomosaic if it is wanted and missing.

    Works on any calibrated project, without calibrating again.
    """
    if state.processing or not state.path or not needs_preview(state.project):
        return
    folder = align.work_folder(state.path)
    if not (folder / "model.npz").exists():
        return
    failed = []

    def work(progress):
        try:
            return ortho.preview(state.project, folder, progress)
        except Exception as exc:
            failed.append(exc)
            raise

    made = run_task(parent, "Making the report preview", work, cancellable=True)
    if made:
        state.project.products.preview = made
        state.add_log(DONE, "Made the low resolution preview orthomosaic for the quality report.")
        state.touch(state.products_changed)
    elif failed and not isinstance(failed[0], Cancelled):
        state.add_log(ERROR, explain("The report preview", failed[0]))


def auto_mark(state: AppState, parent: QWidget, point: GroundPoint) -> bool:
    """Find the marked spot in the other photos. Replaces earlier auto marks."""
    if state.processing:
        QMessageBox.information(parent, "Auto-Mark", "Wait for processing to finish first.")
        return False
    found = run_task(parent, "Auto-Mark",
                     lambda progress: automark.find(state.project, point, progress),
                     cancellable=True)
    if found is None:
        return False
    point.clear_auto()
    point.marks.update(found.marks)
    point.auto = list(found.marks)
    point.compare = found.compare
    lines = [f"Auto-Mark marked {len(found.marks)} photos for point {point.name}." if found.marks
             else f"Auto-Mark found no new sure matches for point {point.name}."]
    if found.compare:
        lines.append(f"It also matched {len(found.compare)} of your marked photos, for comparison.")
    if found.edge:
        lines.append(f"Skipped {found.edge} photo{'s' if found.edge > 1 else ''} with the point "
                     "too near the edge.")
    if found.why:
        lines.append("Not marked: " + ", ".join(
            f"{count} {reason}" for reason, count in Counter(found.why.values()).most_common())
            + ".")
    state.add_log(INFO, " ".join(lines))
    state.touch(state.points_changed)
    short = (f"Auto-marked {len(found.marks)} photos for {point.name}" if found.marks else
             f"No new matches for {point.name}; mark more photos by hand")
    state.message.emit(short + (f", skipped {found.edge} near the edge" if found.edge else ""))
    return True
