"""Main window: page navigation, project files and the status bar."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
                               QMainWindow, QMenu,
                               QMessageBox, QPushButton, QStackedWidget, QStatusBar, QVBoxLayout,
                               QWidget)

from photogrammetry import APP_NAME
from photogrammetry.core import photos as photos_mod
from photogrammetry.core import sample
from photogrammetry.core.project import PROJECT_SUFFIX, Project

from . import recent, theme
from .gcp_page import GcpPage
from .linework import LineworkPanel
from .map_page import MapPage
from .new_project_dialog import NewProjectDialog
from .photos_page import PhotosPage
from .process_page import ProcessPage
from .recent import RecentCard
from .report_page import ReportPage
from .state import TOOL_PAN, AppState
from .view3d import View3D
from .widgets import SideNav, button
from .workers import run_task

PAGES = ("Photos", "Control Points", "Processing", "Orthomosaic", "3D View", "Report")
FILTER = f"Photogrammetry project (*{PROJECT_SUFFIX})"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.state = AppState()
        self.resize(1400, 880)

        self.setAcceptDrops(True)
        self.nav = SideNav(PAGES)

        self.photos_page = PhotosPage(self.state)
        self.gcp_page = GcpPage(self.state)
        self.process_page = ProcessPage(self.state)
        self.map_page = MapPage(self.state)
        self.view3d = View3D(self.state)
        self.report_page = ReportPage(self.state)
        self.stack = QStackedWidget()
        for page in (self.photos_page, self.gcp_page, self.process_page,
                     self._with_tools(self.map_page), self._with_tools(self.view3d),
                     self.report_page):
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._go)

        # The status bar sits beside the sidebar, not under it.
        self.status = QStatusBar()
        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._sidebar())
        column = QVBoxLayout()
        column.setContentsMargins(10, 10, 10, 0)
        column.setSpacing(0)
        column.addWidget(self.stack, 1)
        column.addWidget(self.status)
        row.addLayout(column, 1)
        self.setCentralWidget(central)
        self.nav.setCurrentRow(0)

        self.cursor_label = QLabel()
        self.status.addPermanentWidget(self.cursor_label)
        self.map_page.cursor_moved.connect(self.cursor_label.setText)
        self.state.message.connect(lambda m: self.status.showMessage(m, 8000))
        self.state.modified_changed.connect(self._title)
        for signal in (self.state.project_replaced, self.state.photos_changed,
                       self.state.points_changed):
            signal.connect(self._counts)
        self.photos_page.next_requested.connect(self._leave_photos)
        # Autosave: a moment after the last change, so a burst of edits is one write.
        self.autosave = QTimer(self, singleShot=True, interval=1500)
        self.autosave.timeout.connect(self._autosave)
        self.state.modified_changed.connect(self._schedule_autosave)
        self.recent = RecentCard(central)
        self.recent.chosen.connect(self.open_project)
        self.stack.installEventFilter(self)
        self._counts()
        self._set_stage("start")

    def _set_stage(self, stage: str) -> None:
        """"start": no project. "photos": a new one, adding images. "all": everything."""
        self.stage = stage
        opened = stage != "start"
        for i, item in enumerate(self.nav.items):
            item.setEnabled(stage == "all" or (stage == "photos" and i == 0))
        if stage != "all":
            self.nav.setCurrentRow(0)
        self.stack.setEnabled(opened)
        # Only while locked: a permanent effect would break the 3D view.
        if opened:
            self.stack.setGraphicsEffect(None)
        else:
            faded = QGraphicsOpacityEffect(self.stack)
            faded.setOpacity(0.45)
            self.stack.setGraphicsEffect(faded)
        for action in (self.save_action, self.save_as_action):
            action.setEnabled(opened)
        self.save_button.setEnabled(opened)
        self.photos_page.set_guided(stage == "photos")
        self.recent.setVisible(not opened and self.recent.refresh() > 0)
        self._place_recent()
        self._title()

    def _place_recent(self) -> None:
        area = self.stack.geometry()
        self.recent.move(area.center() - self.recent.rect().center())
        self.recent.raise_()

    def eventFilter(self, obj, event):
        if obj is self.stack and event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            self._place_recent()
        return super().eventFilter(obj, event)

    def _schedule_autosave(self) -> None:
        if self.state.modified and self.state.path:
            self.autosave.start()

    def _autosave(self) -> bool:
        """Save quietly; a failure is reported in the status bar, not a popup."""
        self.autosave.stop()
        if not (self.state.modified and self.state.path):
            return not self.state.modified
        try:
            self.state.project.save(self.state.path)
        except OSError as exc:
            self.state.message.emit(f"Autosave failed: {exc}")
            return False
        self.state.set_modified(False)
        return True

    def _leave_photos(self) -> None:
        self._set_stage("all")
        self.nav.setCurrentRow(1)

    def _with_tools(self, view: QWidget) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(view, 1)
        row.addWidget(LineworkPanel(self.state))
        return holder

    def _go(self, index: int) -> None:
        # Leaving the drawing pages drops the tool, so a stray click can't add linework.
        if PAGES[index] not in ("Orthomosaic", "3D View"):
            self.state.set_tool(TOOL_PAN)
        self.stack.setCurrentIndex(index)

    def _sidebar(self) -> QWidget:
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(220)
        column = QVBoxLayout(rail)
        column.setContentsMargins(10, 16, 10, 14)
        column.setSpacing(6)

        brand = QHBoxLayout()
        brand.setSpacing(8)
        logo = QLabel()
        ratio = self.devicePixelRatioF()
        pix = QPixmap(str(theme.LOGO)).scaledToHeight(
            round(34 * ratio), Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(ratio)
        logo.setPixmap(pix)
        brand.addWidget(logo)
        self.title_label = QLabel(objectName="title", wordWrap=True)
        brand.addWidget(self.title_label, 1)
        column.addLayout(brand)
        column.addSpacing(12)
        column.addWidget(self.nav)
        column.addStretch(1)

        self.saved_label = QLabel(objectName="saved")
        column.addWidget(self.saved_label, 0, Qt.AlignmentFlag.AlignHCenter)
        for text, keys, slot in (("New", QKeySequence.StandardKey.New, self.new_project),
                                 ("Open…", QKeySequence.StandardKey.Open, self.open_dialog),
                                 ("Save", QKeySequence.StandardKey.Save, self.save)):
            widget = button(text, slot)
            column.addWidget(widget)
            action = self._shortcut(text, keys, slot)
            if slot == self.save:
                self.save_button, self.save_action = widget, action
        more = QPushButton("More ▾")
        menu = QMenu(more)
        for text, keys, slot in (
                ("Save as…", QKeySequence.StandardKey.SaveAs, self.save_as),
                ("Create sample project…", None, self.create_sample),
                ("Exit", QKeySequence.StandardKey.Quit, self.close)):
            action = self._shortcut(text, keys, slot)
            menu.addAction(action)
            if slot == self.save_as:
                self.save_as_action = action
        more.setMenu(menu)
        column.addWidget(more)
        return rail

    def _shortcut(self, text, keys, slot) -> QAction:
        """An action that works from anywhere in the window."""
        action = QAction(text, self)
        if keys is not None:
            action.setShortcut(keys)
        action.triggered.connect(lambda _=False: slot())
        self.addAction(action)
        return action

    def dragEnterEvent(self, event):
        if self.stage != "start" and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = []
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile()) if url.isLocalFile() else None
            if path and path.is_dir():
                paths += photos_mod.find_photos(path)
            elif path and path.suffix.lower() in (".jpg", ".jpeg", ".tif", ".tiff"):
                paths.append(path)
        event.acceptProposedAction()
        # After the drop has returned, so the dialogs don't hold up the source window.
        QTimer.singleShot(0, lambda: self._dropped(paths))

    def _dropped(self, paths) -> None:
        if not paths:
            QMessageBox.information(self, "Add Photos", "No JPEG or TIFF photos in what was dropped.")
            return
        self.nav.setCurrentRow(0)
        self.photos_page.import_photos(paths)

    def _counts(self) -> None:
        self.nav.items[0].set_count(len(self.state.project.photos))
        self.nav.items[1].set_count(len(self.state.project.points))

    def _title(self) -> None:
        if getattr(self, "stage", "start") == "start":
            self.setWindowTitle(APP_NAME)
            self.title_label.setText("No Project")
        else:
            name = self.state.project.name
            self.setWindowTitle(f"{name}{' *' if self.state.modified else ''} - {APP_NAME}")
            self.title_label.setText(name)
        self.saved_label.setText("Unsaved changes" if self.state.modified else "")

    # Project files -------------------------------------------------------

    def _confirm_discard(self) -> bool:
        if not self.state.modified or (self.state.path and self._autosave()):
            return True
        B = QMessageBox.StandardButton
        answer = QMessageBox.question(self, APP_NAME, f"Save changes to {self.state.project.name}?",
                                      B.Save | B.Discard | B.Cancel, B.Save)
        return answer == B.Discard or (answer == B.Save and self.save())

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        dialog = NewProjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        path = dialog.path()
        try:
            path.parent.mkdir(exist_ok=True)
            project = Project(name=path.stem)
            project.save(path)
        except OSError as exc:
            QMessageBox.critical(self, "New Project", f"Couldn't create {path}:\n{exc}")
            return
        self.state.set_project(project, path)
        recent.add(path)
        self._set_stage("photos")

    def open_dialog(self) -> None:
        if self._confirm_discard():
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", FILTER)
            if path:
                self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        try:
            project = Project.load(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.critical(self, "Open project", f"Couldn't open {path}:\n{exc}")
            return False
        self.state.set_project(project, Path(path))
        recent.add(path)
        self._set_stage("all")
        return True

    def save(self) -> bool:
        return self._write(self.state.path) if self.state.path else self.save_as()

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save project",
                                              self.state.project.name + PROJECT_SUFFIX, FILTER)
        if not path:
            return False
        path = Path(path).with_suffix(PROJECT_SUFFIX)
        self.state.project.name = path.stem
        return self._write(path)

    def _write(self, path: Path) -> bool:
        try:
            self.state.project.save(path)
        except OSError as exc:
            QMessageBox.critical(self, "Save project", str(exc))
            return False
        self.state.path = path
        recent.add(path)
        self.state.set_modified(False)
        self.state.message.emit(f"Saved {path}")
        return True

    def create_sample(self) -> None:
        if not self._confirm_discard():
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for the sample project")
        if not folder:
            return
        target = Path(folder) / "sample-site"
        if (target / f"sample{PROJECT_SUFFIX}").exists():
            self.open_project(target / f"sample{PROJECT_SUFFIX}")
            return
        path = run_task(self, "Creating sample project", lambda _p: sample.build(target))
        if path:
            self.open_project(path)

    def closeEvent(self, event):
        if not self._confirm_discard():
            event.ignore()
            return
        self.view3d.shutdown()
        event.accept()
