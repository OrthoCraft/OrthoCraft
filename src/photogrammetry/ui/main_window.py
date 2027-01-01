"""Main window: page navigation, project files and the status bar."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFrame,
                               QGraphicsOpacityEffect, QHBoxLayout, QLabel,
                               QMainWindow, QMenu,
                               QMessageBox, QPushButton, QScrollArea, QStackedWidget, QStatusBar, QVBoxLayout,
                               QWidget)

from photogrammetry import APP_NAME
from photogrammetry.core import linework as geometry, photos as photos_mod
from photogrammetry.core.preview import full_is_current
from photogrammetry.core.project import (KIND_POINT, KIND_POLYGON, OLD_SUFFIXES, PROJECT_SUFFIX,
                                        Project)
from photogrammetry.pipeline import STAGES

from . import actions, recent, theme
from .gcp_page import GcpPage
from .linework_panel import LineworkDock, LineworkPanel
from .map_page import MapPage
from .new_project_dialog import NewProjectDialog
from .photos_page import PhotosPage
from .process_page import SECTIONS, ProcessPage
from .recent import RecentCard
from .queue_window import QueueWindow
from .state import TOOL_PAN, AppState
from .widgets import SideNav, SubNav, button
from .workers import _Progress, run_task

PAGES = ("Photos", "Control Points", "Processing", "Orthomosaic", "3D View")
DRAWING_PAGES = ("Orthomosaic", "3D View")
FILTER = f"{APP_NAME} project (*{PROJECT_SUFFIX})"
OPEN_FILTER = f"{APP_NAME} project (*{PROJECT_SUFFIX} *{' *'.join(OLD_SUFFIXES)})"


CONTROL_DONE = "control_done"  # project setting: Next or Skip was pressed on Control Points
AUTOSAVE_MINUTES = 5


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.state = AppState()
        self._open_section = None
        self.resize(1400, 880)

        self.setAcceptDrops(True)
        self.nav = SideNav(PAGES)
        self.sub_nav = SubNav(SECTIONS)
        for stage in STAGES:
            if not stage.run:  # not built yet
                self.sub_nav.buttons[stage.key].setEnabled(False)
                self.sub_nav.buttons[stage.key].setToolTip("Not built yet.")
        self.nav.insert_below(PAGES.index("Processing"), self.sub_nav)

        self.photos_page = PhotosPage(self.state)
        self.gcp_page = GcpPage(self.state)
        self.process_page = ProcessPage(self.state)
        self.map_page = MapPage(self.state)
        # Made when first opened: the 3D libraries take seconds to load.
        self._view3d = None
        self._view3d_place = QWidget()
        self.linework = LineworkPanel(self.state)
        self.linework.hide()
        self.map_page.dock = LineworkDock(self.linework, self.map_page, self.map_page.row,
                                          self.map_page.linework_slot, self.map_page.map,
                                          other=self.map_page.color_button)
        self.map_page.map.line_menu.connect(self.linework.view_menu)
        self.state.line_finished.connect(self._line_saved)
        self._report_window = None  # likewise, for its plotting library
        self.stack = QStackedWidget()
        for page in (self.photos_page, self.gcp_page, self.process_page,
                     self.map_page, self._view3d_place):
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._go)
        self.sub_nav.chosen.connect(self._section)
        self.process_page.go_to.connect(self.nav.setCurrentRow)
        self.process_page.area_requested.connect(self._draw_area)
        self.process_page.fine_requested.connect(self._fine_detail)
        self.map_page.back_requested.connect(lambda: self._section("dense"))
        processing = self.nav.items[PAGES.index("Processing")]
        self.process_page.progressed.connect(processing.set_count)
        # A new coordinate system would throw away the result of the step that is running.
        self.process_page.progressed.connect(
            lambda running: self.gcp_page.crs_button.setEnabled(running is None))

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
        self.gcp_page.next_requested.connect(self._leave_control)
        self.gcp_page.report_requested.connect(lambda *a: self.report_window.open(*a))
        self.process_page.report_requested.connect(lambda: self.report_window.open())
        self.process_page.dense_report_requested.connect(lambda: self.report_window.open("dense"))
        # Saved as soon as processing ends. Connected ahead of the overnight queue, which
        # starts its next step from the same signal.
        self.process_page.step_ended.connect(lambda *_: self._autosave())
        self.state.save_now.connect(self._autosave)
        self.queue_window = QueueWindow(self.state, self.process_page, lambda: self._autosave(), self)
        self.process_page.queue_active = lambda: self.queue_window.active
        self.process_page.queue_requested.connect(self.queue_window.open)
        self.queue_window.report_requested.connect(lambda *a: self.report_window.open(*a))
        self.autosave = QTimer(self, interval=AUTOSAVE_MINUTES * 60_000)
        self.autosave.timeout.connect(self._timed_save)
        self.autosave.start()
        self.recent = RecentCard(central)
        self.recent.chosen.connect(self.open_project)
        self.stack.installEventFilter(self)
        self._counts()
        self._set_stage("start")
        self._ready_for_3d()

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
        self._lock_processing()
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

    def _timed_save(self) -> None:
        """The regular autosave. It waits while something is processing."""
        if not (self.state.processing or isinstance(QApplication.activeModalWidget(), _Progress)):
            self._autosave()

    def _autosave(self) -> bool:
        """Save quietly; a failure is reported in the status bar, not a popup."""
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

    def _leave_control(self) -> None:
        """Next or Skip on Control Points unlocks Processing and opens Calibration."""
        if not self.state.project.settings.get(CONTROL_DONE):
            self.state.project.settings[CONTROL_DONE] = True
            self.state.set_modified()
        self._lock_processing()
        self._section("align")  # Calibration; nothing starts until it is pressed there

    def _ready_for_3d(self) -> None:
        """Windows rebuilds a window, which vanishes for a moment, when the first 3D view is added
        to it. A hidden native widget from the start means it is already built that way."""
        anchor = QWidget(self)
        anchor.winId()
        anchor.hide()

    @property
    def view3d(self):
        """The 3D View page."""
        if self._view3d is None:
            from .view3d import View3D

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                view = View3D(self.state)
                view.dock = LineworkDock(self.linework, view, view.row, view.linework_slot,
                                         view.plotter.interactor, other=view.fine_button)
                view.line_menu.connect(self.linework.view_menu)
                # Without this the stack shows it for a moment as it goes in, which loads the
                # cloud with a small copy of the view drawn over the page being left.
                view.hide()
                index = self.stack.indexOf(self._view3d_place)
                self.stack.removeWidget(self._view3d_place)
                self.stack.insertWidget(index, view)
                self._view3d_place.deleteLater()
                self._view3d = view
            finally:
                QApplication.restoreOverrideCursor()
        return self._view3d

    @property
    def report_window(self):
        if self._report_window is None:
            from .report_page import ReportWindow

            self._report_window = ReportWindow(self.state, self)
        return self._report_window

    def _go(self, index: int) -> None:
        # Leaving the drawing pages drops the tool, so a stray click can't add or move lines.
        if PAGES[index] not in DRAWING_PAGES:
            self.state.set_tool(TOOL_PAN)
        if PAGES[index] == "3D View":
            self.view3d  # made now if this is the first visit
        self.stack.setCurrentIndex(index)
        # An entry under Processing is lit only while that page is showing.
        self.sub_nav.light(self._open_section if PAGES[index] == "Processing" else None)

    def _section(self, key) -> None:
        """An entry under Processing was clicked, from this page or another."""
        here = self.nav.currentRow() == PAGES.index("Processing")
        if key is None and not here:  # never closes a card from another page
            key = self._open_section
        self._open_section = key
        self.nav.setCurrentRow(PAGES.index("Processing"))
        self.sub_nav.light(key)
        self.process_page.show_section(key)

    def _fine_detail(self) -> None:
        self.nav.setCurrentRow(PAGES.index("3D View"))
        self.view3d.source.setCurrentIndex(self.view3d.source.findData("dense"))
        self.view3d.fine_button.setChecked(self.view3d.fine_button.isEnabled())

    def _draw_area(self) -> None:
        if not full_is_current(self.state.project):
            actions.ensure_preview(self.state, self)  # something to draw on
        self.nav.setCurrentRow(PAGES.index("Orthomosaic"))
        self.map_page.start_area()
        self.state.set_tool(KIND_POLYGON)
        self.state.features_changed.emit()
        self.map_page.map.setFocus()  # for Esc

    def _line_saved(self, index: int) -> None:
        """Say a line was finished. The next autosave writes it."""
        project = self.state.project
        f = project.features[index]
        size = "" if f.kind == KIND_POINT else (
            f", {geometry.length(f, geometry.TOLERANCE[project.crs.unit] * 3):,.1f} "
            f"{project.crs.unit}")
        self.state.message.emit(
            f"{self.state.name_of(index)} added{size}")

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
        pix = QPixmap(str(theme.MARK)).scaledToHeight(
            round(46 * ratio), Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(ratio)
        logo.setPixmap(pix)
        brand.addWidget(logo)
        self.title_label = QLabel(objectName="title", wordWrap=True)
        brand.addWidget(self.title_label, 1)
        column.addLayout(brand)
        column.addSpacing(12)
        # The list of pages scrolls in a short window; the file buttons stay put.
        pages = QScrollArea()
        pages.setObjectName("pages")
        pages.setWidgetResizable(True)
        pages.setFrameShape(QScrollArea.Shape.NoFrame)
        pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget()
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self.nav)
        inner.addStretch(1)
        pages.setWidget(holder)
        pages.viewport().setAutoFillBackground(False)
        holder.setAutoFillBackground(False)
        column.addWidget(pages, 1)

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
        column.addWidget(QLabel("Theme", objectName="theme"))
        self.theme_box = QComboBox()
        for key, name in theme.NAMES:
            self.theme_box.addItem(name, key)
        self.theme_box.setCurrentIndex(self.theme_box.findData(theme.choice()))
        self.theme_box.setToolTip("System follows Windows: Light, or Charcoal when Windows is dark")
        self.theme_box.activated.connect(
            lambda i: theme.choose(QApplication.instance(), self.theme_box.itemData(i)))
        column.addWidget(self.theme_box)
        QApplication.styleHints().colorSchemeChanged.connect(self._windows_scheme)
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
        self._lock_processing()

    def _windows_scheme(self, _scheme) -> None:
        """Windows changed between light and dark: follow it when the theme is System."""
        app = QApplication.instance()
        if theme.choice() == "system" and theme.resolve("system", app) != theme.current:
            theme.paint(app, theme.resolve("system", app))

    def _lock_processing(self) -> None:
        """Processing, and the entries under it, wait for Next or Skip on Control Points."""
        project = self.state.project
        # A job already calibrated without control keeps its way in.
        calibrated = project.results.model is not None
        ready = calibrated or bool(project.settings.get(CONTROL_DONE))
        opened = getattr(self, "stage", "start") == "all"
        self.nav.items[PAGES.index("Processing")].setEnabled(opened and ready)
        self.sub_nav.setEnabled(opened and ready)
        why = ("" if opened and ready else "Open or create a project first" if not opened else
               "Press Next on Control Points first" if project.points else
               "Press Skip on Control Points to go on without them")
        for item in (self.nav.items[PAGES.index("Processing")], *self.sub_nav.buttons.values()):
            item.setToolTip(why)
        onward = self.gcp_page.next_button
        onward.setText("Next" if project.points else "Skip")
        onward.setToolTip("" if project.points else "Go on without control points")

    def _title(self) -> None:
        if getattr(self, "stage", "start") == "start":
            self.setWindowTitle(APP_NAME)
            self.title_label.setText("No Project")
        else:
            name = self.state.project.name
            self.setWindowTitle(f"{APP_NAME} - {name}{' *' if self.state.modified else ''}")
            self.title_label.setText(name)
        self.saved_label.setText("Unsaved changes" if self.state.modified else "")

    # Project files -------------------------------------------------------

    def _confirm_discard(self) -> bool:
        if self.process_page.busy:
            B = QMessageBox.StandardButton
            if QMessageBox.question(self, APP_NAME, "Processing is still running. Stop it?",
                                    B.Yes | B.Cancel, B.Cancel) != B.Yes:
                return False
            self.process_page.cancel(wait=True)
        elif self.queue_window.active:
            B = QMessageBox.StandardButton
            if QMessageBox.question(self, APP_NAME, "The overnight queue is waiting to start. "
                                    "Cancel it?", B.Yes | B.Cancel, B.Cancel) != B.Yes:
                return False
            self.queue_window.stop()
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
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", OPEN_FILTER)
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
        # A project with nothing in it yet is locked as a new one is.
        self._set_stage("all" if project.photos or project.points else "photos")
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
        for suffix in (PROJECT_SUFFIX, *OLD_SUFFIXES):
            if (target / f"sample{suffix}").exists():
                self.open_project(target / f"sample{suffix}")
                return
        from photogrammetry.core import sample

        path = run_task(self, "Creating sample project", lambda _p: sample.build(target))
        if path:
            self.open_project(path)

    def closeEvent(self, event):
        if not self._confirm_discard():
            event.ignore()
            return
        if self._view3d is not None:
            self._view3d.shutdown()
            if self._view3d.card is not None:
                self._view3d.card.clear()
        self.process_page.sparse.shutdown()
        event.accept()
