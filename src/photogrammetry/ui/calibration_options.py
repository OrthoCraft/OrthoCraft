"""The settings in the Calibration side panel."""

from __future__ import annotations

import json
from dataclasses import asdict, fields

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QInputDialog,
                               QLabel, QMenu, QMessageBox, QPushButton, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from photogrammetry.core.options import SCALES, TEMPLATES, CalibrationOptions
from photogrammetry.pipeline.sfm import placing_colmap

from .new_project_dialog import settings as app_settings
from .state import AppState
from .widgets import ChipRow, muted

LABEL_WIDTH = 86
ON_OFF = ((False, "Off"), (True, "On"))
TEMPLATE_KEY = "calibration/templates"

TEMPLATE_HELP = {
    "grid": "Straight-down grid flights. Each photo is compared with its 24 nearest.",
    "oblique": "Tilted photos. Each photo is compared with its 40 nearest.",
    "corridor": "Long strips such as roads. Favours photos taken one after another.",
    "free": "Hand-flown or ground photos. Compares more pairs, so it is slower.",
    "custom": "You choose how photos are paired, under More Options."}
PIPELINES = (
    ("standard", "Standard", "Places all the photos together."),
    ("alternative", "Alternative",
     "For straight-down flights with good GPS over flat, plain ground such as fields. Places "
     "photos one at a time, guided by GPS. Needs 75% of photos located and no more than 5% "
     "tilted over 35 degrees."),
    ("accurate", "Accurate Geolocation and Orientation",
     "Trusts the positions and camera angles recorded in the photos. For PPK or RTK flights. "
     "Every photo needs both."))
INTERNALS = (("all", "Low", "Adjusts all the camera internals."),
             ("leading", "Medium", "Adjusts only the focal length and main distortion."),
             ("prior", "High", "Keeps the internals close to their starting values."),
             ("none", "Fixed", "Keeps the lens values found while placing the photos, and doesn't adjust them "
              "to fit GPS or control."))
EXTERNALS = (("low", "Low", "Lets camera positions move well away from their GPS."),
             ("standard", "Standard", "Keeps cameras within about half a metre of their GPS, "
                                      "after a common shift."),
             ("high", "High", "Holds cameras to the accuracy recorded in the photos."))
SCALE_HELP = {2.0: "Double size. Very slow.", 1.0: "Original size.",
              0.75: "Three quarter size. Faster.", 0.5: "Half size.",
              0.25: "Quarter size.", 0.125: "Eighth size. Fast, less accurate."}


def saved_templates() -> dict:
    try:
        return dict(json.loads(app_settings().value(TEMPLATE_KEY, "{}", str)))
    except (ValueError, TypeError):
        return {}


def store_templates(templates: dict) -> None:
    app_settings().setValue(TEMPLATE_KEY, json.dumps(templates))


class CalibrationPanel(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.options = CalibrationOptions()
        self._loading = False
        self._locked = False
        self._show: dict[str, object] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 4, 0, 4)
        column.setSpacing(8)

        # The header's gear menu; the page puts it beside the title.
        self.gear = QToolButton(objectName="gear")
        self.gear.setText("\ue713")  # the Windows settings gear
        self.gear.setToolTip("More Settings")
        self.gear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.gear.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.gear)
        menu.setToolTipsVisible(True)
        export = menu.addAction("Export Cameras")
        export.setCheckable(True)
        export.setToolTip("Saves camera internals and externals as CSV files.")
        export.toggled.connect(lambda on: self._set("export_cameras", on))
        self._show["export_cameras"] = export.setChecked
        menu.addSeparator()
        reset = menu.addAction("Reset to Defaults")
        reset.triggered.connect(lambda: self.apply(CalibrationOptions()))
        menu.addAction("Save as Template…").triggered.connect(lambda: self._save_template())
        self.load_menu = menu.addMenu("Load Template")
        self.delete_menu = menu.addMenu("Delete Template")
        self._changers = (export, reset, self.load_menu.menuAction())  # unavailable when locked
        menu.aboutToShow.connect(self._list_templates)
        self.gear.setMenu(menu)

        grid = self._grid(column)
        self._line(grid, "Template", self._choice(
            "template", [(v, t, TEMPLATE_HELP[v]) for v, t in TEMPLATES]))
        self._line(grid, "Pipeline", self._choice("pipeline", PIPELINES))
        scale = self._segment("image_scale", SCALES)
        for chip, (value, _) in zip(scale.findChildren(QPushButton), SCALES):
            chip.setToolTip(SCALE_HELP[value])
        self.scale_label = self._line(grid, "Image Scale", scale)

        self.more = QPushButton(objectName="more")
        self.more.setCheckable(True)
        self.more.setChecked(True)  # open until the user closes it
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.toggled.connect(lambda _: self._enable())
        column.addWidget(self.more)
        self.extra = QWidget()
        inner = QVBoxLayout(self.extra)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        column.addWidget(self.extra)

        grid = self._grid(inner)
        keypoints = self._segment("keypoints_mode", (("auto", "Auto"), ("custom", "Custom")))
        self._line(grid, "Keypoints", keypoints, "The most features taken from each photo. "
                                                 "Auto is 10,000.")
        self.keypoints = self._number("keypoints", 1000, 100000)
        self.keypoints_label = self._line(grid, "", self.keypoints)
        counts = self._segment("neighbours_mode", (("auto", "Auto"), ("custom", "Custom")))
        self._line(grid, "Nearest Neighbours", counts,
                   "How many of the closest photos each one is compared with. Auto follows "
                   "the template. Fewer is faster.")
        self.neighbours = self._number("neighbours", 4, 200)
        self.neighbours_label = self._line(grid, "", self.neighbours)
        caps = self._segment("match_cap_mode", (("auto", "Auto"), ("custom", "Custom")))
        self._line(grid, "Matches per Pair", caps,
                   "The most matches between two photos used to place them. Auto uses all. "
                   "Fewer places large flights much faster.")
        self.match_cap = self._number("match_cap", 50, 20000)
        self.match_cap_label = self._line(grid, "", self.match_cap)
        self.gpu_placing = self._segment("gpu_placing", ON_OFF)
        self.gpu_label = self._line(grid, "GPU Placing", self.gpu_placing,
                                    "Places the photos on the graphics card, which is faster "
                                    "on large flights. Uses a community build of COLMAP.")
        self._line(grid, "Internals Confidence", self._choice("internal", INTERNALS),
                   "Focal length and lens distortion.")
        self.fixed_warning = QLabel("Fixed can put heights off by a foot or more. Use Low "
                                    "unless you trust the lens values.", wordWrap=True)
        self.fixed_warning.setProperty("tone", "warn")
        grid.addWidget(self.fixed_warning, grid.rowCount(), 0, 1, 2)
        self._on_off(grid, "joint_control", "Joint Optimization",
                     "Solves the camera internals and the control points together. "
                     "On is more accurate.")
        self.external = self._choice("external", EXTERNALS)
        self._line(grid, "Externals Confidence", self.external, "Camera positions.")

        self.matching = QWidget()
        box = QVBoxLayout(self.matching)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(muted("Custom Matching"))
        self._check(box, "use_time", "Use Capture Time")
        self._counted(box, "Neighbouring Images", self._number("time_neighbours", 1, 50))
        self._check(box, "use_triangulation", "Use Position Triangulation")
        self._check(box, "use_distance", "Use Distance")
        self._counted(box, "Times the Shot Spacing", self._number("relative_distance", 1, 50, True))
        self._check(box, "use_points", "Use Ground Point Marks")
        self._counted(box, "Image Pairs per Point", self._number("pairs_per_point", 1, 100))
        self._check(box, "time_across_cameras", "Use Time for Multiple Cameras")
        inner.addWidget(self.matching)

        inner.addWidget(QLabel("<b>Rematch</b>"))
        grid = self._grid(inner)
        self._line(grid, "Rematch Photos",
                   self._segment("rematch", (("auto", "Auto"),) + ON_OFF[::-1]),
                   "Compares more photos once they are placed, which adds several minutes. "
                   "Auto does it only when some photos could not be placed.")

        grid = self._grid(inner)
        self._on_off(grid, "verified_matching", "Verified Matching",
                     "Searches again for matches that fit the geometry. Slower.")
        self._on_off(grid, "auto_itps", "Automatic ITPs",
                     "Makes tie points where straight lines cross, such as paint marks and roof "
                     "corners. Adds several minutes.")
        self._on_off(grid, "relative_confidence", "Relative Confidence",
                     "Adds a Confidence view in 3D View, green where points are reliable "
                     "and red where they are weak.")
        self._on_off(grid, "vertex_conversion", "Vertex Conversion",
                     "Points marked on photos and set to Off tie the photos together. "
                     "Their coordinates are ignored.")

        state.project_replaced.connect(self.load)
        state.photos_changed.connect(self._enable)
        self.load()

    # Building blocks -----------------------------------------------------

    def _grid(self, layout) -> QGridLayout:
        """Labels on the left, controls on the right."""
        holder = QWidget()
        grid = QGridLayout(holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        grid.setColumnMinimumWidth(0, LABEL_WIDTH)
        grid.setColumnStretch(1, 1)
        layout.addWidget(holder)
        return grid

    def _line(self, grid, label: str, control: QWidget, tip: str = ""):
        """A label level with the middle of its control; hovering either explains it."""
        row = grid.rowCount()
        name = muted(label)
        name.setFixedWidth(LABEL_WIDTH)
        name.setMinimumHeight(max(control.sizeHint().height(), control.minimumHeight()))
        name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if tip:
            name.setToolTip(tip)
            if not control.toolTip():
                control.setToolTip(tip)
        grid.addWidget(name, row, 0, Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(control, row, 1, Qt.AlignmentFlag.AlignVCenter)
        return name

    def _on_off(self, grid, name: str, label: str, text: str) -> None:
        self._line(grid, label, self._segment(name, ON_OFF), text)

    def _check(self, box, name: str, text: str) -> None:
        check = QCheckBox(text)
        check.toggled.connect(lambda on: self._set(name, on))
        box.addWidget(check)
        self._show[name] = check.setChecked

    def _counted(self, box, label: str, spin) -> None:
        grid = self._grid(box)
        grid.setColumnMinimumWidth(0, 160)
        grid.addWidget(muted(label), 0, 0)
        grid.addWidget(spin, 0, 1)

    def _choice(self, name: str, items) -> QComboBox:
        combo = QComboBox()
        for value, title, tip in items:
            combo.addItem(title, value)
            combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        # Hovering the closed box explains the current choice.
        combo.currentIndexChanged.connect(
            lambda i: combo.setToolTip(combo.itemData(i, Qt.ItemDataRole.ToolTipRole)))
        combo.setToolTip(items[0][2])
        combo.setMinimumContentsLength(8)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.currentIndexChanged.connect(lambda _: self._set(name, combo.currentData()))
        self._show[name] = lambda v: combo.setCurrentIndex(max(combo.findData(v), 0))
        return combo

    def _segment(self, name: str, items) -> QWidget:
        values = [value for value, _ in items]
        row = ChipRow(tuple((title, str(value)) for value, title in items))
        row.setObjectName("segment")
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row.layout().setContentsMargins(3, 3, 3, 3)
        row.layout().setSpacing(2)
        row.picked.connect(lambda i: self._set(name, values[i]))
        self._show[name] = lambda v: row.setCurrentIndex(values.index(v) if v in values else 0)
        return row

    def _number(self, name: str, low, high, decimal=False):
        spin = QDoubleSpinBox() if decimal else QSpinBox()
        spin.setRange(low, high)
        if decimal:
            spin.setDecimals(1)
        spin.valueChanged.connect(lambda v: self._set(name, v))
        self._show[name] = spin.setValue
        return spin

    # State ---------------------------------------------------------------

    def set_locked(self, locked: bool) -> None:
        """Show the settings without letting them change."""
        self._locked = locked
        self._enable()

    def load(self) -> None:
        self.options = CalibrationOptions.of(self.state.project)
        self._loading = True
        for name, show in self._show.items():
            show(getattr(self.options, name))
        self._loading = False
        self._enable()

    def apply(self, options: CalibrationOptions) -> None:
        """Replace every setting at once."""
        options.store(self.state.project)
        self.load()
        self.state.set_modified()

    # Templates -----------------------------------------------------------

    def _save_template(self, name: str | None = None) -> None:
        if name is None:
            name, ok = QInputDialog.getText(self, "Save as Template", "Template name:")
            if not ok:
                return
        name = name.strip()
        templates = saved_templates()
        if not name:
            return
        if name in templates and QMessageBox.question(
                self, "Save as Template", f"Replace the template \"{name}\"?") \
                != QMessageBox.StandardButton.Yes:
            return
        templates[name] = asdict(self.options)
        store_templates(templates)

    def _load_template(self, name: str) -> None:
        saved = saved_templates().get(name, {})
        self.apply(CalibrationOptions(**{f.name: saved[f.name] for f in fields(CalibrationOptions)
                                         if f.name in saved}))

    def _delete_template(self, name: str) -> None:
        templates = saved_templates()
        templates.pop(name, None)
        store_templates(templates)

    def _list_templates(self) -> None:
        names = sorted(saved_templates(), key=str.lower)
        for menu, act in ((self.load_menu, self._load_template),
                          (self.delete_menu, self._delete_template)):
            menu.clear()
            for name in names:
                menu.addAction(name.replace("&", "&&")).triggered.connect(
                    lambda _=False, n=name, f=act: f(n))
            menu.setEnabled(bool(names) and not (self._locked and menu is self.load_menu))

    def _set(self, name: str, value) -> None:
        if self._loading:
            return
        setattr(self.options, name, value)
        self.options.store(self.state.project)
        self._enable()
        self.state.set_modified()

    def _enable(self) -> None:
        o = self.options
        open_ = self.more.isChecked()
        self.more.setText(("\u25be" if open_ else "\u25b8") + "  More Options")
        self.extra.setVisible(open_)
        self.matching.setVisible(o.template == "custom")
        if o.template == "custom" and not open_:
            self.more.setChecked(True)
        for widget in (self.keypoints_label, self.keypoints):
            widget.setVisible(o.keypoints_mode == "custom")
        for widget in (self.neighbours_label, self.neighbours):
            widget.setVisible(o.neighbours_mode == "custom")
        for widget in (self.match_cap_label, self.match_cap):
            widget.setVisible(o.match_cap_mode == "custom")
        for widget in (self.gpu_label, self.gpu_placing):  # only with the build present
            widget.setVisible(placing_colmap() is not None)
        self.fixed_warning.setVisible(o.internal == "none")
        for control in self.findChildren(QWidget):
            if isinstance(control, (QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, ChipRow)):
                control.setEnabled(not self._locked)
        for action in self._changers:
            action.setEnabled(not self._locked)
        # The accurate pipeline decides this one itself.
        self.external.setEnabled(not self._locked and o.pipeline != "accurate")
        sizes = {(p.width, p.height) for p in self.state.project.photos if p.enabled and p.width}
        tip = "The photo size used to find matching features."
        if sizes:
            width, height = max(sizes)
            tip += (f"\nNow {round(width * o.image_scale):,} \u00d7 "
                    f"{round(height * o.image_scale):,} pixels.")
        self.scale_label.setToolTip(tip)
