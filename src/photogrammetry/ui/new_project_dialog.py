"""New project: its location and name, in one window."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QDir, QSettings, QStandardPaths, Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QVBoxLayout)

from photogrammetry.core.project import OLD_SUFFIXES, PROJECT_SUFFIX

from .widgets import Card, button, chip, muted

FOLDER_KEY = "projects/default_folder"
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(10))}


def settings() -> QSettings:
    return QSettings("Photogrammetry", "Photogrammetry")


def name_problem(name: str) -> str | None:
    """Why Windows wouldn't accept this as a file and folder name."""
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        return 'A name can\'t contain < > : " / \\ | ? or *.'
    if name.endswith("."):
        return "A name can't end with a full stop."
    if name.split(".")[0].upper() in _RESERVED:
        return f"'{name}' is reserved by Windows."
    return None


class NewProjectDialog(QDialog):
    """The project gets its own folder, so its later outputs stay together."""

    def __init__(self, parent=None):
        super().__init__(parent, objectName="sheet")
        self.setWindowTitle("New Project")
        self.resize(640, 400)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(QLabel("New Project", objectName="banner"))
        box = QVBoxLayout()
        box.setContentsMargins(12, 10, 12, 12)
        outer.addLayout(box, 1)

        location = Card("Project Location")
        row = QHBoxLayout()
        self.folder = QLineEdit()
        row.addWidget(self.folder, 1)
        browse = button("Browse…", self._browse)
        browse.setAutoDefault(False)
        row.addWidget(browse)
        location.body.addLayout(row)
        self.make_default = chip("Make this the default projects folder")
        self.make_default.setAutoDefault(False)
        location.body.addWidget(self.make_default, 0, Qt.AlignmentFlag.AlignLeft)
        box.addWidget(location)

        naming = Card("Project Name")
        self.name = QLineEdit(placeholderText="For example, 18000-25-49 Oha St")
        self.name.setMaxLength(80)
        naming.body.addWidget(self.name)
        self.hint = muted()
        self.hint.setMinimumHeight(34)
        naming.body.addWidget(self.hint)
        box.addWidget(naming)
        box.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)
        self.next = button("Next", self._advance, primary=True)
        cancel = button("Cancel", self.reject)
        for b in (self.next, cancel):
            b.setAutoDefault(False)  # Enter is handled by the fields
            row.addWidget(b)
        box.addLayout(row)

        saved = settings().value(FOLDER_KEY, "", str)
        self.make_default.setChecked(bool(saved) and Path(saved).is_dir())
        if not self.make_default.isChecked():
            saved = QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.DocumentsLocation)
        self.folder.setText(QDir.toNativeSeparators(saved))
        for field in (self.folder, self.name):
            field.textChanged.connect(lambda _: self._check())
            field.returnPressed.connect(self._advance)
        self._check()
        self.name.setFocus()

    def path(self) -> Path:
        name = self.name.text().strip()
        return Path(self.folder.text().strip()) / name / f"{name}{PROJECT_SUFFIX}"

    def _check(self) -> None:
        text = self.folder.text().strip()
        folder_ok = bool(text) and Path(text).is_absolute() and Path(text).is_dir()
        name = self.name.text().strip()
        problem = name_problem(name)
        if not folder_ok:
            problem = "Pick a project location that exists."
        # An older project of the same name would share this one's processing folder.
        elif not problem and name and any(self.path().with_name(name + suffix).exists()
                                          for suffix in (PROJECT_SUFFIX, *OLD_SUFFIXES)):
            problem = "A project with that name is already there."
        self.hint.setText(problem or (f"Creates {self.path().parent}" if name else ""))
        self.next.setEnabled(bool(name) and not problem)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Project Location", self.folder.text())
        if folder:
            self.folder.setText(QDir.toNativeSeparators(folder))

    def _advance(self) -> None:
        if not self.next.isEnabled():
            return
        if self.make_default.isChecked():
            settings().setValue(FOLDER_KEY, self.folder.text().strip())
        else:
            settings().remove(FOLDER_KEY)
        self.accept()
