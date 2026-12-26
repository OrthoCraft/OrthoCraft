"""Pastel green theme: colours, palette and style sheet."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
LOGO = RESOURCES / "logo.png"

PAGE = "#eef5ee"       # window background
HEADER = "#c3e2c8"     # selected sidebar entry
RAIL = "#2f6b43"       # sidebar
CARD = "#ffffff"
BORDER = "#d5e7d8"
SOFT = "#f2f8f2"       # panels inside cards
TINT = "#dff0e1"       # quiet buttons, selection
ACCENT = "#a3d3ad"     # selected pills, primary buttons
STRONG = "#2f7d4a"     # card titles, check marks
INK = "#1f3a29"
MUTED = "#647c6b"
VIEWPORT = "#e4efe5"   # behind the map, photos and 3D model

DOWN = (RESOURCES / "chevron-down.svg").as_posix()
UP = (RESOURCES / "chevron-up.svg").as_posix()

STYLE = f"""
QWidget {{ color: {INK}; }}
QMainWindow, QDialog {{ background: {PAGE}; }}
QToolTip {{ background: {CARD}; color: {INK}; border: 1px solid {BORDER}; padding: 4px 6px; }}

#rail {{ background: {RAIL}; }}
QLabel#banner {{ background: {RAIL}; color: #ffffff; font-size: 14pt; font-weight: 600;
                padding: 14px 20px; }}
#rail QLabel {{ color: #ffffff; }}
#rail QLabel#title {{ font-size: 13pt; font-weight: 600; }}
#rail QLabel#saved {{ color: {HEADER}; }}

QPushButton {{ background: {TINT}; border: 1px solid {BORDER}; border-radius: 8px;
               padding: 6px 14px; }}
QPushButton:hover {{ background: #cfe8d3; }}
QPushButton:pressed {{ background: {ACCENT}; }}
QPushButton:disabled {{ background: {SOFT}; color: #9db0a2; }}
QPushButton[primary="true"] {{ background: {ACCENT}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: #92c99d; }}
QPushButton[primary="true"]:disabled {{ background: {SOFT}; border-color: {BORDER};
                                        color: #9db0a2; }}
QPushButton::menu-indicator {{ width: 0; }}

QPushButton[chip="true"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 15px;
                            padding: 6px 14px; min-height: 16px; }}
QPushButton[chip="true"]:hover {{ background: {TINT}; }}
QPushButton[chip="true"]:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QPushButton[chip="true"]:disabled {{ background: {SOFT}; color: #9db0a2; }}
QPushButton#sub {{ background: transparent; border: none; border-radius: 7px; color: #ffffff;
                   text-align: left; padding: 5px 12px; }}
QPushButton#sub:hover {{ background: #3b7d51; }}
QPushButton#sub:checked {{ background: #468a5b; font-weight: 600; }}
QScrollArea, QWidget#plain {{ background: transparent; }}
QWidget#segment {{ background: {SOFT}; border-radius: 9px; }}
QWidget#segment QPushButton[chip="true"] {{ background: transparent; border: none;
    border-radius: 7px; padding: 4px 2px; min-width: 24px; }}
QWidget#segment QPushButton[chip="true"]:hover {{ background: {TINT}; }}
QWidget#segment QPushButton[chip="true"]:checked {{ background: {ACCENT}; font-weight: 600; }}
QPushButton[chip="true"][empty="true"] {{ color: #9db0a2; }}
QToolButton#gear {{ background: transparent; border: none; border-radius: 6px; padding: 2px 6px;
    font-family: "Segoe MDL2 Assets"; font-size: 13pt; color: {STRONG}; }}
QComboBox:disabled {{ color: #9aa39c; background: {SOFT}; }}
QToolButton#gear:hover {{ background: {TINT}; }}
QToolButton#gear::menu-indicator {{ image: none; width: 0; }}
QPushButton#more {{ background: transparent; border: none; text-align: left; padding: 4px 0;
    font-weight: 600; }}
QRadioButton, QCheckBox {{ spacing: 7px; }}
QRadioButton:disabled, QCheckBox:disabled {{ color: #9db0a2; }}
QPushButton#danger {{ background: #fbe0da; border-color: #f1c1b7; color: #8c3024; }}
QPushButton#danger:hover {{ background: #f7cec5; }}
QLabel#locked {{ background: #eef6ef; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 10px; color: {STRONG}; }}
QFrame#changes {{ background: #fff6e3; border: 1px solid #e6bd5a; border-radius: 10px; }}
QFrame#changes QLabel {{ color: #7a5200; background: transparent; border: none; }}
QFrame#changes QTableWidget {{ background: transparent; border: none; color: #7a5200; selection-background-color: #fde3a7; selection-color: #5c3d00; }}
QFrame#changes QHeaderView::section {{ background: #fff6e3; color: #7a5200; border: none; border-bottom: 1px solid #e6bd5a; font-weight: 600; }}
QFrame#editor {{ border: 2px solid #e07b2a; border-radius: 10px; }}
QFrame#editor[bad="true"] {{ border: 3px solid #c9352b; }}
QFrame#editor QLabel {{ border: none; }}
QFrame#editor QLabel#note[moved="true"] {{ color: #a85c00; font-weight: 700; }}
QFrame#editor QLabel#warn {{ color: #c9352b; font-weight: 700; }}
QPushButton#flat {{ background: transparent; border: none; font-size: 13pt; color: #647c6b; padding: 0; }}
QPushButton#flat:hover {{ color: #1f2a22; }}
QWidget#report {{ background: #eef6ef; }}
QTextBrowser#log {{ background: #f8fbf8; border: 1px solid {BORDER}; border-radius: 8px; color: #1f2a22; }}
QLabel#stale {{ background: #fdefc6; border: 1px solid #e6bd5a; border-radius: 9px; padding: 1px 8px; color: #8a5a00; font-weight: 600; }}
QFrame#unlock {{ background: #fdecea; border: 2px solid #c9352b; border-radius: 12px; }}
QFrame#unlock QLabel {{ color: #8f1f17; background: transparent; border: none; }}
QFrame#unlock QLabel#unlockTitle {{ background: #c9352b; color: #ffffff; font-weight: 700; font-size: 12pt; padding: 12px 18px; border-top-left-radius: 9px; border-top-right-radius: 9px; }}
QFrame#unlock QPushButton {{ background: #ffffff; border: 1px solid #e0b4ae; padding: 7px 18px; }}
QFrame#unlock QPushButton#red {{ background: #c9352b; border-color: #c9352b; color: #ffffff; font-weight: 600; }}
QFrame#unlock QPushButton#red:hover {{ background: #ab2a21; }}
QPushButton#next, QPushButton#blue {{ background: #2f7fe0; border: 1px solid #2f7fe0; color: #ffffff;
                   font-weight: 600; padding: 6px 22px; }}
QPushButton#next:hover, QPushButton#blue:hover {{ background: #256cc4; }}
QPushButton#blue:disabled {{ background: {SOFT}; border-color: {BORDER}; color: #9db0a2; }}

QWidget#roles QPushButton[chip="true"] {{ padding: 2px 9px; border-radius: 11px;
                                          min-height: 16px; }}

QDialog#task {{ background: transparent; }}
QDialog#sheet QPushButton {{ border-radius: 15px; padding: 6px 18px; min-height: 16px; }}
QDialog#sheet QLineEdit, QDialog#sheet QComboBox {{ border-radius: 14px; padding: 5px 12px; }}
QDialog#sheet QTableWidget, QDialog#sheet QListWidget {{ border-radius: 12px; }}

QLabel[heading="true"] {{ color: {STRONG}; font-size: 11pt; font-weight: 600; }}
QLabel[muted="true"] {{ color: {MUTED}; }}
QFrame[rule="true"] {{ background: {BORDER}; border: none; max-height: 1px; }}
QFrame[inset="true"] {{ background: {SOFT}; border: none; border-radius: 10px; }}

QLineEdit, QComboBox, QSpinBox {{ background: {CARD}; border: 1px solid {BORDER};
    border-radius: 7px; padding: 4px 8px; selection-background-color: {ACCENT};
    selection-color: {INK}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {STRONG}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({DOWN}); width: 12px; height: 12px; }}
QSpinBox {{ padding-right: 20px; min-width: 24px; }}
QSpinBox::up-button, QSpinBox::down-button {{ subcontrol-origin: border; border: none;
    width: 18px; }}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-arrow {{ image: url({UP}); width: 10px; height: 10px; }}
QSpinBox::down-arrow {{ image: url({DOWN}); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: {TINT};
    selection-color: {INK}; }}

QTableWidget, QListWidget {{ background: {CARD}; alternate-background-color: {SOFT};
    border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER};
    selection-background-color: {TINT}; selection-color: {INK}; outline: none; }}
QTableWidget QComboBox {{ border: none; background: transparent; }}
QListWidget::item {{ padding: 4px; }}
QListWidget::item:selected {{ background: {TINT}; color: {INK}; }}
QHeaderView {{ background: {SOFT}; border: none; }}
QHeaderView::section {{ background: {SOFT}; color: {MUTED}; border: none;
    border-bottom: 1px solid {BORDER}; padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {SOFT}; border: none; }}
QTableView::indicator {{ width: 12px; height: 12px; border: 2px solid {RAIL};
                         border-radius: 8px; background: #d5dad6; }}
QTableView::indicator:checked {{ background: {RAIL}; }}
QFrame#headercap {{ background: {SOFT}; border: none; border-bottom: 1px solid {BORDER}; }}

QSplitter::handle {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle {{ background: #bcd9c1; border-radius: 3px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; border: none; width: 0; height: 0; }}

QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {TINT}; }}
QMenu::item:disabled {{ color: #9db0a2; background: transparent; }}
QPushButton#menudanger {{ background: transparent; border: none; border-radius: 6px;
    padding: 6px 22px; text-align: left; color: #b32425; }}
QPushButton#menudanger:hover {{ background: #fbe9e9; }}
QPushButton#menudanger:disabled {{ color: #d9a9a9; }}
QStatusBar {{ background: {PAGE}; color: {MUTED}; }}
QProgressBar {{ background: {SOFT}; border: 1px solid {BORDER}; border-radius: 6px;
    text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {STRONG}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:disabled {{ background: #b7c4ba; }}
"""


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    palette = QPalette()
    R = QPalette.ColorRole
    for role, color in ((R.Window, PAGE), (R.WindowText, INK), (R.Base, CARD),
                        (R.AlternateBase, SOFT), (R.Text, INK), (R.Button, TINT),
                        (R.ButtonText, INK), (R.Highlight, ACCENT), (R.HighlightedText, INK),
                        (R.PlaceholderText, MUTED), (R.ToolTipBase, CARD), (R.ToolTipText, INK)):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    font = QFont("Segoe UI")
    font.setPointSizeF(9.5)
    app.setFont(font)
    app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(str(RESOURCES / "logo.ico")))
