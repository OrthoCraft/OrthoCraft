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
QPushButton#danger {{ background: #fbe0da; border-color: #f1c1b7; color: #8c3024; }}
QPushButton#danger:hover {{ background: #f7cec5; }}
QPushButton#next {{ background: #2f7fe0; border: 1px solid #2f7fe0; color: #ffffff;
                   font-weight: 600; padding: 6px 22px; }}
QPushButton#next:hover {{ background: #256cc4; }}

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
QStatusBar {{ background: {PAGE}; color: {MUTED}; }}
QProgressBar {{ background: {SOFT}; border: 1px solid {BORDER}; border-radius: 6px;
    text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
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
