"""The app's themes: colours, palette and style sheet.

Light is the pastel green look; Forest and Charcoal are dark. Widgets that paint
themselves read the colours here as they paint, so a switch reaches them at once.
"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
LOGO = RESOURCES / "logo.png"
MARK = RESOURCES / "mark.png"  # the logo without its tile, for the sidebar

# A new theme is a row in PALETTES, its name here, and in _EXTRA any fixed colours of its own.
NAMES = (("light", "Light"), ("sand", "Sand"), ("stone", "Stone"), ("forest", "Forest"), ("charcoal", "Charcoal"),
         ("ocean", "Ocean"), ("system", "System"))

# PAGE window; HEADER selected sidebar entry, HEADER_INK its text; RAIL sidebar; SUB chosen
# sidebar sub-entry; SOFT panels inside cards; TINT quiet buttons and selection; ACCENT
# selected pills and primary buttons; STRONG card titles and ticks; VIEWPORT behind the
# map, photos and 3D model; MARK_EDGE round check marks.
_KEYS = ("PAGE", "HEADER", "HEADER_INK", "RAIL", "RAIL_QUIET", "SUB", "CARD", "BORDER", "SOFT",
         "TINT", "ACCENT", "STRONG", "INK", "MUTED", "VIEWPORT", "WARN_BACK", "WARN_EDGE",
         "WARN_INK", "BLUE", "MARK_EDGE")
PALETTES = {name: dict(zip(_KEYS, values)) for name, values in {
    "light": ("#eef5ee", "#c3e2c8", "#1f3a29", "#2f6b43", "#c3e2c8", "#468a5b", "#ffffff",
              "#d5e7d8", "#f2f8f2", "#dff0e1", "#a3d3ad", "#2f7d4a", "#1f3a29", "#647c6b",
              "#e4efe5", "#fff6e3", "#e6bd5a", "#7a5200", "#2f7fe0", "#2f6b43"),
    "forest": ("#151b17", "#36724c", "#ffffff", "#1b3224", "#9db0a2", "#28503a", "#1f2721",
               "#354239", "#28312b", "#2d3c32", "#36724c", "#8fd0a2", "#e4ece6", "#9db0a2",
               "#101512", "#3a2f14", "#8a6a1f", "#f2cf7a", "#2f74cc", "#8fd0a2"),
    "sand": ("#f6f0e6", "#f7c9bf", "#42291f", "#5b4035", "#f7c9bf", "#7a5a4c", "#fffdf9",
             "#e6dac8", "#f8f2e8", "#f3e6d6", "#f5b8ac", "#b0402f", "#3a2b23", "#7a6759",
             "#ece2d3", "#fff3cf", "#dcae3c", "#6d4a00", "#2f7fe0", "#5b4035"),
    "stone": ("#f0f1f2", "#d9dcdf", "#23282c", "#3f464c", "#d9dcdf", "#5a636a", "#ffffff",
              "#dcdfe2", "#f4f5f6", "#e6e9eb", "#c3cad0", "#3f4d58", "#23282c", "#626b72",
              "#e2e5e7", "#fff3cf", "#dcae3c", "#6d4a00", "#2f7fe0", "#3f464c"),
    "ocean": ("#0f1720", "#1d6a80", "#ffffff", "#0b2536", "#9bb0c0", "#143b50", "#17222e",
              "#2c3b4a", "#1f2c39", "#243646", "#1d6a80", "#7fd1e3", "#e3ebf2", "#9bb0c0",
              "#0a1118", "#3a2f14", "#8a6a1f", "#f2cf7a", "#2f74cc", "#7fd1e3"),
    "charcoal": ("#18191a", "#36724c", "#ffffff", "#101112", "#a3a9ac", "#26352c", "#232526",
                 "#3a3d3f", "#2c2e30", "#34383a", "#36724c", "#8fd0a2", "#e8eaeb", "#a3a9ac",
                 "#111213", "#3a2f14", "#8a6a1f", "#f2cf7a", "#2f74cc", "#8fd0a2"),
}.items()}

# Fixed colours of the light look and what stands in for them on dark. Anything not
# listed (marks, linework, pills, white on blue or red) is the same in every theme.
_DARK = {
    "#cfe8d3": "#3a4d40", "#92c99d": "#43855b", "#9db0a2": "#6f7a73", "#9aa39c": "#6f7a73",
    "#3b7d51": "#2a4433", "#6f9c7e": "#566b5d", "#bcd9c1": "#4a5c50", "#b7c4ba": "#56605a",
    "#d5dad6": "#4a524d", "#8a5a00": "#f2cf7a", "#a85c00": "#f2b45a", "#8c3024": "#f3a99d",
    "#96191b": "#f3a99d", "#b03a2a": "#f3a99d", "#b32425": "#f08a8a", "#b3261e": "#f3a99d",
    "#c9352b": "#d9453a", "#fbe0da": "#4a2620", "#f1c1b7": "#6e3a30", "#f7cec5": "#5a2f27",
    "#fbe9e9": "#3d2525", "#fdecea": "#3b1f1d", "#8f1f17": "#f6b8b0", "#e0b4ae": "#6e3a30",
    "#d9a9a9": "#6b4c4c", "#fdefc6": "#4a3c14", "#fff4dc": "#3a2f14", "#fde3a7": "#5c4a1a",
    "#5c3d00": "#ffe6a8", "#dff0e1": "#24412e", "#a3d3ad": "#36724c", "#1f2a22": "#e4ece6",
    "#647c6b": "#9db0a2", "#c9d1ca": "#3b443e", "#6b776d": "#9aa59d", "#7b877d": "#9aa59d", "#8a938b": "#8f9a92",
    "#2f7d4a": "#8fd0a2", "#2f7fe0": "#6aaeff", "#eef6ef": "#24302a", "#f8fbf8": "#202823",
}

# Where a theme's own hue replaces the greens among the fixed colours.
_EXTRA = {
    "stone": {"#cfe8d3": "#d6dbde", "#92c99d": "#b0b9c0", "#9db0a2": "#9aa2a8",
              "#9aa39c": "#9aa2a8", "#3b7d51": "#4d565d", "#6f9c7e": "#838c93",
              "#bcd9c1": "#c6ccd0", "#b7c4ba": "#bfc5c9", "#d5dad6": "#dadddf",
              "#eef6ef": "#f4f5f6", "#f8fbf8": "#f9fafa", "#1f2a22": "#23282c",
              "#647c6b": "#626b72", "#6b776d": "#626b72", "#7b877d": "#737c83",
              "#8a938b": "#737c83", "#2f7d4a": "#2f7d4a"},
    "sand": {"#cfe8d3": "#efdcc4", "#92c99d": "#efa595", "#9db0a2": "#b3a597",
             "#9aa39c": "#b3a597", "#3b7d51": "#6d4f42", "#6f9c7e": "#a08a7e",
             "#bcd9c1": "#dcc9ae", "#b7c4ba": "#cbbfb0", "#d5dad6": "#e3dacd",
             "#eef6ef": "#f8f2e8", "#f8fbf8": "#fbf7f0", "#1f2a22": "#3a2b23",
             "#647c6b": "#7a6759", "#6b776d": "#7a6759", "#7b877d": "#8a786a",
             "#8a938b": "#8a786a", "#2f7d4a": "#2f7d4a",
             # its coral is close to red: warnings and deletes are stronger here
             "#fbe0da": "#f6c4b8", "#f1c1b7": "#d9735f", "#8c3024": "#8a1508",
             "#f7cec5": "#f0b0a1", "#c9352b": "#b31206", "#96191b": "#8a0d0f",
             "#fdecea": "#fbe0da", "#8f1f17": "#7a0f07", "#b32425": "#a10f10"},
    "ocean": {"#cfe8d3": "#2e4457", "#92c99d": "#257e96", "#9db0a2": "#6c7f8e",
              "#9aa39c": "#6c7f8e", "#3b7d51": "#123247", "#6f9c7e": "#557082",
              "#bcd9c1": "#3a5266", "#b7c4ba": "#4c6072", "#d5dad6": "#40525f",
              "#c9d1ca": "#2c3b4a", "#eef6ef": "#1f2c39", "#f8fbf8": "#1b2734", "#1f2a22": "#e3ebf2",
              "#647c6b": "#9bb0c0", "#6b776d": "#93a6b5", "#7b877d": "#93a6b5",
              "#8a938b": "#8798a6", "#2f7d4a": "#7fd1e3"},
}
# Rules one theme needs beyond its colours. Sand's highlight is coral, so its delete button is
# solid red to stand apart.
_SHEET = {
    "sand": "QPushButton#danger { background: #b31206; border-color: #b31206; color: #ffffff; }"
            "QPushButton#danger:hover { background: #8f0e05; }"
            "QPushButton#danger:disabled { background: #f8f2e8; border-color: #e6dac8; color: #b3a597; }",
}
# Palettes drawn on pale paper; the rest swap the fixed colours for dark ones.
LIGHT = {"light", "sand", "stone"}  # palettes drawn on pale paper; the rest swap the fixed colours too
current = "light"  # the palette showing


def tone(colour: str) -> str:
    """A fixed colour of the light look, as it should be in the theme showing."""
    key = colour.lower()
    if own := _EXTRA.get(current, {}).get(key):
        return own
    return colour if current in LIGHT else _DARK.get(key, colour)


def _use(name: str) -> None:
    global current
    current = name
    globals().update(PALETTES[name])


_use("light")

# Ground point colours, the same in every theme: map, 3D views and lists.
CONTROL_PIN, CHECK_PIN, OFF_PIN = "#1e3a8a", "#06c5de", "#9c9c9c"
COMPUTED_PIN = "#22c55e"  # where the photos put a point


def _down() -> str:
    return (RESOURCES / f"chevron-down{'' if current in LIGHT else '-dark'}.svg").as_posix()


def _up() -> str:
    return (RESOURCES / f"chevron-up{'' if current in LIGHT else '-dark'}.svg").as_posix()


def style() -> str:
    """The style sheet for the palette showing."""
    sheet = f"""
QWidget {{ color: {INK}; }}
QMainWindow, QDialog {{ background: {PAGE}; }}
QToolTip {{ background: {CARD}; color: {INK}; border: 1px solid {BORDER}; padding: 4px 6px; }}

#rail {{ background: {RAIL}; }}
QLabel#banner {{ background: {RAIL}; color: #ffffff; font-size: 14pt; font-weight: 600;
                padding: 14px 20px; }}
#rail QLabel {{ color: #ffffff; }}
#rail QLabel#title {{ font-size: 13pt; font-weight: 600; }}
#rail QLabel#saved {{ color: {RAIL_QUIET}; }}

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
QPushButton#sub:checked {{ background: {SUB}; font-weight: 600; }}
QPushButton#sub:disabled {{ background: transparent; color: #6f9c7e; }}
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
QFrame#changes {{ background: {WARN_BACK}; border: 1px solid {WARN_EDGE}; border-radius: 10px; }}
QFrame#changes QLabel {{ color: {WARN_INK}; background: transparent; border: none; }}
QFrame#changes QTableWidget {{ background: transparent; border: none; color: {WARN_INK}; selection-background-color: #fde3a7; selection-color: #5c3d00; }}
QFrame#changes QHeaderView::section {{ background: {WARN_BACK}; color: {WARN_INK}; border: none; border-bottom: 1px solid {WARN_EDGE}; font-weight: 600; }}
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
QFrame#unlock QPushButton {{ background: {CARD}; border: 1px solid #e0b4ae; padding: 7px 18px; }}
QFrame#unlock QPushButton#red {{ background: #c9352b; border-color: #c9352b; color: #ffffff; font-weight: 600; }}
QFrame#unlock QPushButton#red:hover {{ background: #ab2a21; }}
QPushButton#next, QPushButton#blue {{ background: {BLUE}; border: 1px solid {BLUE}; color: #ffffff;
                   font-weight: 600; padding: 6px 22px; }}
QPushButton#next:hover, QPushButton#blue:hover {{ background: #256cc4; }}
QPushButton#next:disabled, QPushButton#blue:disabled {{ background: {SOFT}; border-color: {BORDER}; color: #9db0a2; }}

QWidget#roles QPushButton[chip="true"] {{ padding: 2px 6px; border-radius: 11px;
                                          min-height: 16px; }}

QDialog#task {{ background: transparent; }}
QDialog#sheet QPushButton {{ border-radius: 15px; padding: 6px 18px; min-height: 16px; }}
QDialog#sheet QLineEdit, QDialog#sheet QComboBox {{ border-radius: 14px; padding: 5px 12px; }}
QDialog#sheet QTableWidget, QDialog#sheet QListWidget {{ border-radius: 12px; }}

QLabel[tone="warn"] {{ color: {tone("#8a5a00")}; font-weight: 600; }}
QLabel[tone="bad"] {{ color: {tone("#96191b")}; }}
QLabel[tone="strong"] {{ color: {STRONG}; }}
QLabel[tone="good"] {{ color: {STRONG}; }}
QWidget#queue {{ background: {PAGE}; }}
QFrame#guide {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QWidget#guideBody {{ background: {CARD}; }}
QFrame#job {{ background: {SOFT}; border: 1px solid {BORDER}; border-radius: 10px; }}
QTimeEdit#at {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px 8px; }}
QFrame#cloudview {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#cloudview QLabel, QFrame#cloudview QPushButton {{ font-size: 9pt; }}
QFrame#cloudview QLabel[heading="true"] {{ font-size: 10pt; }}
QFrame#cloudview QPushButton {{ padding: 3px 8px; }}
QFrame#cloudview QPushButton[chip="true"] {{ border-radius: 9px; }}
QFrame#cloudview QWidget#segment QPushButton {{ padding: 3px 2px; min-width: 24px;
                                               min-height: 14px; }}
QLabel#theme {{ color: #ffffff; }}
QLabel[heading="true"] {{ color: {STRONG}; font-size: 11pt; font-weight: 600; }}
QLabel[muted="true"] {{ color: {MUTED}; }}
QFrame[rule="true"] {{ background: {BORDER}; border: none; max-height: 1px; }}
QFrame[inset="true"] {{ background: {SOFT}; border: none; border-radius: 10px; }}

QLineEdit, QComboBox, QSpinBox {{ background: {CARD}; border: 1px solid {BORDER};
    border-radius: 7px; padding: 4px 8px; selection-background-color: {ACCENT};
    selection-color: {INK}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {STRONG}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({_down()}); width: 12px; height: 12px; }}
QSpinBox {{ padding-right: 20px; min-width: 24px; }}
QSpinBox::up-button, QSpinBox::down-button {{ subcontrol-origin: border; border: none;
    width: 18px; }}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-arrow {{ image: url({_up()}); width: 10px; height: 10px; }}
QSpinBox::down-arrow {{ image: url({_down()}); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: {TINT};
    selection-color: {INK}; }}

QTableWidget, QListWidget {{ background: {CARD}; alternate-background-color: {SOFT};
    border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER};
    selection-background-color: {TINT}; selection-color: {INK}; outline: none; }}
QTableWidget#points {{ selection-background-color: #ffd84d; selection-color: #10180f; }}
QTableWidget QComboBox {{ border: none; background: transparent; }}
QListWidget::item {{ padding: 4px; }}
QListWidget::item:selected {{ background: {TINT}; color: {INK}; }}
QHeaderView {{ background: {SOFT}; border: none; }}
QHeaderView::section {{ background: {SOFT}; color: {MUTED}; border: none;
    border-bottom: 1px solid {BORDER}; padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {SOFT}; border: none; }}
QTableView::indicator {{ width: 12px; height: 12px; border: 2px solid {MARK_EDGE};
                         border-radius: 8px; background: #d5dad6; }}
QTableView::indicator:checked {{ background: {MARK_EDGE}; }}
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
    # The palette's own colours are already right; only the other fixed ones are swapped.
    own = set(PALETTES[current].values())
    return re.sub(r"#[0-9a-fA-F]{6}\b", lambda m: m[0] if m[0] in own else tone(m[0]), sheet) + _SHEET.get(current, "")


def settings() -> QSettings:
    return QSettings("Photogrammetry", "Photogrammetry")


def choice() -> str:
    """What was picked: a theme's name, or system."""
    name = str(settings().value("theme", "light"))
    return name if name in dict(NAMES) else "light"


def resolve(name: str, app: QApplication) -> str:
    """The palette a choice means. System is Light, or Charcoal when Windows is dark."""
    hints = app.styleHints()
    if name != "system":
        hints.setColorScheme(Qt.ColorScheme.Light if name in LIGHT else Qt.ColorScheme.Dark)
        return name
    hints.unsetColorScheme()
    return "charcoal" if hints.colorScheme() == Qt.ColorScheme.Dark else "light"


def paint(app: QApplication, name: str) -> None:
    """Put one palette on the whole app."""
    _use(name)
    palette = QPalette()
    R = QPalette.ColorRole
    for role, color in ((R.Window, PAGE), (R.WindowText, INK), (R.Base, CARD),
                        (R.AlternateBase, SOFT), (R.Text, INK), (R.Button, TINT),
                        (R.ButtonText, INK), (R.Highlight, ACCENT), (R.HighlightedText, INK),
                        (R.PlaceholderText, MUTED), (R.ToolTipBase, CARD), (R.ToolTipText, INK)):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(style())
    for widget in app.allWidgets():
        if hasattr(widget, "retheme"):  # it holds colours it has to fetch again
            widget.retheme()
        widget.update()


def set_tone(widget, name: str) -> None:
    """Give a label one of the sheet's tones: warn, bad, strong or good."""
    widget.setProperty("tone", name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont("Segoe UI")
    font.setPointSizeF(9.5)
    app.setFont(font)
    paint(app, resolve(choice(), app))
    app.setWindowIcon(QIcon(str(RESOURCES / "logo.ico")))


def choose(app: QApplication, name: str) -> None:
    """Change the theme now and remember it."""
    settings().setValue("theme", name)
    paint(app, resolve(name, app))
