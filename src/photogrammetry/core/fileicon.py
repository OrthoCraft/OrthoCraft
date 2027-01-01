"""Give .octo files (and older .pxlc ones) the logo in Windows Explorer and open them on a double-click.

For this Windows user only. .pgproj files aren't touched.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .project import PROJECT_SUFFIX

ICON = Path(__file__).resolve().parent.parent / "resources" / "project-file.ico"
ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".conda" / "pythonw.exe"  # no console window
START = ROOT / "start.pyw"  # sets up the environment first
KIND = "OrthoCraft.Project"
CLASSES = r"Software\Classes"


def register(classes: str = CLASSES, home: Path | None = None) -> bool:
    """True if anything changed. The icon is copied somewhere that stays put."""
    import winreg

    home = home or Path(os.environ["LOCALAPPDATA"]) / "OrthoCraft"
    icon = home / ICON.name
    changed = not icon.exists() or icon.read_bytes() != ICON.read_bytes()
    if changed:
        home.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ICON, icon)
    wanted = [(PROJECT_SUFFIX, KIND), (".pxlc", KIND), (KIND, "OrthoCraft project"),
              (rf"{KIND}\DefaultIcon", f"{icon},0")]
    if PYTHON.exists() and START.exists():
        wanted.append((rf"{KIND}\shell\open\command", f'"{PYTHON}" "{START}" "%1"'))
    for key, value in wanted:
        path = rf"{classes}\{key}"
        try:
            now = winreg.QueryValue(winreg.HKEY_CURRENT_USER, path)
        except OSError:
            now = None
        if now != value:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as handle:
                winreg.SetValueEx(handle, None, 0, winreg.REG_SZ, value)
            changed = True
    return changed


def refresh_explorer() -> None:
    import ctypes

    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)  # associations changed
