"""Starts OrthoCraft without a console window: the shortcuts run this with pythonw."""

import ctypes
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".conda"

LOG = Path(os.environ.get("LOCALAPPDATA") or ROOT) / "OrthoCraft" / "app.log"
if sys.stderr is None:  # pythonw has nowhere to print: keep it in a file
    LOG.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if LOG.exists() and LOG.stat().st_size < 1_000_000 else "w"
    sys.stdout = sys.stderr = open(LOG, mode, encoding="utf-8", errors="replace", buffering=1)

# The same settings run.cmd makes.
os.environ["PATH"] = os.pathsep.join([str(ENV), str(ENV / "Library" / "bin"), str(ENV / "Scripts"),
                                      os.environ.get("PATH", "")])
os.environ["GDAL_DATA"] = str(ENV / "Library" / "share" / "gdal")
os.environ["PROJ_DATA"] = str(ENV / "Library" / "share" / "proj")
os.environ["PYTHONPATH"] = str(ROOT / "src")
sys.path.insert(0, str(ROOT / "src"))


def warm_up() -> None:
    """Setup runs this once. Windows checks a new file the first time it is loaded, which is
    slow for the big libraries: better during the install than at the first start."""
    import importlib
    import pkgutil

    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv[:1])  # loads Qt's plugins; no window is shown
    import photogrammetry
    names = ["vtk", "pyvista", "pyvistaqt"] + [
        m.name for m in pkgutil.walk_packages(photogrammetry.__path__, "photogrammetry.")
        if not m.name.endswith("__main__")]
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:  # the app itself reports what matters, when it is used
            print(f"warm-up: {name} did not load")
            traceback.print_exc()


if "--warm-up" in sys.argv:
    warm_up()
    raise SystemExit(0)

try:
    from photogrammetry.app import main
    code = main()
except Exception:
    traceback.print_exc()
    ctypes.windll.user32.MessageBoxW(None, f"OrthoCraft stopped with an error.\n\nDetails are in {LOG}",
                                     "OrthoCraft", 0x10)
    code = 1
raise SystemExit(code)
