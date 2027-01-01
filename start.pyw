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

try:
    from photogrammetry.app import main
    code = main()
except Exception:
    traceback.print_exc()
    ctypes.windll.user32.MessageBoxW(None, f"OrthoCraft stopped with an error.\n\nDetails are in {LOG}",
                                     "OrthoCraft", 0x10)
    code = 1
raise SystemExit(code)
