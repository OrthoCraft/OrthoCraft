"""Keeping the PC awake through a long run, and putting it to rest afterwards (Windows)."""

from __future__ import annotations

import ctypes
import subprocess
import sys

_CONTINUOUS, _SYSTEM = 0x80000000, 0x00000001


def keep_awake(on: bool) -> bool:
    """Hold off automatic sleep. Call on and off from the same thread. The screen may still turn off."""
    if sys.platform != "win32":
        return False
    call = ctypes.windll.kernel32.SetThreadExecutionState
    call.argtypes, call.restype = [ctypes.c_uint], ctypes.c_uint
    return call(_CONTINUOUS | (_SYSTEM if on else 0)) != 0


def sleep() -> bool:
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.powrprof.SetSuspendState(False, False, False))


def shut_down() -> bool:
    """Close Windows without forcing: a program with unsaved work can still hold it up."""
    if sys.platform != "win32":
        return False
    return subprocess.run(["shutdown", "/s", "/t", "0"],
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
