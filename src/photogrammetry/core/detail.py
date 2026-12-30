"""The detailed output log: every step of the processing, one line each.

    [2026.12.29 21:06:32][ 47%RAM][ 35%CPU][Info]: Rotation averaging done in 12 seconds

It sits beside the processing log, is written as things happen and survives a
crash. RAM and CPU are the whole computer's.
"""

from __future__ import annotations

import ctypes
import re
import threading
import time
from datetime import datetime
from pathlib import Path

NAME = "log_detail.txt"
# COLMAP's own lines: level, date, time, thread, source file and line.
_ENGINE = re.compile(r"^([IWEF])\d{8} [\d:.]+\s+\d+ [\w.\-]+:\d+\] ?(.*)$")
_KINDS = {"I": "Info", "W": "Warning", "E": "Error", "F": "Error"}
_lock = threading.Lock()
_times = [0.0, 0, 0, 0]  # when the processor was last read, its idle and total, percent


class _Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]


def usage() -> tuple[int, int]:
    """(RAM, processor) in use, percent. Zeros where Windows can't say."""
    try:
        status = _Memory()
        status.length = ctypes.sizeof(status)
        ram = status.load if ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)) else 0
        now = time.monotonic()
        if now - _times[0] >= 1:
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
            total = kernel.value + user.value  # kernel time includes the idle time
            if _times[0] and total > _times[2]:
                _times[3] = round(100 * (1 - (idle.value - _times[1]) / (total - _times[2])))
            _times[:3] = now, idle.value, total
        return int(ram), int(_times[3])
    except (AttributeError, OSError):
        return 0, 0


def parse(line: str) -> tuple[str, str]:
    """(kind, message) of a line printed by COLMAP or by our own programs."""
    line = line.rstrip()
    found = _ENGINE.match(line)
    return (_KINDS[found[1]], found[2]) if found else ("Info", line)


def write(path: Path | None, entries) -> None:
    """Add (kind, message) pairs to the log at path."""
    entries = [(kind, message) for kind, message in entries if message.strip()]
    if not path or not entries:
        return
    ram, cpu = usage()
    head = f"[{datetime.now():%Y.%m.%d %H:%M:%S}][{ram:3d}%RAM][{cpu:3d}%CPU]"
    text = "".join(f"{head}[{kind}]: {message}\n" for kind, message in entries)
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", errors="replace") as out:
                out.write(text)
    except OSError:
        pass  # logging must never stop the work


class Tail:
    """The whole lines added to a file since the last look."""

    def __init__(self, path: Path, last: int | None = None):
        """last: start with this many bytes from the end, not the whole file."""
        self.path, self.at, self._part = path, 0, b""
        if last is not None:
            try:
                self.at = max(path.stat().st_size - last, 0)
            except OSError:
                pass

    def lines(self, most: int = 2_000_000) -> list[str]:
        try:
            with open(self.path, "rb") as source:
                source.seek(self.at)
                data = source.read(most)
        except OSError:
            return []
        self.at += len(data)
        *whole, self._part = (self._part + data).replace(b"\r", b"\n").split(b"\n")
        return [x.decode("utf-8", "replace") for x in whole if x.strip()]


def cores_used(handle) -> tuple[float, float] | None:
    """(processor seconds, GB of memory) a running program has taken."""
    try:
        made, ended, kernel, user = (ctypes.c_ulonglong() for _ in range(4))
        if not ctypes.windll.kernel32.GetProcessTimes(
                ctypes.c_void_p(int(handle)), ctypes.byref(made), ctypes.byref(ended),
                ctypes.byref(kernel), ctypes.byref(user)):
            return None

        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (n, ctypes.c_size_t) for n in ("peak", "working", "a", "b", "c", "d", "e", "f")]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(int(handle)), ctypes.byref(counters), counters.size)
        return (kernel.value + user.value) / 1e7, counters.working / 2**30
    except (AttributeError, OSError, ValueError):
        return None
