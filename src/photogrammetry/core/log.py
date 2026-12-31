"""The processing log: what ran, warnings and why something stopped.

Each message is written to disk as it happens, so it survives a crash.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .project import ROLE_CHECK, ROLE_CONTROL, Project

INFO, WARNING, DONE, ERROR = "Info", "Warning", "Done", "Error"
_MONTHS = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.",
           "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec.")


@dataclass
class Entry:
    at: str  # ISO date and time
    kind: str
    message: str
    opens: str = ""   # name of a job this message starts
    closes: str = ""  # ... or ends

    @property
    def date(self) -> str:
        t = datetime.fromisoformat(self.at)
        return f"{_MONTHS[t.month - 1]} {t.day}, {t.year}"

    @property
    def time(self) -> str:
        t = datetime.fromisoformat(self.at)
        return f"{t.hour % 12 or 12}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"


def log_file(project_path: Path) -> Path:
    return project_path.with_name(project_path.stem + "_processing") / "log.jsonl"


class Log:
    def __init__(self, project_path: Path | None = None):
        self.path = log_file(project_path) if project_path else None
        self.entries: list[Entry] = []
        self._amended = False
        if self.path and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    self.entries.append(Entry(**json.loads(line)))
                except (ValueError, TypeError):
                    continue  # a line cut off by a crash

    def add(self, kind: str, message: str, opens: str = "", closes: str = "") -> None:
        entry = Entry(datetime.now().isoformat(timespec="seconds"), kind, message, opens, closes)
        self.entries.append(entry)
        if self._amended:  # a line was updated in place: write them all again
            self._amended = False
            self._write(self.entries, "w")
        else:
            self._write([entry])

    def amend(self, entry: Entry, message: str) -> None:
        """Update a running step's line, such as its count. Saved with the next message."""
        entry.message = message
        self._amended = True

    def move(self, project_path: Path) -> None:
        """The project was saved somewhere else; take the log along."""
        path = log_file(project_path)
        if path != self.path:
            self.path = path
            self._write(self.entries, "w")

    def close_unfinished(self) -> None:
        """Say so when a job was cut off by the app or computer stopping."""
        running = {}
        for entry in self.entries:
            if entry.opens:
                running[entry.opens] = entry
            running.pop(entry.closes, None)
        for name in running:
            self.add(ERROR, f"{name} did not finish: the app or the computer stopped while it "
                            "was running. Run it again.", closes=name)

    def _write(self, entries: list[Entry], mode: str = "a") -> None:
        if not self.path or not entries:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, mode, encoding="utf-8") as out:
                out.write("".join(json.dumps(asdict(e)) + "\n" for e in entries))
        except OSError:
            pass  # logging must never stop the work

    def export(self, project: Project) -> str:
        """The whole log as a Markdown file."""
        now = Entry(datetime.now().isoformat(timespec="seconds"), INFO, "")
        lines = [f"# {project.name} Log", ""]
        for name, value in (
                ("Exported", f"{now.date}     {now.time}"),
                ("Photos in Use", sum(p.enabled for p in project.photos)),
                ("Control Points", sum(p.role == ROLE_CONTROL for p in project.points)),
                ("Check Points", sum(p.role == ROLE_CHECK for p in project.points)),
                ("Coordinate System", project.crs.name),
                ("Warnings", sum(e.kind == WARNING for e in self.entries)),
                ("Errors", sum(e.kind == ERROR for e in self.entries))):
            lines.append(f"- **{name}:** {value}")
        lines += ["", "## Messages", "", "| Date | Time | Type | Message |", "|---|---|---|---|"]
        for e in self.entries:
            kind = f"**{e.kind}**" if e.kind in (WARNING, ERROR) else e.kind
            text = " ".join(e.message.split()).replace("|", "\\|")
            lines.append(f"| {e.date} | {e.time} | {kind} | {text} |")
        return "\n".join(lines) + "\n"


def explain(job: str, error: BaseException, detail: str = "") -> str:
    """Why a job stopped and what to do about it, in plain words."""
    text = f"{type(error).__name__} {error} {detail}".lower()
    if "cuda" in text and "out of memory" in text:
        why = ("the graphics card ran out of memory. Close other programs that use it, or pick a "
               "smaller Image Scale, then run it again.")
    elif isinstance(error, MemoryError) or any(
            s in text for s in ("bad_alloc", "out of memory", "unable to allocate",
                                "not enough memory")):
        why = "the computer ran out of RAM. Close other programs, then run it again."
    elif "no space left" in text or "disk full" in text or getattr(error, "errno", 0) == 28:
        why = "the disk is full. Free up space, then run it again."
    elif isinstance(error, PermissionError):
        why = (f"a file could not be written ({error}). Close any program that has it open, then "
               "run it again.")
    else:
        lines = [line.strip() for line in str(error).splitlines() if line.strip()]
        reason = " ".join(lines[:1] + lines[1:][-1:]) or type(error).__name__
        return f"{job} stopped. {reason}"
    return f"{job} stopped because {why}"


def memory_use() -> tuple[float, float] | None:
    """(used, total) RAM in GB, on Windows."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]

        status = Status()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return (status.total - status.free) / 2**30, status.total / 2**30
    except (AttributeError, OSError):
        return None


def duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
