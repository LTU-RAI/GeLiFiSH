"""The live terminal table of a GeLiFiSH run (standard library only).

One row per scan from a flat dict of its numbers (:data:`KEYS`), redrawn in place: a title, the progress, then as
many recent rows as the window is tall, dropping the least important columns when it is narrow.  ``gelifish.run``
fills it from the pipeline's reports; the ROS node draws the same table in C++ (ros/src/table.hpp).
"""
from __future__ import annotations

import shutil
import sys
import time
from collections import deque

# Display order: key, header, group (a rule between groups), keep priority (the lowest numbers stay when the window
# is narrow), and whether the value is milliseconds (one decimal) or a count.
COLUMNS = (
    ("scan", "scan", 0, 0, False),
    ("points", "points", 1, 9, False),
    ("voxels", "voxels", 1, 8, False),
    ("ground", "ground", 2, 2, False),
    ("moving", "moving", 2, 3, False),
    ("detected", "detected", 3, 6, False),
    ("matched", "matched", 3, 7, False),
    ("tracks", "tracks", 3, 5, False),
    ("persistent", "persistent", 3, 4, False),
    ("ms", "ms", 4, 1, True),
    ("preprocess_ms", "pre", 4, 10, True),
    ("ground_ms", "gs", 4, 11, True),
    ("mos_ms", "mos", 4, 12, True),
    ("keypoints_ms", "kp", 4, 13, True),
)
KEYS = tuple(c[0] for c in COLUMNS)


def _clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _cell(v, ms: bool) -> str:
    if v is None:
        return "-"                                        # that lane is off
    return f"{float(v):.1f}" if ms else str(int(float(v)))


class Table:
    """:meth:`add` a scan's numbers (a dict over :data:`KEYS`; missing or None shows "-"), :meth:`draw` the screen
    (at most every ``period`` s unless forced), :meth:`close` at the end.  ``total`` scans to go (0: unknown, no bar
    or eta)."""

    def __init__(self, title: list, total: int = 0, period: float = 0.25) -> None:
        self.title, self.total, self.period = list(title), total, period
        self.rows: deque = deque(maxlen=1000)
        self.read, self.done, self.ms, self.t0, self.drawn = 0, 0, 0.0, time.monotonic(), 0.0
        self.first = True
        sys.stdout.write("\033[?25l")                     # hide the cursor

    def step(self) -> None:
        """A scan read (processed or not): the progress."""
        self.read += 1

    def add(self, d: dict) -> None:
        self.rows.append([_cell(d.get(k), ms) for k, _h, _g, _p, ms in COLUMNS])
        self.done += 1
        self.ms += float(d.get("ms") or 0.0)

    def draw(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.drawn < self.period:
            return
        self.drawn = now
        w, h = shutil.get_terminal_size()
        el = now - self.t0
        rate = self.read / el if el > 0 else 0.0
        mean = f"mean {self.ms / max(self.done, 1):.1f} ms/scan"
        if self.total:
            frac = self.read / self.total
            eta = _clock((self.total - self.read) / rate) if rate > 0 else "-"
            stats = (f" {self.read}/{self.total} {100 * frac:3.0f}%  {rate:.1f} scans/s  elapsed {_clock(el)}  "
                     f"eta {eta}  {mean}")
            bar_w = max(0, min(40, w - len(stats) - 2))
            fill = int(round(bar_w * frac))
            progress = ("[" + "#" * fill + "." * (bar_w - fill) + "]" if bar_w else "") + stats
        else:
            progress = f"{self.read} scans  {rate:.1f} scans/s  elapsed {_clock(el)}  {mean}"
        lines = self.title + [progress, ""]

        shown = list(self.rows)[-max(1, h - len(lines) - 3):]
        width = [max([len(c[1])] + [len(r[j]) for r in shown]) for j, c in enumerate(COLUMNS)]

        def sep(a, b):
            return " │ " if COLUMNS[a][2] != COLUMNS[b][2] else "  "

        def total(ks):
            return sum(width[j] for j in ks) + sum(len(sep(a, b)) for a, b in zip(ks, ks[1:]))
        keep = list(range(len(COLUMNS)))                  # drop the highest priority numbers until it fits
        while len(keep) > 1 and total(keep) > w:
            keep.remove(max(keep, key=lambda j: COLUMNS[j][3]))

        def row(cells):
            return "".join((sep(keep[i - 1], j) if i else "") + cells[j].rjust(width[j]) for i, j in enumerate(keep))
        lines += [row([c[1] for c in COLUMNS]), "─" * min(w, total(keep))] + [row(r) for r in shown]
        # The first draw scrolls what is on the screen (the banner) into the scrollback rather than clearing it.
        scroll = "\n" * h if self.first else ""
        sys.stdout.write(scroll + "\033[H" + "\n".join(ln[:w] + "\033[K" for ln in lines) + "\033[J")
        sys.stdout.flush()
        self.first = False

    def close(self) -> None:
        self.draw(force=True)
        sys.stdout.write("\033[?25h\n")                  # show the cursor
        sys.stdout.flush()
