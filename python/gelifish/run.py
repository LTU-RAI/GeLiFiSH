"""Run the pipeline over a dataset sequence: ``python -m gelifish.run --seq <dir> [--frames A-B] [--viz]``.

Headless by default.  On a terminal, a live table redrawn in place: the progress, then one row per recent scan
(points, ground and moving counts, keypoint counters, times), as many rows and columns as the window holds.  Piped
or redirected, the pipeline's summary line (:meth:`Gelifish.summary`) every ``--log-every`` scans instead.  Both
end with the mean time per scan.  ``--viz`` also draws it in the live viewer (the `viz` extra;
``python -m gelifish.viz`` is the same).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import deque
from pathlib import Path

from gelifish import config
from gelifish.io import Sequence
from gelifish.pipeline import Gelifish, Scan

# The table's columns in display order: header, group (a rule between groups), keep priority (the lowest numbers
# stay when the window is narrow), and the cell from (report, ground, moving).
COLUMNS = (
    ("scan", 0, 0, lambda r, g, m: str(r.scan_index)),
    ("points", 1, 9, lambda r, g, m: str(r.n_points_in)),
    ("voxels", 1, 8, lambda r, g, m: str(r.n_points_voxelized)),
    ("ground", 2, 2, lambda r, g, m: str(g)),
    ("moving", 2, 3, lambda r, g, m: "-" if m is None else str(m)),
    ("detected", 3, 6, lambda r, g, m: _kp(r, "n_detections")),
    ("matched", 3, 7, lambda r, g, m: _kp(r, "n_matched")),
    ("tracks", 3, 5, lambda r, g, m: _kp(r, "n_tracks")),
    ("persistent", 3, 4, lambda r, g, m: _kp(r, "n_persistent")),
    ("ms", 4, 1, lambda r, g, m: f"{r.dt_ms:.1f}"),
    ("pre", 4, 10, lambda r, g, m: _lane(r, "preprocess")),
    ("gs", 4, 11, lambda r, g, m: _lane(r, "ground")),
    ("mos", 4, 12, lambda r, g, m: _lane(r, "mos")),
    ("kp", 4, 13, lambda r, g, m: _lane(r, "keypoints")),
)


def _kp(r, attr: str) -> str:
    return "-" if r.keypoints is None else str(getattr(r.keypoints, attr))


def _lane(r, name: str) -> str:
    return f"{1e3 * r.lanes.get(name, 0.0):.1f}"


def _clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Table:
    """The live terminal table: :meth:`add` a scan's row, :meth:`draw` the screen (at most every ``period`` s
    unless forced)."""

    def __init__(self, title: str, total: int, period: float = 0.25) -> None:
        self.title, self.total, self.period = title, total, period
        self.rows: deque = deque(maxlen=1000)
        self.read, self.done, self.ms, self.t0, self.drawn = 0, 0, 0.0, time.monotonic(), 0.0
        sys.stdout.write("\033[?25l\033[2J")             # hide the cursor, clear the screen

    def add(self, report, ground: int, moving) -> None:
        self.rows.append([cell(report, ground, moving) for _h, _g, _p, cell in COLUMNS])
        self.done, self.ms = self.done + 1, self.ms + report.dt_ms

    def step(self) -> None:                               # a scan read (processed or not)
        self.read += 1

    def draw(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.drawn < self.period:
            return
        self.drawn = now
        w, h = shutil.get_terminal_size()
        read, el = self.read, now - self.t0
        rate = read / el if el > 0 else 0.0
        frac = read / self.total if self.total else 0.0
        eta = _clock((self.total - read) / rate) if rate > 0 and self.total else "-"
        stats = (f" {read}/{self.total} {100 * frac:3.0f}%  {rate:.1f} scans/s  "
                 f"elapsed {_clock(el)}  eta {eta}  mean {self.ms / max(self.done, 1):.1f} ms/scan")
        bar_w = max(0, min(40, w - len(stats) - 2))
        fill = int(round(bar_w * frac))
        lines = [self.title, ("[" + "#" * fill + "." * (bar_w - fill) + "]" if bar_w else "") + stats, ""]

        # Columns: drop the highest priority numbers until the table fits the width.
        keep = list(range(len(COLUMNS)))
        n_rows = max(1, h - len(lines) - 3)
        shown = list(self.rows)[-n_rows:]
        width = [max([len(COLUMNS[j][0])] + [len(r[j]) for r in shown]) for j in range(len(COLUMNS))]

        def total(ks):
            return sum(width[j] for j in ks) + sum(3 if COLUMNS[a][1] != COLUMNS[b][1] else 2
                                                    for a, b in zip(ks, ks[1:]))
        while len(keep) > 1 and total(keep) > w:
            keep.remove(max(keep, key=lambda j: COLUMNS[j][2]))

        def row(cells):
            out = ""
            for i, j in enumerate(keep):
                if i:
                    out += " │ " if COLUMNS[keep[i - 1]][1] != COLUMNS[j][1] else "  "
                out += cells[j].rjust(width[j])
            return out
        lines.append(row([c[0] for c in COLUMNS]))
        lines.append("─" * min(w, total(keep)))
        lines += [row(r) for r in shown]
        sys.stdout.write("\033[H" + "\n".join(ln[:w] + "\033[K" for ln in lines) + "\033[J")
        sys.stdout.flush()

    def close(self) -> None:
        self.draw(force=True)
        sys.stdout.write("\033[?25h\n")                  # show the cursor
        sys.stdout.flush()


def main(argv=None, viz: bool = False) -> None:
    """A fresh pipeline over ``--frames A-B`` (B inclusive, open end allowed) of a
    SemanticKITTI-layout sequence (SemanticKITTI, HeLiMOS) or a raw HeLiPR
    ``<Seq>/Deskewed_LiDAR/<Sensor>``."""
    ap = argparse.ArgumentParser(description="run gelifish over a sequence")
    ap.add_argument("--seq", type=Path, required=True,
                    help="sequence directory (velodyne/, poses.txt), or HeLiPR <Seq>/Deskewed_LiDAR/<Sensor>")
    ap.add_argument("--frames", default="0-", help="A-B, e.g. 3990-4500 or 3990-")
    ap.add_argument("--log-every", type=int, default=10,
                    help="not on a terminal: print the pipeline's summary line every N scans (0 = never)")
    ap.add_argument("--viz", action="store_true", default=viz, help="draw it in the live viewer")
    ap.add_argument("--sigma", type=float, default=None,
                    help="viewer: covariance ellipsoids at this many standard deviations "
                         "(default: the panel's saved value, else 3)")
    config.add_args(ap)
    a = ap.parse_args(argv)
    lo, _, hi = a.frames.partition("-")
    start, stop = int(lo or 0), int(hi) + 1 if hi else None
    cfg = config.from_args(a)
    est = Gelifish(cfg)
    seq = Sequence(a.seq)
    v = None
    if a.viz:
        from gelifish.viz import Viewer
        v = Viewer(est, sigma=a.sigma, title=f"gelifish -- {seq.dir.name} {a.frames}")
    total = max(0, min(stop or len(seq), len(seq)) - start)
    table = Table(f"gelifish  {a.seq}  frames {a.frames}", total) if sys.stdout.isatty() else None
    n, ms = 0, 0.0
    try:
        for _k, P, T, stamp, _lab in seq.frames(start, stop):
            if table:
                table.step()
            if len(P) >= 3:
                report = est.update(Scan(points=P, T_ws=T, stamp=stamp))
                n, ms = n + 1, ms + report.dt_ms
                if table:
                    moving = int(est.moving_labels().sum()) if cfg.mos.enabled else None
                    table.add(report, int(est.ground_labels().sum()), moving)
                elif a.log_every and report.scan_index % a.log_every == 0:
                    print(est.summary(), flush=True)
                if v is not None and v.on_frame(report, stamp, T) is False:
                    break
            if table:
                table.draw()
    finally:
        if table:
            table.close()
    if n:
        print(f"{n} scans, mean {ms / n:.1f} ms per scan | last: {est.summary()}")
    if v is not None:
        v.finish()


if __name__ == "__main__":
    main()
