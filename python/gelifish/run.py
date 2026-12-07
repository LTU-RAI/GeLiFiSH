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
from pathlib import Path

from gelifish import _core, config
from gelifish.io import Sequence
from gelifish.pipeline import Gelifish, Scan
from gelifish.table import Table


def stats(report, ground: int, moving) -> dict:
    """A scan's row of the table (:data:`gelifish.table.KEYS`)."""
    kp, lanes = report.keypoints, report.lanes
    d = {"scan": report.scan_index, "points": report.n_points_in, "voxels": report.n_points_voxelized,
         "ground": ground, "moving": moving, "ms": report.dt_ms}
    for k, name in (("detected", "n_detections"), ("matched", "n_matched"), ("tracks", "n_tracks"),
                    ("persistent", "n_persistent")):
        d[k] = None if kp is None else getattr(kp, name)
    for lane in ("preprocess", "ground", "mos", "keypoints"):
        d[f"{lane}_ms"] = 1e3 * lanes.get(lane, 0.0)
    return d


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
    print(_core.banner(cfg, shutil.get_terminal_size().columns,
                       [("seq", str(a.seq)), ("frames", a.frames), ("viz", str(a.viz).lower())]), flush=True)
    est = Gelifish(cfg)
    seq = Sequence(a.seq)
    v = None
    if a.viz:
        from gelifish.viz import Viewer
        v = Viewer(est, sigma=a.sigma, title=f"gelifish -- {seq.dir.name} {a.frames}")
    total = max(0, min(stop or len(seq), len(seq)) - start)
    title = _core.logo() + [f" v{_core.__version__}   {a.seq}   frames {a.frames}"]
    table = Table(title, total) if sys.stdout.isatty() else None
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
                    table.add(stats(report, int(est.ground_labels().sum()), moving))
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
