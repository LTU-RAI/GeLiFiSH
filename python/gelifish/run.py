"""Run the pipeline over a dataset sequence: ``python -m gelifish.run --seq <dir> [--frames A-B] [--viz]``.

Headless by default: a progress bar and, every ``--log-every`` scans, the pipeline's summary line
(:meth:`Gelifish.summary`), then the mean time per scan at the end.  ``--viz`` draws it in the live viewer
(the `viz` extra; ``python -m gelifish.viz`` is the same).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from gelifish import config
from gelifish.io import Sequence
from gelifish.pipeline import Gelifish, Scan


def main(argv=None, viz: bool = False) -> None:
    """A fresh pipeline over ``--frames A-B`` (B inclusive, open end allowed) of a
    SemanticKITTI-layout sequence (SemanticKITTI, HeLiMOS) or a raw HeLiPR
    ``<Seq>/Deskewed_LiDAR/<Sensor>``."""
    ap = argparse.ArgumentParser(description="run gelifish over a sequence")
    ap.add_argument("--seq", type=Path, required=True,
                    help="sequence directory (velodyne/, poses.txt), or HeLiPR <Seq>/Deskewed_LiDAR/<Sensor>")
    ap.add_argument("--frames", default="0-", help="A-B, e.g. 3990-4500 or 3990-")
    ap.add_argument("--log-every", type=int, default=10,
                    help="print the pipeline's summary line every N scans (0 = never)")
    ap.add_argument("--viz", action="store_true", default=viz, help="draw it in the live viewer")
    ap.add_argument("--sigma", type=float, default=None,
                    help="viewer: covariance ellipsoids at this many standard deviations "
                         "(default: the panel's saved value, else 3)")
    config.add_args(ap)
    a = ap.parse_args(argv)
    lo, _, hi = a.frames.partition("-")
    start, stop = int(lo or 0), int(hi) + 1 if hi else None
    est = Gelifish(config.from_args(a))
    seq = Sequence(a.seq)
    v = None
    if a.viz:
        from gelifish.viz import Viewer
        v = Viewer(est, sigma=a.sigma, title=f"gelifish -- {seq.dir.name} {a.frames}")
    bar = tqdm(total=max(0, min(stop or len(seq), len(seq)) - start), unit="scan")
    n, ms = 0, 0.0
    for _k, P, T, stamp, _lab in seq.frames(start, stop):
        bar.update()
        if len(P) < 3:
            continue
        report = est.update(Scan(points=P, T_ws=T, stamp=stamp))
        n, ms = n + 1, ms + report.dt_ms
        if a.log_every and report.scan_index % a.log_every == 0:
            bar.write(est.summary())
        if v is not None and v.on_frame(report, stamp, T) is False:
            break
    bar.close()
    if n:
        print(f"{n} scans, mean {ms / n:.1f} ms per scan | last: {est.summary()}")
    if v is not None:
        v.finish()


if __name__ == "__main__":
    main()
