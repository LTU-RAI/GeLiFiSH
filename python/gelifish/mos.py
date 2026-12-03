"""Moving-object segmentation (MOS): which points of a scan belong to something that moves.

Two cues vote on the points of the scan, then region growing turns seeds into whole objects.

1. **Ring** (:class:`~gelifish._core.MosRing`): the last ``history`` scans as range images (0.3 deg
   bins, nearest return, elevation gaps up to ``fill`` bridged, 3x3 min filter).  A point's ``votes``
   are the past views whose nearest return lies more than ``margin`` (``ground.voxel`` unless set) beyond it (the space was free);
   ``reach`` the views it could have been seen in (free or on the same surface; occluded views leave
   the denominator).  Seed: ``votes >= votes`` and ``votes >= vote_frac * reach``.
2. **Voxel memory** (:class:`~gelifish._core.VoxMem`, ``voxel``): the same rule per ``voxel_size`` (``ground.voxel / 2`` unless set)
   voxel of the band over the plane, inside a ``voxel_range`` disk around the sensor, with decayed
   free / reach counts accumulated over every observation of that voxel.  Seeds = ring | voxel.
3. **Growth** (``grow``, on the scan's own points): above-ground points up to ``grow_zmax`` on a
   ``voxel_size`` BEV grid, 8-connected; a component is moving when its seeds number at least
   ``max(grow_frac * points, grow_min_seeds)``; then all its points from ``grow_floor`` up to
   ``grow_top`` are, minus what GS calls ground at ``grow_ground``.

The labels are **online** (:meth:`MovingSegmenter.online`: the scan against the past) and
**delayed** (:meth:`MovingSegmenter.delayed`: a scan ``delay`` updates back, voted by the scans
after it too, so a mover that has left its spot shows up).  The segmenter reads GS's plane, handed
in by the pipeline; it reads no other lane.  The ring is also what the keypoint lane's seen-through
test reads, so it exists with ``enabled`` off when the keypoint lane asks for it (``visibility``),
keeping the newest scan only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from gelifish import _core
from gelifish._core import MosConfig
from gelifish.ground import GroundConfig, LocalPlane
from gelifish.preprocess import PreprocessConfig

__all__ = ["MosConfig", "MovingSegmenter", "grow_moving"]


def grow_moving(xy: np.ndarray, h: np.ndarray, seed: np.ndarray, band: float,
                cell: float, zmax: float, frac: float, floor: float,
                top: float = 0.0, min_seeds: int = 0) -> np.ndarray:
    """Whole moving objects from scattered per-point seeds.

    ``xy`` (N, 2) BEV positions, ``h`` height above the local ground, ``seed`` the per-point cue.
    Points ``band <= h < zmax`` are binned on a ``cell`` BEV grid and split into 8-connected
    components; a component is moving when at least ``frac`` of those points are seeds (and
    ``min_seeds`` of them).  Every point in a moving component's cells at ``h >= floor`` is then
    moving: the ground band under it (wheels, feet) and object points the cue missed.  Points
    further below the plane are road the object stands on.  Seeds outside moving components are
    dropped: the cue's false positives scatter over foliage and facades.  With ``top`` > 0, points
    at ``h >= top`` are never moving, whatever their cell.  The work is ``mos/grow.hpp``.
    """
    return _core.grow_moving(xy, h, seed, band, cell, zmax, frac, floor, top, min_seeds)


class MovingSegmenter:
    """MOS scan by scan: :meth:`update` takes the scan, :meth:`online` / :meth:`delayed` label it.  The work is
    ``MovingSegmenter`` (``mos/segmenter.hpp``)."""

    def __init__(self, cfg: Optional[MosConfig] = None, ground: Optional[GroundConfig] = None,
                 pre: Optional[PreprocessConfig] = None, visibility: bool = False) -> None:
        self.cfg = cfg if cfg is not None else MosConfig()
        self._ms = _core.MovingSegmenter(self.cfg, ground if ground is not None else GroundConfig(),
                                         pre if pre is not None else PreprocessConfig(), visibility)

    @classmethod
    def _wrap(cls, core, cfg: MosConfig) -> "MovingSegmenter":
        """A view of a segmenter the C++ pipeline owns (``gelifish.Gelifish.mos``)."""
        self = cls.__new__(cls)
        self.cfg, self._ms = cfg, core
        return self

    @property
    def ring(self):
        """The ring of range images (what the keypoint lane's seen-through test reads)."""
        return self._ms.ring

    def update(self, Pa: np.ndarray, sensor: np.ndarray, plane: LocalPlane, stamp: float,
               ground_mask: Optional[np.ndarray] = None) -> None:
        """One scan: ``Pa`` its (preprocessed) points in the aligned-local frame, ``sensor`` the sensor position
        there, ``plane`` GS's plane there, ``stamp`` its time, ``ground_mask`` GS's ground mask of the scan at
        ``grow_ground`` (needed with ``grow`` and ``grow_ground > 0``)."""
        self._ms.update(Pa, sensor, plane.as_array(), float(stamp), ground_mask)

    def online(self) -> np.ndarray:
        """Per point of the scan :meth:`update` saw last, True where it is moving: seeded by at least ``votes``
        of the previous ``history`` scans (and ``vote_frac`` of the views that could have seen it) or by its
        voxel's memory, above the ground band, grown into whole objects."""
        return self._ms.online()

    def delayed(self, lag: Optional[int] = None) -> Optional[np.ndarray]:
        """Labels of the scan ``lag`` updates back (default ``delay``; 0 is the newest), in that scan's own point
        order, the ``lag`` scans after it voting too; None while fewer than ``lag + 1`` scans were updated."""
        return self._ms.delayed(lag)
