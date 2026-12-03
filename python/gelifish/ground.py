"""Pose-free ground segmentation (GS): each scan on its own, in its sensor frame.

:class:`GroundSegmenter` wraps the C++ ``gelifish._core.GroundSegmenter``
(cpp/gelifish/include/gelifish/ground/ground.hpp).  Per scan it voxelizes the points (``voxel``), fits the
local plane on a low band near the sensor with the previous scan's plane as the prior, grows ground
patches on ``cell_size`` columns from the seeds near the sensor, and labels a point ground when it
lies less than ``delta`` above its column's patch, else above the plane, and is not the foot of a
wall.  It needs no map and no pose, only a roughly level sensor (as Patchwork++).  On its own::

    gs = GroundSegmenter()
    for P in scans:              # (N, 3+) in the sensor frame
        ground = gs(P)           # one label per point of gs.preprocess(P)

Every scan is preprocessed first (:mod:`gelifish.preprocess`).  The plane the segmenter ends on is
what the moving-object and keypoint lanes take as their ground reference (:attr:`plane`; ``band``
is the height under which a point counts as ground for them).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from gelifish import _core
from gelifish._core import GroundConfig
from gelifish.preprocess import PreprocessConfig, preprocess as _preprocess

__all__ = ["GroundConfig", "GroundSegmenter", "LocalPlane"]


@dataclass(frozen=True)
class LocalPlane:
    """GS's plane of the scan in flight in the aligned-local frame: the height ``gz`` under the
    sensor at ``(sx, sy)`` and its gradient ``(gx, gy)``.  The one ground reference the
    moving-object and keypoint lanes share."""

    gz: float
    gx: float
    gy: float
    sx: float
    sy: float

    def height(self, P: np.ndarray) -> np.ndarray:
        """Height of aligned-local points over the plane."""
        z = self.gz + self.gx * (P[:, 0] - self.sx) + self.gy * (P[:, 1] - self.sy)
        return P[:, 2] - z

    def as_array(self) -> np.ndarray:
        return np.array([self.gz, self.gx, self.gy, self.sx, self.sy])


class GroundSegmenter:
    """Ground labels scan by scan; the plane is the only state carried over."""

    def __init__(self, cfg: Optional[GroundConfig] = None, pre: Optional[PreprocessConfig] = None):
        self.cfg = cfg if cfg is not None else GroundConfig()
        self.pre = pre if pre is not None else PreprocessConfig()
        self._gs = _core.GroundSegmenter(self.cfg, self.pre)   # validates both

    @classmethod
    def _wrap(cls, core, cfg: GroundConfig, pre: PreprocessConfig) -> "GroundSegmenter":
        """A view of a segmenter the C++ pipeline owns (``gelifish.Gelifish.ground``)."""
        self = cls.__new__(cls)
        self.cfg, self.pre, self._gs = cfg, pre, core
        return self

    @staticmethod
    def _xyz(points: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(points)[:, :3], dtype=np.float64)

    def preprocess(self, points: np.ndarray) -> np.ndarray:
        """The scan the segmenter works on: cropped, one centroid per ``voxel`` voxel."""
        p = self.pre
        return _preprocess(self._xyz(points), p.min_range, p.max_range, p.voxel)

    def update(self, points: np.ndarray, preprocessed: bool = False) -> None:
        """Plane and patches from one scan, (N, 3+) in its sensor frame; preprocessed here
        unless it already is (``preprocessed``: the pipeline's scan, voxelized once)."""
        self._gs.update(self._xyz(points) if preprocessed else self.preprocess(points))

    def heights(self, points: np.ndarray) -> np.ndarray:
        """Height of sensor-frame points over the last scan's ground."""
        return self._gs.heights(self._xyz(points))

    def labels(self, points: np.ndarray, delta: Optional[float] = None) -> np.ndarray:
        """True where a point lies less than ``delta`` (default ``cfg.delta``) above the
        ground and is not the foot of a wall."""
        return self._gs.labels(self._xyz(points), float(self.cfg.delta if delta is None else delta))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Update on a scan and label the points of its preprocessed scan."""
        P = self.preprocess(points)
        self.update(P, preprocessed=True)
        return self.labels(P)

    def voxels(self) -> np.ndarray:
        """The last scan's coarse voxels (``voxel``) in the region, (M, 3), sensor frame."""
        return self._gs.voxels()

    @property
    def plane(self) -> tuple:
        """(height under the sensor, gx, gy) of the last scan's plane, sensor frame."""
        return self._gs.plane

    def local_plane(self, R: np.ndarray, t: np.ndarray) -> LocalPlane:
        """The last scan's plane in the aligned-local frame, the sensor at ``t`` rotated by ``R``:
        ``z = gz + gx x + gy y`` in the sensor frame has the normal ``R (-gx, -gy, 1)`` there.
        With ``shear`` off the gradient is zero.  The work is ``GroundSegmenter::local_plane``
        (``ground/ground.hpp``)."""
        return LocalPlane(*self._gs.local_plane(R, t))

    def set_plane(self, gz: float, gx: float, gy: float) -> None:
        """Take ``(gz, gx, gy)`` (sensor frame, as :attr:`plane`) as the plane of the scan in flight and
        the next scan's prior; the scan's patches are dropped (labels against the plane alone)."""
        self._gs.set_plane(float(gz), float(gx), float(gy))

    def reset(self) -> None:
        """Forget the plane; the next scan seeds it."""
        self._gs.reset()
