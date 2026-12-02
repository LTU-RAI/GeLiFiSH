"""Pose-free ground segmentation (GS): each scan on its own, in its sensor frame.

:class:`GroundSegmenter` wraps the C++ ``gelifish._core.GroundSegmenter``
(cpp/include/gelifish/ground/ground.hpp).  Per scan it voxelizes the points (``voxel``), fits the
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


@dataclass
class GroundConfig:
    """GS's parameters.  Its plane: a low band (``percentile`` of the heights within ``radius``,
    ``low_band`` above it) of the scan's coarse voxels on the residual to the previous plane, least
    squares, two refits within ``low_band`` / 2 and ``low_band`` / 4 of the last fit, its height the
    mean of the fit's and the prior's.  The first scan seeds it with RANSAC on that band; fewer than
    ``min_points`` voxels within ``radius`` keep the prior."""

    voxel: float = 0.5                 # m, the segmenter's own coarse voxels (plane, patch candidates)
    radius: float = 20.0               # m around the sensor: plane fit, seed columns
    percentile: float = 5.0
    low_band: float = 1.0              # m above the percentile; the RANSAC threshold
    min_points: int = 50
    ransac_iters: int = 250            # the first scan's seed
    ransac_min_inliers: int = 200
    z_min: float = 0.0                 # m over the previous plane (with a 2 m margin): the region of interest
    z_max: float = 20.0

    # Patches.  Switch (``cells``, default on): a plane per ``cell_size`` column, on the lowest
    # ``voxel`` voxels around it (wider at range), refined on the scan's points; usable patches
    # (upright, flat) join through neighbours that meet within ``step``; the components holding a
    # seed column (within ``radius``, within ``band`` of the plane) are the ground.  Off: labels
    # against the plane alone.
    cells: bool = True
    cell_size: float = 1.0             # m
    step: float = 0.25                 # m, height jump between patches (kerbs)
    upright: float = 0.707             # min normal z of a patch (45 deg, as Patchwork++)
    flat: float = 0.1                  # m, max rms off a patch's plane

    # Wall veto (part of the method, always on): a point within ``delta`` of the ground is still
    # not ground when its ``wall_cell`` column of the scan is occupied in at least ``wall_need`` of
    # the ``wall_layers`` 5 cm layers right above it -- the foot of a wall or fence, which rises
    # without a gap (a car body or a bush starts higher).
    wall_cell: float = 0.1             # m
    wall_layers: int = 6               # 0.3 m
    wall_need: int = 2                 # of the 0.1 m centroids, one per 10 cm

    # Label threshold: ground below this height over its patch, else the plane.
    delta: float = 0.2                 # m
    # Reference downstream height slices (and the moving-object lane's heights) to the *local*
    # ground under each column -- the plane's gradient -- instead of the one height under the
    # sensor.  On a grade the scalar cuts terrain-following structure diagonally across slices
    # with range.  A vertical shear, not a rotation: the BEV stays gravity-vertical.
    shear: bool = True
    # The ground band downstream: a point under it over the plane is ground for the moving-object
    # and keypoint lanes (seed ceiling, free-space exclusion).  Also GS's seed band.
    band: float = 0.3                  # m
    # Sanity gate (pipeline): when the sensor's height over this scan's plane, h = t_z - gz in the
    # aligned-local frame, is off ``h_nom`` by more than ``gate`` m, the fit is rejected and the
    # plane re-seeded from this scan alone (reset: the first-scan RANSAC on the low band within
    # ``radius`` of the sensor).  When the re-seeded plane is off by more than ``gate`` too, the last
    # plane within the gate (sensor frame) is kept for this scan and as the next one's prior, for at
    # most ``hold_max`` consecutive scans; past that the re-seed is taken even off the gate, until a
    # plane is within it again.  0: off.  On by default: 2.0 +- 3.0 m (h from -1 to 5 m) holds any
    # car- or ground-robot mount, so it only fires on a plane that ran away
    gate: float = 3.0                  # m
    h_nom: float = 2.0                 # m, nominal mount height over the road
    hold_max: int = 50                 # scans (~5 s at 10 Hz) the last good plane may be kept in a row

    def validate(self) -> None:
        for name in ("voxel", "radius", "cell_size", "wall_cell", "band"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"ground.{name} must be positive")
        if self.z_max <= self.z_min:
            raise ValueError("ground.z_max must exceed ground.z_min")
        if self.gate < 0.0:
            raise ValueError("ground.gate must be >= 0")
        if self.hold_max < 0:
            raise ValueError("ground.hold_max must be >= 0")
        if not 1 <= self.wall_layers <= 40:
            raise ValueError("ground.wall_layers must be in 1..40 (the veto looks at 40 layers)")


class GroundSegmenter:
    """Ground labels scan by scan; the plane is the only state carried over."""

    def __init__(self, cfg: Optional[GroundConfig] = None, pre: Optional[PreprocessConfig] = None):
        self.cfg = cfg if cfg is not None else GroundConfig()
        self.pre = pre if pre is not None else PreprocessConfig()
        self.cfg.validate()
        self.pre.validate()
        c, g = self.cfg, _core.GroundConfig()
        g.voxel, g.cell_size, g.z_min, g.z_max = c.voxel, c.cell_size, c.z_min, c.z_max
        g.radius, g.percentile, g.low_band, g.min_points = c.radius, c.percentile, c.low_band, c.min_points
        g.ransac_iters, g.ransac_min_inliers, g.patches = c.ransac_iters, c.ransac_min_inliers, c.cells
        g.step, g.upright, g.flat = c.step, c.upright, c.flat
        g.max_range, g.seed_band = self.pre.max_range, c.band
        g.wall_cell, g.wall_layers, g.wall_need = c.wall_cell, c.wall_layers, c.wall_need
        self._gs = _core.GroundSegmenter(g)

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
        With ``shear`` off the gradient is zero."""
        gz, gx, gy = self.plane
        n = R @ np.array([-gx, -gy, 1.0])
        lgx, lgy = float(-n[0] / n[2]), float(-n[1] / n[2])
        if not self.cfg.shear:
            lgx = lgy = 0.0
        return LocalPlane(float(t[2] + gz / n[2]), lgx, lgy, float(t[0]), float(t[1]))

    def set_plane(self, gz: float, gx: float, gy: float) -> None:
        """Take ``(gz, gx, gy)`` (sensor frame, as :attr:`plane`) as the plane of the scan in flight and
        the next scan's prior; the scan's patches are dropped (labels against the plane alone)."""
        self._gs.set_plane(float(gz), float(gx), float(gy))

    def reset(self) -> None:
        """Forget the plane; the next scan seeds it."""
        self._gs.reset()
