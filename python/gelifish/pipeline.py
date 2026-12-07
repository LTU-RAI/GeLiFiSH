"""The chain: preprocess -> ground (GS) -> moving objects (MOS) -> keypoints (KP).

This is the only place the lanes meet.  Per scan :meth:`Gelifish.update` preprocesses the scan
once, gives it to GS (sensor frame, no pose), carries GS's plane into the aligned-local frame with
the scan's pose, gives scan and plane to MOS, and gives the keypoint lane the scan without what MOS
calls moving (``keypoints.clean``) -- each lane reads only the ones before it, and the shared
ring of range images is the one declared edge from keypoints back to MOS.  The work is ``Pipeline``
(``cpp/gelifish/include/gelifish/pipeline/pipeline.hpp``); :class:`Gelifish` wraps it with the lanes'
Python classes as views of the lanes it owns.

Frames.  *Sensor*: the points as the sensor delivers them.  *World*: the caller's, via ``T_ws``,
taken as gravity-aligned (z up).  *Aligned-local*: world minus the first sensor position (the
origin never moves; second moments of UTM-scale coordinates would lose all significant digits).
There is no rotation anywhere: the lattice never rotates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from gelifish import _core
from gelifish._core import Config
from gelifish.ground import GroundSegmenter, LocalPlane
from gelifish.keypoints import KeypointEstimator, KeypointReport, Keypoints
from gelifish.mos import MovingSegmenter
from gelifish.preprocess import preprocess as _preprocess

__all__ = ["Config", "Scan", "Report", "Gelifish"]


@dataclass
class Scan:
    """One registered scan handed to :meth:`Gelifish.update`.

    ``points`` (N, 3+) in the **sensor** frame, ``T_ws`` (4, 4) sensor -> world (the pose's quality
    bounds the map's; none of the lanes estimates it), ``stamp`` an optional time (recorded on every
    keypoint it observes; the scan index stands in when omitted).  ``preprocessed``: the points are
    :meth:`Gelifish.preprocess`'s output, taken as they are -- preprocessing is not exactly
    idempotent (a centroid of points just outside ``min_range`` can fall inside it), and per-point
    outputs are per point of the scan the pipeline read, so a caller that labels the centroids
    sets this.
    """

    points: np.ndarray
    T_ws: np.ndarray
    stamp: Optional[float] = None
    preprocessed: bool = False


@dataclass
class Report:
    """Per-scan diagnostics of :meth:`Gelifish.update`."""

    scan_index: int
    n_points_in: int
    n_points_voxelized: int            # the preprocessed scan
    ground_z: float                    # GS's plane under the sensor, aligned-local frame
    dt_ms: float
    keypoints: Optional[KeypointReport] = None
    lanes: dict = field(default_factory=dict)   # s per stage: preprocess, ground (gate re-seeds too), mos (with
                                               # the online labels the keypoint lane asks for), keypoints


class Gelifish:
    """The three lanes over one preprocessed scan, scan by scan."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.cfg = cfg = config if config is not None else Config()
        self._p = _core.Pipeline(cfg)                   # validates
        self.ground = GroundSegmenter._wrap(self._p.ground, cfg.ground, cfg.preprocess)
        mos, kp = self._p.mos, self._p.keypoints
        # The ring is MOS's cue and the seen-through test's source: MOS exists for either.
        self.mos: Optional[MovingSegmenter] = MovingSegmenter._wrap(mos, cfg.mos) if mos is not None else None
        self.keypoints: Optional[KeypointEstimator] = (KeypointEstimator._wrap(kp, cfg.keypoints)
                                                       if kp is not None else None)

    # ------------------------------------------------------------------

    def preprocess(self, points: np.ndarray) -> np.ndarray:
        """The scan as every lane reads it: the sensor-frame points within ``min_range`` ..
        ``max_range`` horizontally, one centroid per ``preprocess.voxel`` voxel.  Per-point outputs
        are per point of this array (:func:`gelifish.preprocess.voxelize`'s index maps a cropped raw
        scan to its rows, to score against raw ground truth)."""
        p = self.cfg.preprocess
        return _preprocess(np.asarray(points, dtype=np.float64)[:, :3], p.min_range, p.max_range, p.voxel)

    def update(self, scan: Scan) -> Report:
        """Consume one registered scan and advance every lane."""
        P = np.asarray(scan.points, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] < 3:
            raise ValueError("scan.points must have shape (N, 3)")
        T_ws = np.asarray(scan.T_ws, dtype=np.float64)
        if T_ws.shape != (4, 4):
            raise ValueError("scan.T_ws must have shape (4, 4)")
        r = self._p.update(P, T_ws, None if scan.stamp is None else float(scan.stamp), bool(scan.preprocessed))
        kp = r.pop("keypoints")
        return Report(**r, keypoints=None if kp is None else KeypointReport(**kp))

    @property
    def gate_events(self) -> list:
        """(scan index, h rejected, h taken, kept) per firing of the sanity gate (``ground.gate``)."""
        return self._p.gate_events

    # ------------------------------------------------------------------
    #  Outputs, for the scan update saw last (per point of ``scan``)
    # ------------------------------------------------------------------

    @property
    def scan(self) -> np.ndarray:
        """The preprocessed scan of the last update, sensor frame."""
        return self._p.scan

    def summary(self) -> str:
        """One line on the last update for a console log: points, ground and moving counts, keypoint
        counters and times."""
        return self._p.summary()

    def ground_labels(self, delta: Optional[float] = None) -> np.ndarray:
        """GS: True where a point lies less than ``delta`` (``ground.delta``) above its column's
        patch, else the plane, and is not the foot of a wall."""
        return self._p.ground_labels(delta)

    def ground_heights(self) -> np.ndarray:
        """Height of each point over GS's ground (what :meth:`ground_labels` thresholds)."""
        return self.ground.heights(self.scan)

    def moving_labels(self) -> np.ndarray:
        """MOS online: True where a point of the scan is moving."""
        return self._p.moving_labels()

    def moving_labels_delayed(self, lag: Optional[int] = None) -> Optional[np.ndarray]:
        """MOS delayed: the labels of the scan ``lag`` updates back (default ``mos.delay``), per
        point of that scan; None until it exists.  Needs ``mos.delay > 0``."""
        return self._p.moving_labels_delayed(lag)

    def keypoints_world(self, persistent_only: bool = True, since: Optional[int] = None) -> Keypoints:
        """Persistent keypoints in the **world** frame, with ``T_ground``.  ``since``: leave out
        the tracks retired before that scan (:meth:`KeypointEstimator.keypoints`)."""
        kp = self._p.keypoints_world(persistent_only, None if since is None else int(since))
        return Keypoints(**kp, T_ground=self.T_ground())

    # ------------------------------------------------------------------
    #  Frames and drawing helpers
    # ------------------------------------------------------------------

    @property
    def _origin(self) -> Optional[np.ndarray]:
        """World position of the aligned-local frame's origin (None before the first scan)."""
        return self._p.origin

    @property
    def _P(self) -> np.ndarray:
        return self._p.scan

    @property
    def _R(self) -> np.ndarray:
        return self._p.R

    @property
    def _t(self) -> np.ndarray:
        return self._p.t

    @property
    def _plane(self):
        """GS's plane in the aligned-local frame (None before the first scan)."""
        return None if self._p.origin is None else LocalPlane(*self._p.plane)

    def T_ground(self) -> np.ndarray:
        """(4, 4) world -> gravity-aligned frame with the local ground at z = 0."""
        return self._p.T_ground()

    def to_world(self, local: np.ndarray) -> np.ndarray:
        """Aligned-local -> world, for arrays of shape (..., 3)."""
        return np.asarray(local) + self._origin

    def buffer_world(self, stride: int = 1) -> np.ndarray:
        """The keypoint lane's map (the cloud its detector runs on), world frame."""
        if self.keypoints is None or self._origin is None:
            return np.zeros((0, 3))
        b = self.keypoints.buffer(stride)
        return b + self._origin if len(b) else np.zeros((0, 3))

    def ground_patch_world(self, cell: float = 1.0):
        """GS's plane over the footprint it is supported on: ``(vertices, faces)``.

        Its coarse voxels of the last scan within ``ground.radius`` and 0.25 m of the plane are
        rasterized on a ``cell`` grid, one quad per occupied cell lifted onto the plane, so the
        surface takes the shape the ground returns have, occlusion shadows included.  The plane is
        the one the other lanes read (flat under the sensor when ``ground.shear`` is off).
        """
        empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        if self._plane is None:
            return empty
        V = self.ground.voxels()                        # last scan, sensor frame
        gz, gx_s, gy_s = self.ground.plane
        near = ((V[:, 0] ** 2 + V[:, 1] ** 2 <= self.cfg.ground.radius ** 2)
                & (np.abs(V[:, 2] - (gz + gx_s * V[:, 0] + gy_s * V[:, 1])) < 0.25))
        if not near.any():
            return empty
        B = V[near] @ self._R.T + self._t               # aligned-local
        q = np.unique(np.floor(B[:, :2] / cell).astype(np.int64), axis=0)
        corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.int64)
        xy = ((q[:, None, :] + corner[None]) * cell).reshape(-1, 2)
        pl = self._plane
        z = pl.gz + pl.gx * (xy[:, 0] - pl.sx) + pl.gy * (xy[:, 1] - pl.sy)
        verts = self.to_world(np.column_stack([xy, z]))
        b = 4 * np.arange(q.shape[0])
        faces = np.concatenate([np.stack([b, b + 1, b + 2], axis=1),
                                np.stack([b, b + 2, b + 3], axis=1)], axis=0)
        return verts, faces
