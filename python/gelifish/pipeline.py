"""The chain: preprocess -> ground (GS) -> moving objects (MOS) -> keypoints (KP).

This is the only place the lanes meet.  Per scan :meth:`Gelifish.update` preprocesses the scan
once, gives it to GS (sensor frame, no pose), carries GS's plane into the aligned-local frame with
the scan's pose, gives scan and plane to MOS, and gives the keypoint lane the scan without what MOS
calls moving (``keypoints.clean``) -- each lane reads only the ones before it, and the shared
ring of range images is the one declared edge from keypoints back to MOS.

Frames.  *Sensor*: the points as the sensor delivers them.  *World*: the caller's, via ``T_ws``,
taken as gravity-aligned (z up).  *Aligned-local*: world minus the first sensor position (the
origin never moves; second moments of UTM-scale coordinates would lose all significant digits).
There is no rotation anywhere: the lattice never rotates.
"""
from __future__ import annotations

import sys as _sys
import time as _time
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from gelifish.ground import GroundConfig, GroundSegmenter
from gelifish.keypoints import KeypointConfig, KeypointEstimator, KeypointReport, Keypoints
from gelifish.mos import MosConfig, MovingSegmenter
from gelifish.preprocess import PreprocessConfig, preprocess as _preprocess

__all__ = ["Config", "Scan", "Report", "Gelifish"]


@dataclass
class Config:
    """One section per lane; the defaults are the tuned method (``config/gelifish.yaml`` lists them)."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    ground: GroundConfig = field(default_factory=GroundConfig)
    mos: MosConfig = field(default_factory=MosConfig)
    keypoints: KeypointConfig = field(default_factory=KeypointConfig)

    def validate(self) -> None:
        """Raise ``ValueError`` on a lane's own or a cross-lane combination that cannot work."""
        self.preprocess.validate()
        self.ground.validate()
        self.mos.validate(self.ground.band)
        self.keypoints.validate()
        if self.keypoints.voxel() < self.preprocess.voxel:
            raise ValueError("keypoints.buffer_voxel must be at least preprocess.voxel")
        if self.keypoints.enabled and self.keypoints.clean and not self.mos.enabled:
            raise ValueError("keypoints.clean needs mos.enabled")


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
        cfg.validate()
        kp_on = cfg.keypoints.enabled
        see = kp_on and cfg.keypoints.see_through
        self.ground = GroundSegmenter(cfg.ground, cfg.preprocess)
        # The ring is MOS's cue and the seen-through test's source: it exists for either.
        self.mos: Optional[MovingSegmenter] = (
            MovingSegmenter(cfg.mos, cfg.ground, cfg.preprocess, visibility=see)
            if cfg.mos.enabled or see else None)
        self.keypoints: Optional[KeypointEstimator] = (
            KeypointEstimator(cfg.keypoints, ring=self.mos.ring if see else None) if kp_on else None)
        self._k = -1
        self._origin: Optional[np.ndarray] = None   # world position of the aligned-local frame's origin
        self._P: Optional[np.ndarray] = None        # the preprocessed scan, sensor frame
        self._R = np.eye(3)
        self._t = np.zeros(3)                       # sensor position, aligned-local
        self._plane = None                          # GS's plane in the aligned-local frame
        self.gate_events = []                       # (scan index, h rejected, h re-seeded, kept last plane)
        self._good = None                           # GS's last plane within the gate, sensor frame
        self._held = 0                              # scans it has been kept in a row since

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
        t0 = _time.perf_counter()
        cfg = self.cfg
        self._k += 1
        k = self._k
        P = np.asarray(scan.points, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] < 3:
            raise ValueError("scan.points must have shape (N, 3)")
        T_ws = np.asarray(scan.T_ws, dtype=np.float64)
        if T_ws.shape != (4, 4):
            raise ValueError("scan.T_ws must have shape (4, 4)")
        n_in = int(P.shape[0])
        P = np.ascontiguousarray(P[:, :3]) if scan.preprocessed else self.preprocess(P)
        t1 = _time.perf_counter()
        stamp = float(scan.stamp) if scan.stamp is not None else float(k)
        if self._origin is None:
            self._origin = T_ws[:3, 3].copy()

        # GS: this scan alone, in its sensor frame.
        self.ground.update(P, preprocessed=True)
        # sensor -> aligned-local, one rigid transform; the plane and the scan come along.
        R, t = T_ws[:3, :3], T_ws[:3, 3] - self._origin
        Pa = P @ R.T + t
        plane = self.ground.local_plane(R, t)
        gc = cfg.ground
        kept = ""
        if gc.gate > 0.0 and abs((t[2] - plane.gz) - gc.h_nom) > gc.gate:
            h0 = float(t[2] - plane.gz)
            self.ground.reset()                         # reject; re-seed (RANSAC) on this scan
            self.ground.update(P, preprocessed=True)
            plane = self.ground.local_plane(R, t)
            h1, kept = float(t[2] - plane.gz), ""
            if abs(h1 - gc.h_nom) > gc.gate and self._good is not None:
                if self._held < gc.hold_max:
                    self.ground.set_plane(*self._good)  # the re-seed is off too: keep the last good plane
                    plane = self.ground.local_plane(R, t)
                    h1, kept = float(t[2] - plane.gz), "kept last plane"
                    self._held += 1
                else:
                    kept = "cap reached"                # held hold_max scans in a row: take the re-seed
            self.gate_events.append((k, h0, h1, kept))
            print(f"[gelifish gate] origin {self._origin[0]:.1f} {self._origin[1]:.1f} k {k} "
                  f"h {h0:.2f} -> {h1:.2f}{f' ({kept})' if kept else ''}", file=_sys.stderr, flush=True)
        if gc.gate > 0.0 and abs((t[2] - plane.gz) - gc.h_nom) <= gc.gate and kept != "kept last plane":
            self._good, self._held = self.ground.plane, 0
        self._P, self._R, self._t, self._plane = P, R, t, plane
        t2 = _time.perf_counter()

        # MOS: takes the scan first (its ring is what the seen-through test reads, and the online
        # labels that clean the map vote against the scans before it).
        if self.mos is not None:
            ground_mask = (self.ground.labels(P, cfg.mos.grow_ground)
                  if cfg.mos.enabled and cfg.mos.grow and cfg.mos.grow_ground > 0.0 else None)
            self.mos.update(Pa, t, plane, stamp, ground_mask)
        t3 = _time.perf_counter()

        # Keypoints: all of the scan, or without the points MOS calls moving.  The ring above keeps
        # them: a mover is a return.
        kp_report = None
        if self.keypoints is not None:
            Pm = Pa
            if cfg.keypoints.clean:
                mov = self.mos.online()
                t3 = _time.perf_counter()        # MOS labels the scan when first asked: MOS's time
                if mov.any():
                    Pm = Pa[~mov]
            kp_report = self.keypoints.update(Pm, t, plane, stamp, k)
        t4 = _time.perf_counter()

        return Report(scan_index=k, n_points_in=n_in, n_points_voxelized=int(P.shape[0]),
                      ground_z=float(plane.gz), dt_ms=(t4 - t0) * 1e3, keypoints=kp_report,
                      lanes=dict(preprocess=t1 - t0, ground=t2 - t1, mos=t3 - t2, keypoints=t4 - t3))

    # ------------------------------------------------------------------
    #  Outputs, for the scan update saw last (per point of ``scan``)
    # ------------------------------------------------------------------

    @property
    def scan(self) -> np.ndarray:
        """The preprocessed scan of the last update, sensor frame."""
        if self._P is None:
            raise RuntimeError("no scan yet")
        return self._P

    def ground_labels(self, delta: Optional[float] = None) -> np.ndarray:
        """GS: True where a point lies less than ``delta`` (``ground.delta``) above its column's
        patch, else the plane, and is not the foot of a wall."""
        return self.ground.labels(self.scan, delta)

    def ground_heights(self) -> np.ndarray:
        """Height of each point over GS's ground (what :meth:`ground_labels` thresholds)."""
        return self.ground.heights(self.scan)

    def moving_labels(self) -> np.ndarray:
        """MOS online: True where a point of the scan is moving."""
        if self.mos is None or not self.cfg.mos.enabled:
            raise RuntimeError("moving_labels needs mos.enabled")
        return self.mos.online()

    def moving_labels_delayed(self, lag: Optional[int] = None) -> Optional[np.ndarray]:
        """MOS delayed: the labels of the scan ``lag`` updates back (default ``mos.delay``), per
        point of that scan; None until it exists.  Needs ``mos.delay > 0``."""
        if self.mos is None or not self.cfg.mos.enabled:
            raise RuntimeError("moving_labels_delayed needs mos.enabled")
        return self.mos.delayed(lag)

    def keypoints_world(self, persistent_only: bool = True, since: Optional[int] = None) -> Keypoints:
        """Persistent keypoints in the **world** frame, with ``T_ground``.  ``since``: leave out
        the tracks retired before that scan (:meth:`KeypointEstimator.keypoints`)."""
        if self.keypoints is None:
            raise RuntimeError("keypoints_world needs keypoints.enabled")
        kp = self.keypoints.keypoints(persistent_only, since=since)
        if self._origin is None:
            return replace(kp, T_ground=np.eye(4))
        return replace(kp, p=kp.p + self._origin, T_ground=self.T_ground())

    # ------------------------------------------------------------------
    #  Frames and drawing helpers
    # ------------------------------------------------------------------

    def T_ground(self) -> np.ndarray:
        """(4, 4) world -> gravity-aligned frame with the local ground at z = 0."""
        T = np.eye(4)
        if self._origin is not None:
            T[:3, 3] = -self._origin - np.array([0.0, 0.0, self._plane.gz])
        return T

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
