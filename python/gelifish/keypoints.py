"""Persistent keypoints over a rolling local map (KP).

The detector is base InLiER's, a *relative* operator: within each height slice it builds a BEV image
of ``max_z - min_z`` and keeps only the cells that beat their neighbourhood.  That competitive test
is what makes its keypoints structural, and it is unchanged.  What this adds is recursion one level
up: rather than estimating occupancy and deriving keypoints from it, it estimates the *keypoints
themselves*.

    scan k, aligned-local frame, GS's plane
      1. accumulate  -> local buffer, one point per ``buffer_voxel``, bounded by the ROI
      2. detect      -> slice / BEV / local maxima on the buffer
      3. novelty     -> which detections the newest scan actually supports
      4. associate   -> detections <-> persistent tracks
      5. update      -> position mean, position covariance, log-odds
      6. emit        -> persistent tracks only

Three properties carry the design:

*Fixed world lattice.*  Cell indices are absolute (``floor(x / cell_size)`` in a gravity-aligned
frame whose origin never moves), so static structure always falls in the same cell.  A grid
re-centred on the sensor would slide under the tracks and inject a cell-sized jitter into exactly the
covariance being estimated.

*Novelty-gated evidence.*  Re-extracting on an accumulated cloud yields detections that are
near-duplicates between steps, since most of the points are the same points.  Counting those as
independent evidence would make the persistence test measure "the buffer did not change much".  So a
detection updates the track only when the newest scan resampled at least ``novel_frac`` of that
cell's occupied voxels.  A ratio rather than a count, so that it means the same on a dense Ouster and
a sparse Avia.

*Evidence apart from position.*  The log-odds read hits and seen-through misses only: whether the
structure is there.  A resampled cell whose track went unmatched is a *flicker* (the local maximum
moved, usually to the neighbouring cell): it says the position is unreliable, not that the structure
left, and it is only counted (``n_flicker``).  ``Sigma_support`` is
the spread of the points behind the latest novel detection (its cell and slice).

The estimator reads GS's plane and, for the seen-through miss rule, the moving-object lane's ring;
it reads no label.  Positions are in the frame of the points it is given (the pipeline's
aligned-local frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from gelifish import _core
from gelifish.ground import LocalPlane

__all__ = ["KeypointConfig", "KeypointState", "KeypointReport", "Keypoints", "KeypointEstimator"]


class KeypointState(IntEnum):
    """Lifecycle of a keypoint track."""

    CANDIDATE = 0
    PERSISTENT = 1


@dataclass
class KeypointConfig:
    """The keypoint lane's parameters; the defaults are the tuned method.  ``window``, ``N_h``,
    ``z_min`` / ``z_max``, ``cell_size`` and ``xy_max`` are base InLiER's detector at base's
    defaults: anything that builds InLiER descriptors from these keypoints keeps them equal.  Lengths
    tied to a lattice are in its units: ``gate_cells`` in cells, ``shape_radius`` in buffer voxels."""

    enabled: bool = True               # off: the pipeline runs ground and moving objects only

    # ---- Detector --------------------------------------------------------------
    N_h: int = 10                      # height slices
    z_min: float = 0.0                 # m above the local ground
    z_max: float = 20.0
    cell_size: float = 1.0             # m per BEV cell
    xy_max: float = 100.0              # ROI half-extent around the sensor
    # Local-maxima NMS window (odd).  Survivors within a slice are at least window // 2 + 1 cells apart.
    window: int = 3
    # Per-slice detection cap, 0 = none.  Base's 256 cut ~23 % of persistent keypoints on KAIST05 Ouster.
    max_kp_per_slice: int = 0

    # ---- Map -------------------------------------------------------------------
    # One point per ``buffer_voxel`` however many times the platform drives past; it is the unit both
    # sides of the novelty ratio are counted in.  Below ``cell_size`` (a cell must resolve vertical
    # extent within its slice).
    buffer_voxel: Optional[float] = None   # None: half the cell, v_b = cell_size / 2 (0.5; base InLiER's cell is ~2 x its voxel)
    # How a voxel's point is maintained when a later scan re-observes it: "centroid", the running
    # weighted mean of every observation (corrects a representative captured from far away, but the
    # point moves as it refines), or "first", the first occurrence (stationary, but noisy from far).
    buffer_update: str = "centroid"
    # Weight of one scan's contribution to the running mean ("centroid" only): "range", count /
    # max(r, 1 m)^2 (inverse variance for a lateral error growing with range: a close pass overrides
    # a far first sighting), or "count", the number of input voxels merged.
    buffer_weight: str = "range"
    # Points the moving-object lane labels moving (the online labels of the scan being merged) are
    # neither inserted nor counted in the novelty coverage, so a mover's cells get no evidence and
    # leave no trail.  Read by the pipeline; needs the moving-object lane.
    clean: bool = True

    # ---- Surface shape ---------------------------------------------------------
    # Each keypoint carries the covariance of the buffer points (one per buffer voxel) within a ball of
    # shape_radius buffer voxels: the local surface scatter, distinct from Sigma_pos (it does not shrink
    # with evidence).  Its eigenstructure is the linear / planar / scattered geometry a descriptor is
    # built from.
    shape_radius: float = 3.0          # x buffer_voxel: 1.5 m, base InLiER's, at the defaults
    shape_min_points: int = 4          # below this the shape is not trusted (a pole holds ~5)

    # ---- Novelty, association --------------------------------------------------
    # A detection is evidence only if the newest scan resampled at least this fraction of the cell's
    # occupied voxels.  Deliberately a ratio: an absolute count is implicitly a threshold on sensor
    # density.  Re-derive it if ``cell_size`` or ``buffer_voxel`` change (it scales as their ratio^2).
    novel_frac: float = 0.3
    gate_cells: float = 0.75           # association gate, x cell_size; at most 1
    # A track is eligible to be matched (or missed) only if observed within this many scans: a track
    # that left the ROI and returns after a loop is frozen and its re-observation spawns a new one,
    # never merged on drifted odometry.
    assoc_recency: int = 50            # scans

    # ---- Persistence test ------------------------------------------------------
    # On evidence alone: persistent when the log-odds exceed tau and the track has m_min_novel hits.
    l_hit: float = 0.85                # log-odds per novel detection
    l_miss: float = -0.3               # per seen-through miss (resampled-but-unmatched is a flicker, not a miss)
    l_clamp: float = 8.0               # saturation; also the demotion hysteresis
    tau_logodds: float = 2.0           # accept (persistent) above +tau, drop candidates below -tau
    m_min_novel: int = 4               # novel detections required before a track can be persistent

    # ---- Seen-through miss -----------------------------------------------------
    # A cell something moved out of gets no returns, so the resample rule never misses its track
    # and a mover leaves a trail that turns persistent.  On, an unmatched track (or one matched only off
    # buffer points the scan did not resample) is also missed when the scan saw *past* it: no
    # non-ground return within the cell's angular footprint nearer than the track plus the margin,
    # and one beyond.  Reads the moving-object lane's ring.
    see_through: bool = True
    see_through_margin: float = 1.0    # m

    def voxel(self) -> float:
        """The buffer's voxel v_b: ``buffer_voxel``, or half the cell unless set."""
        return self.buffer_voxel if self.buffer_voxel is not None else 0.5 * self.cell_size

    def validate(self) -> None:
        """Raise ``ValueError`` on parameter combinations that cannot work."""
        if self.window % 2 == 0:
            raise ValueError("keypoints.window must be odd")
        if self.buffer_update not in ("centroid", "first"):
            raise ValueError(f"keypoints.buffer_update must be 'centroid' or 'first', "
                             f"got {self.buffer_update!r}")
        if self.buffer_weight not in ("range", "count"):
            raise ValueError(f"keypoints.buffer_weight must be 'range' or 'count', "
                             f"got {self.buffer_weight!r}")
        if self.m_min_novel < 1:
            raise ValueError("m_min_novel must be >= 1")
        if self.see_through_margin < 0.0:
            raise ValueError("see_through_margin must be >= 0")
        if self.max_kp_per_slice < 0:
            raise ValueError("max_kp_per_slice must be >= 0 (0 = no cap)")
        if self.N_h < 1:
            raise ValueError("N_h must be >= 1")
        if self.z_max <= self.z_min:
            raise ValueError("keypoints.z_max must exceed keypoints.z_min")
        if self.cell_size <= 0.0:
            raise ValueError("keypoints.cell_size must be positive")
        if not 0.0 < self.gate_cells <= 1.0:
            # Detections within a slice are at least a cell apart (the NMS window), so a gate wider
            # than a cell can steal a neighbouring track.
            raise ValueError("gate_cells must be in (0, 1]")
        if self.assoc_recency < 1:
            raise ValueError("assoc_recency must be >= 1")
        if self.shape_radius <= 0.0:
            raise ValueError("shape_radius must be positive")
        if self.xy_max <= self.cell_size:
            raise ValueError("xy_max must exceed cell_size")
        if self.voxel() >= self.cell_size:
            # At or above a cell the extremal statistic collapses.
            raise ValueError("buffer_voxel must be smaller than cell_size")


@dataclass
class KeypointReport:
    """Per-scan diagnostics of :meth:`KeypointEstimator.update`."""

    n_buffer_points: int
    n_buffer_scans: int
    n_scans_marginalized: int
    n_detections: int
    n_novel_detections: int
    n_matched: int
    n_spawned: int
    n_missed: int                      # seen-through misses (the evidence against)
    n_active: int
    n_dropped: int
    n_tracks: int
    n_persistent: int
    n_buffer_rejected: int             # new points landing in occupied voxels


@dataclass
class Keypoints:
    """Persistent keypoints, in the frame of the points the estimator was given (the pipeline's
    :meth:`~gelifish.pipeline.Gelifish.keypoints` gives them in the world frame, with ``T_ground``)."""

    p: np.ndarray                      # (K, 3) mean of the novel detections
    Sigma_pos: np.ndarray              # (K, 3, 3) standard error of p
    Sigma_shape: np.ndarray            # (K, 3, 3) surface scatter, ball of shape_radius
    ids: np.ndarray                    # (K,) int64 stable track ids
    t_ref: np.ndarray                  # (K,) mean stamp of the novel detections
    # (K,) bool: whether Sigma_shape came from a neighbourhood good enough to trust.  Paired with
    # Sigma_shape it is the complete input to a descriptor's shape classification, which is left to
    # the descriptor (it owns the number of shape classes).
    shape_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # (K,) int64: the scan index of the track's last matched detection, novel or not.
    last_scan: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (K, 3, 3): spread of the points behind the latest novel detection (its cell and slice).
    Sigma_support: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    # Evidence: (K,) log-odds, novel hits, seen-through misses; and (K,) flickers, the resampled scans
    # that found no match (position reliability, not evidence).
    logodds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_novel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    n_miss: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    n_flicker: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (4, 4) world -> gravity-aligned frame with the local ground at z = 0; set by the pipeline.
    T_ground: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.p.shape[0])


class KeypointEstimator:
    """Recursive keypoint estimator over an accumulated local map."""

    def __init__(self, cfg: Optional[KeypointConfig] = None, ring=None) -> None:
        self.cfg = cfg if cfg is not None else KeypointConfig()
        cfg = self.cfg
        cfg.validate()
        cc = _core.KeypointConfig()
        for f in ("xy_max", "z_min", "z_max", "N_h", "cell_size", "window",
                  "max_kp_per_slice", "novel_frac", "l_hit", "l_miss", "l_clamp",
                  "tau_logodds", "m_min_novel", "see_through", "see_through_margin",
                  "assoc_recency", "shape_min_points"):
            setattr(cc, f, getattr(cfg, f))
        cc.gate_radius = cfg.gate_cells * cfg.cell_size            # the core takes metres
        cc.buffer_voxel = cfg.voxel()
        cc.shape_radius = cfg.shape_radius * cfg.voxel()
        cc.centroid = cfg.buffer_update == "centroid"
        cc.range_weight = cfg.buffer_weight == "range"
        self._est = _core.Estimator(cc)
        if cfg.see_through:
            if ring is None:
                raise ValueError("keypoints.see_through needs the moving-object lane's ring")
            self._est.attach_ring(ring)

    # ------------------------------------------------------------------

    def update(self, Pa: np.ndarray, sensor: np.ndarray, plane: LocalPlane, stamp: float,
               k: int) -> KeypointReport:
        """One scan: ``Pa`` its points in the aligned-local frame (the map takes what it is given,
        the pipeline drops the movers first), ``sensor`` the sensor position there, ``plane`` GS's
        plane there, ``stamp`` its time and ``k`` its index.  If ``see_through``, the ring must
        already hold this scan."""
        cfg, est = self.cfg, self._est
        g = dict(gz=float(plane.gz), gx=float(plane.gx), gy=float(plane.gy),
                 sx=float(plane.sx), sy=float(plane.sy))
        sx, sy, sz = float(sensor[0]), float(sensor[1]), float(sensor[2])

        # The scan as the map takes it: the points inside the local window, one per buffer voxel
        # with the number of input points merged into it.  The dedup is transient; its keys are
        # packed relative to the sensor voxel purely to keep the indices inside 21 bits.
        inside = _core.in_roi(Pa, xy_max=cfg.xy_max, z_min=cfg.z_min, z_max=cfg.z_max, **g)
        Pv, pv_cnt, _ = _core.voxel_stats(
            Pa[inside], cfg.voxel(),
            np.floor(np.asarray(sensor, dtype=np.float64) / cfg.voxel()).astype(np.int64))

        est.set_ground(g["gz"], g["gx"], g["gy"])
        est.set_sensor(sx, sy, sz)
        n_marg, n_rej = est.accumulate(Pv, pv_cnt, int(k))

        # The fixed world lattice, windowed around the sensor: the cells are absolute and never
        # shift under a track.  Square even though the ROI is a circle (the dense image extent).
        ix0 = int(math.floor((sx - cfg.xy_max) / cfg.cell_size))
        iy0 = int(math.floor((sy - cfg.xy_max) / cfg.cell_size))
        W = H = int(math.ceil(2.0 * cfg.xy_max / cfg.cell_size)) + 2
        buf = est.buffer_xyz
        keys, count, zmin, zmax, csx, csy, csz, spread = _core.cell_table(
            buf, z_min=cfg.z_min, z_max=cfg.z_max, N_h=cfg.N_h, cell_size=cfg.cell_size,
            ix0=ix0, iy0=iy0, W=W, H=H, **g)

        est.set_lattice(ix0, iy0, W, H)
        est.set_stamp(float(stamp))
        cov = est.novel_counts(Pv, keys, count)
        d_p, d_slice, d_cell, d_score, _, d_novel, d_sup, d_nsup = est.detect(
            keys, count, zmin, zmax, csx, csy, csz, cov, spread)
        n_matched, n_spawned, n_missed, n_active = est.associate_and_update(
            d_p, d_slice, d_cell, d_score, d_novel, d_sup, d_nsup, keys, cov, int(k))
        n_dropped = est.prune(int(k))
        est.refresh_shapes()

        return KeypointReport(
            n_buffer_points=int(buf.shape[0]),
            n_buffer_scans=int(est.n_buffer_scans),
            n_scans_marginalized=int(n_marg),
            n_detections=int(d_p.shape[0]),
            n_novel_detections=int(d_novel.sum()),
            n_matched=n_matched, n_spawned=n_spawned, n_missed=n_missed, n_active=n_active,
            n_dropped=n_dropped,
            n_tracks=int(est.n_live + est.n_retired),
            n_persistent=int(est.n_persistent),
            n_buffer_rejected=int(n_rej),
        )

    # ------------------------------------------------------------------

    @property
    def n_tracks(self) -> int:
        return int(self._est.n_live + self._est.n_retired)

    def track_arrays(self) -> dict:
        """Every track's state as arrays: ``mu``, ``Sigma_support``, ``state``, ``logodds``,
        ``Sigma_shape``, ``shape_ok`` and the counters, in the estimator's chain order (live then
        retired).  ``alive`` is True for the tracks still inside the local window, which the
        estimator re-examines every scan, False for the retired ones it has finished with."""
        s = self._est.snapshot()
        alive = np.zeros(len(s["id"]), dtype=bool)
        alive[: int(self._est.n_live)] = True
        s["alive"] = alive
        s["Sigma_pos"] = self.sigma_pos(s["M2"], s["n_novel"])
        return s

    def sigma_pos(self, M2: np.ndarray, n_novel: np.ndarray) -> np.ndarray:
        """(K, 3, 3) covariance of the mean of the novel detections: the standard error
        ``(Psi + M2) / n^2``, ``M2`` the scatter of the detections about their mean and ``Psi`` the
        covariance of a position known only to its cell and slice, one prior detection (so that
        it is defined from the first hit)."""
        c = self.cfg
        psi = np.diag([c.cell_size ** 2] * 2 + [((c.z_max - c.z_min) / c.N_h) ** 2]) / 12.0
        n = np.maximum(np.asarray(n_novel, dtype=np.float64), 1.0)
        return (psi[None] + np.asarray(M2)) / (n * n)[:, None, None]

    def keypoints(self, persistent_only: bool = True, since: Optional[int] = None) -> Keypoints:
        """The persistent tracks (every track with ``persistent_only=False``), chain order.
        ``since``: without the tracks retired before scan ``since`` -- their ``last_scan`` is
        earlier still, so a ``last_scan >= since`` filter after it keeps exactly what it would
        have kept, while the cost stays with the recent tracks rather than the whole map."""
        s = self._est.snapshot() if since is None else self._est.snapshot_since(int(since))
        mask = (s["state"] == int(KeypointState.PERSISTENT)
                if persistent_only else np.ones(int(s["id"].size), dtype=bool))
        # Trust the shape only when the neighbourhood was accepted and actually held points.
        shape_ok = s["shape_ok"][mask].astype(bool) & (s["n_shape"][mask] > 0)
        return Keypoints(
            p=s["mu"][mask],
            Sigma_pos=self.sigma_pos(s["M2"][mask], s["n_novel"][mask]),
            Sigma_shape=s["Sigma_shape"][mask],
            ids=s["id"][mask].astype(np.int64),
            t_ref=s["t_ref"][mask].astype(np.float64),
            shape_ok=shape_ok,
            last_scan=s["last_scan"][mask].astype(np.int64),
            Sigma_support=s["Sigma_support"][mask],
            logodds=s["logodds"][mask],
            n_novel=s["n_novel"][mask].astype(np.int64),
            n_miss=s["n_miss"][mask].astype(np.int64),
            n_flicker=s["n_flicker"][mask].astype(np.int64),
        )

    def buffer(self, stride: int = 1) -> np.ndarray:
        """The accumulation buffer (the cloud the detector runs on), aligned-local frame."""
        return self._est.buffer_xyz[::max(1, int(stride))]
