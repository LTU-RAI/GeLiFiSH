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

from collections import deque
from typing import Optional, Tuple

import numpy as np

from gelifish import _core
from gelifish._core import MosConfig
from gelifish.ground import GroundConfig, LocalPlane
from gelifish.preprocess import PreprocessConfig

__all__ = ["MosConfig", "MovingSegmenter", "grow_moving"]

_VOXEL_RESET = 60.0     # s a voxel may go unobserved before its memory starts over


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
    """MOS scan by scan: :meth:`update` takes the scan, :meth:`online` / :meth:`delayed` label it."""

    def __init__(self, cfg: Optional[MosConfig] = None, ground: Optional[GroundConfig] = None,
                 pre: Optional[PreprocessConfig] = None, visibility: bool = False) -> None:
        self.cfg = cfg if cfg is not None else MosConfig()
        ground = ground if ground is not None else GroundConfig()
        pre = pre if pre is not None else PreprocessConfig()
        self.cfg.validate(ground.band)
        c = self.cfg
        self._band = ground.band
        self._margin = c.margin if c.margin is not None else ground.voxel   # Delta r = v_g
        self._vm = c.voxel_size if c.voxel_size is not None else 0.5 * ground.voxel   # v_m = v_g / 2
        self._visibility = visibility       # the ring also builds the seen-through test's images
        self._ring = _core.MosRing(c.history + c.delay if c.enabled else 1, c.res, c.fill)
        self._vox = (_core.VoxMem(self._vm, c.voxel_range, ground.band, c.grow_zmax, self._margin,
                                  c.voxel_tol, pre.min_range, c.voxel_decay, _VOXEL_RESET,
                                  c.delay + 1 if c.delay > 0 else 0)
                     if c.enabled and c.voxel else None)
        # Delayed labels: the last delay + 1 scans' (points, height over the plane, GS's ground
        # mask, online (votes, denominator) once online() saw the scan: the scans before it are the
        # ones its delayed label counts, so they are not voted again).
        self._delayed = c.enabled and c.delay > 0
        self._rec: deque = deque(maxlen=c.delay + 1)
        self._cur = None                    # (Pa, h, ground_mask) of the scan update saw last
        self._online: Optional[np.ndarray] = None

    @property
    def ring(self):
        """The ring of range images (what the keypoint lane's seen-through test reads)."""
        return self._ring

    def update(self, Pa: np.ndarray, sensor: np.ndarray, plane: LocalPlane, stamp: float,
               ground_mask: Optional[np.ndarray] = None) -> None:
        """One scan: ``Pa`` its (preprocessed) points in the aligned-local frame, ``sensor`` the
        sensor position there, ``plane`` GS's plane there, ``stamp`` its time, ``ground_mask`` GS's ground
        mask of the scan at ``grow_ground`` (needed with ``grow`` and ``grow_ground > 0``)."""
        cfg = self.cfg
        h = plane.height(Pa) if cfg.enabled or self._visibility else None
        # the same pass builds the seen-through test's images, which need to know which returns are ground
        gflag = (h < self._band).astype(np.uint8) if self._visibility else None
        self._ring.push(Pa, np.asarray(sensor).reshape(1, 3), gflag)
        if not cfg.enabled:
            return
        if self._vox is not None:
            self._vox.step(Pa, sensor, plane.as_array(), stamp, self._ring)
        if self._delayed:
            self._rec.append([Pa, h, ground_mask, None])
        self._cur = (Pa, h, ground_mask)
        self._online = None

    def online(self) -> np.ndarray:
        """Per point of the scan :meth:`update` saw last, True where it is moving: seeded by at
        least ``votes`` of the previous ``history`` scans (and ``vote_frac`` of the views that could
        have seen it) or by its voxel's memory, above the ground band, grown into whole objects."""
        if not self.cfg.enabled:
            raise RuntimeError("online needs mos.enabled")
        if self._cur is None:
            raise RuntimeError("online needs an update first")
        if self._online is None:
            self._online = self._compute_online()
        return self._online.copy()

    def _compute_online(self) -> np.ndarray:
        Pa, h, ground_mask = self._cur
        votes, den = self._votes_where(Pa, self._can_seed(h), 1, self.cfg.history)
        if self._rec and self._rec[-1][0] is Pa:
            self._rec[-1][3] = (votes, den)     # its delayed label reuses these
        extra = (self._voxel_seeds(self._vox.vf, self._vox.vr, self._vox.tracked)
                 if self._vox is not None else None)
        return self._grown(Pa, h, votes, den, ground_mask, extra)

    def delayed(self, lag: Optional[int] = None) -> Optional[np.ndarray]:
        """Labels of the scan ``lag`` updates back (default ``delay``; 0 is the newest), in that
        scan's own point order.  Same cue and growth as :meth:`online`, but the ``lag`` scans after
        it vote too -- space an object has since left was seen free -- besides the ``history - 1``
        before it.  A smaller ``lag`` is for the last scans of a sequence, which have no full
        future.  None while fewer than ``lag + 1`` scans were updated."""
        cfg = self.cfg
        if not self._delayed:
            raise RuntimeError("delayed needs mos.enabled and mos.delay > 0")
        lag = cfg.delay if lag is None else lag
        if not 0 <= lag <= cfg.delay:
            raise ValueError("need 0 <= lag <= delay")
        if lag >= len(self._rec):
            return None
        rec = self._rec[-1 - lag]
        Pa, h, ground_mask, before = rec
        can = self._can_seed(h)
        v_after, d_after = self._votes_where(Pa, can, 0, lag)
        if before is None:                      # online labels were not asked for this scan
            before = rec[3] = self._votes_where(Pa, can, lag + 1, lag + cfg.history)
        v_before, d_before = before
        extra = None
        if self._vox is not None:
            ff, fh, tr, vf, vr = self._vox.after(lag)         # free observations / hits since that scan
            extra = self._voxel_seeds(vf + ff, vr + ff + fh, tr)
        return self._grown(Pa, h, v_after + v_before, d_after + d_before, ground_mask, extra)

    # ------------------------------------------------------------------

    def _votes(self, Pa: np.ndarray, skip: int, upto: int) -> Tuple[np.ndarray, np.ndarray]:
        """Votes and the denominator ``vote_den`` names, over the ring's scans of age [skip, upto)."""
        cfg = self.cfg
        votes, seen, reach = self._ring.votes_seen_reach(Pa, self._margin, skip, upto)
        return votes, (reach if cfg.vote_den == "reach" else seen)

    def _can_seed(self, h: np.ndarray) -> np.ndarray:
        """Points :meth:`_grown` can take as seeds: over the ground band and, with growth, under its
        ceiling (it bins ``band <= h < grow_zmax`` only).  A vote anywhere else is never read."""
        if self.cfg.grow:
            return (h >= self._band) & (h < self.cfg.grow_zmax)
        return ~(h < self._band)

    def _votes_where(self, Pa: np.ndarray, can: np.ndarray, skip: int, upto: int
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """:meth:`_votes` for the points ``can`` selects, zero for the rest.  Same values where
        it matters: a point votes against the ring alone."""
        votes = np.zeros(len(Pa), np.uint8)
        den = np.zeros(len(Pa), np.uint8)
        if can.any():
            votes[can], den[can] = self._votes(Pa[can], skip, upto)
        return votes, den

    def _voxel_seeds(self, free: np.ndarray, reach: np.ndarray, tracked: np.ndarray) -> np.ndarray:
        """The ring's vote rule on a voxel's free and reach counts, for the points whose voxel the
        memory tracks."""
        cfg = self.cfg
        return tracked.astype(bool) & (free >= cfg.votes) & (free >= cfg.vote_frac * reach)

    def _grown(self, Pa: np.ndarray, h: np.ndarray, votes: np.ndarray, seen: np.ndarray,
               ground_mask: Optional[np.ndarray], extra: Optional[np.ndarray]) -> np.ndarray:
        """Seeds from the votes (and ``extra``, the voxel memory's), then growth; ``seen`` is the
        denominator of the vote fraction, ``ground_mask`` the ground mask that growth spares.  Shared by the
        online and delayed labels."""
        cfg = self.cfg
        seed = (votes >= cfg.votes) & (votes >= cfg.vote_frac * seen)
        if extra is not None:
            seed |= extra
        seed &= ~(h < self._band)
        if not cfg.grow:
            return seed
        mov = grow_moving(Pa[:, :2], h, seed, self._band, self._vm, cfg.grow_zmax,
                          cfg.grow_frac, cfg.grow_floor, cfg.grow_top, cfg.grow_min_seeds)
        if ground_mask is not None:
            mov &= ~ground_mask
        return mov
