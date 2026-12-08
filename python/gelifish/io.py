"""Sequences: any folder of scans, with poses from a file; or a dataset's, with its ground truth --
the SemanticKITTI layout (SemanticKITTI, HeLiMOS) or raw HeLiPR.

Any folder of ``.bin`` scans (float32 x y z i), in the numeric order of their names, stamped by
them if they are ns (HeLiPR's), else ``1 / rate`` apart, has no ground truth
(:attr:`Sequence.has_gt` False, :attr:`Sequence.poses` None): give it poses from a file
(:func:`read_pose_file`).

    <seq>/velodyne/NNNNNN.bin    x y z i, float32
    <seq>/labels/NNNNNN.label    uint32, semantic id in the low 16 bits (optional)
    <seq>/poses.txt              3x4 row-major per scan, in the camera frame
    <seq>/calib.txt              Tr: velodyne -> camera (identity for HeLiMOS)
    <seq>/times.txt              optional, seconds per scan

Poses go through the KITTI correction (``inv(Tr) P Tr``), so the world frame is the first scan's
LiDAR frame, z up.  HeLiMOS ships an identity ``Tr``, so the same path leaves its poses alone.
Not every scan is labelled (HeLiMOS labels contiguous chunks): :meth:`Sequence.frames` yields
``None`` labels for the rest.

A HeLiPR ``<root>/<Seq>/Deskewed_LiDAR/<Sensor>`` or raw ``<root>/<Seq>/LiDAR/<Sensor>`` (no
``velodyne/``) is read in place:

    Deskewed_LiDAR/<Sensor>/<t_ns>.bin        x y z i, float32
    LiDAR/<Sensor>/<t_ns>.bin                 the sensor's own record (:data:`HELIPR_RAW`)
    <root>/<Seq>/LiDAR_GT/<Sensor>_gt.txt     t_ns x y z qx qy qz qw, the local (start-anchored) frame
                                              (missing: :attr:`Sequence.has_gt` False)
    <root>/<Seq>/fast_lio/<Sensor>_poses.npy  (n, 4, 4) FAST-LIO poses, one per scan (optional)

Each scan takes the nearest-in-time GT pose, its pitch negated unless FAST-LIO's poses show the
file's pitch already runs with the scans (:func:`read_helipr_gt`); there are no labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["HELIPR_RAW", "AEVA_I", "Sequence", "read_calib_tr", "read_poses", "read_pose_file",
           "read_helipr_gt", "flip_pitch", "pitch_runs_opposite", "fastlio_path", "camera_to_velodyne"]

#: raw HeLiPR ``LiDAR/<Sensor>/<t_ns>.bin`` records; ``t`` is ns after the scan's stamp (Velodyne's: s)
HELIPR_RAW = {
    "Ouster": np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("t", "<u4"),
                        ("refl", "<u2"), ("ring", "<u2"), ("amb", "<u2")]),
    "Avia": np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("refl", "u1"), ("tag", "u1"),
                      ("line", "u1"), ("t", "<u4")]),
    # sessions up to 1691936557946849179 (Town01, Town02) carry no intensity: 25 B a point
    "Aeva": np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("refl", "<f4"), ("vel", "<f4"),
                      ("t", "<i4"), ("line", "u1")]),
    "Velodyne": np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("ring", "<u2"),
                          ("t", "<f4")]),
}
#: Aeva sessions after this stamp (Town03 on) append an f32 intensity: 29 B a point (HeLiPR's
#: File Player switches on the same stamp)
AEVA_I_FROM = 1691936557946849179
AEVA_I = np.dtype(HELIPR_RAW["Aeva"].descr + [("i", "<f4")])


def read_calib_tr(path) -> np.ndarray:
    """The 4x4 velodyne -> camera transform: the ``Tr:`` (or raw KITTI's ``Tr_velo_to_cam``) line
    of a ``calib.txt``, 12 floats, row-major 3x4."""
    for line in Path(path).read_text().splitlines():
        key, _, values = line.partition(":")
        if key.strip() in ("Tr", "Tr_velo_to_cam"):
            T = np.eye(4)
            T[:3, :4] = np.array(values.split(), dtype=np.float64).reshape(3, 4)
            return T
    raise ValueError(f"{path}: no 'Tr:' line; the odometry calib lives at "
                     f"<root>/sequences/<seq>/calib.txt")


def camera_to_velodyne(poses_cam: np.ndarray, Tr: np.ndarray) -> np.ndarray:
    """``(N, 4, 4)`` camera-frame poses -> velodyne frame: ``inv(Tr) P Tr``."""
    return np.linalg.inv(Tr) @ np.asarray(poses_cam, dtype=np.float64) @ Tr


def read_poses(path) -> np.ndarray:
    P = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    T = np.tile(np.eye(4), (len(P), 1, 1))
    T[:, :3, :] = P
    return T


def read_helipr_gt(path, fix_pitch: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """HeLiPR ``<Sensor>_gt.txt`` (``t_ns x y z qx qy qz qw``) -> ``(stamps_s (n,), poses (n, 4, 4))``.

    ``fix_pitch`` negates each rotation's pitch (:func:`flip_pitch`): the 2023 release's files
    (Town1/Town2) run their pitch opposite to their own scans.  There, Ouster and Avia alike, LiDAR
    odometry's (KISS-ICP, FAST-LIO) relative rotations correlate with the GT's at -0.9 about y
    (+0.8, +1.0 about x, z), and scans stacked on the GT put one patch of ground at 2.5 m spread on a
    7 deg slope, 0.4 m with the pitch negated; the positions are right as they are.  Later files
    (Town3, Roundabout, the v2 GT) are right as they are: :class:`Sequence` tells them apart
    (:func:`pitch_runs_opposite`)."""
    A = np.loadtxt(path, dtype=np.float64, ndmin=2)
    T = _tum(A)
    return A[:, 0] * 1e-9, flip_pitch(T) if fix_pitch else T


def read_pose_file(path, stamps: np.ndarray) -> np.ndarray:
    """``(len(stamps), 4, 4)`` sensor -> world poses, one per scan, taken as they are: a ``.npy`` of
    ``(n, 4, 4)``; text rows of 12 (KITTI's 3x4, row-major), one per scan; or text rows of 8,
    ``t x y z qx qy qz qw`` (TUM; ``t`` in s, or in ns as HeLiPR writes it), each scan taking the
    pose nearest its stamp (``stamps``, s)."""
    path = Path(path).expanduser()
    if path.suffix == ".npy":
        T = np.load(path)
    else:
        A = np.loadtxt(path, dtype=np.float64, ndmin=2)
        if A.shape[1] == 12:
            T = read_poses(path)
        elif A.shape[1] == 8:
            # shortcut: ns told from s by size (s since 1970 ~1.7e9, ns ~1.7e18); a relative ns clock reads as s
            t = A[:, 0] * (1e-9 if A[0, 0] > 1e12 else 1.0)
            if stamps[0] > t[-1] or stamps[-1] < t[0]:
                raise ValueError(f"{path}: poses over {t[0]:.3f} .. {t[-1]:.3f} s, scans over "
                                 f"{stamps[0]:.3f} .. {stamps[-1]:.3f} s: not the same clock")
            T = _tum(A)[_nearest(t, stamps)]
        else:
            raise ValueError(f"{path}: rows of {A.shape[1]} values; poses are rows of 12 (KITTI) or 8 (TUM)")
    if T.shape != (len(stamps), 4, 4):
        raise ValueError(f"{path}: poses of shape {T.shape} for {len(stamps)} scans")
    return T


def _tum(A: np.ndarray) -> np.ndarray:
    """``(n, 4, 4)`` poses of rows ``t x y z qx qy qz qw``."""
    T = np.tile(np.eye(4), (len(A), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(A[:, 4:8]).as_matrix()
    T[:, :3, 3] = A[:, 1:4]
    return T


def _nearest(t: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """Per stamp, the index of the nearest of the sorted times ``t``."""
    if len(t) == 1:
        return np.zeros(len(stamps), dtype=np.int64)
    i = np.clip(np.searchsorted(t, stamps), 1, len(t) - 1)
    return np.where(stamps - t[i - 1] <= t[i] - stamps, i - 1, i)


def flip_pitch(T: np.ndarray) -> np.ndarray:
    """``(n, 4, 4)`` poses with each rotation's pitch (yaw-pitch-roll, ZYX) negated."""
    ypr = Rotation.from_matrix(T[:, :3, :3]).as_euler("ZYX")
    ypr[:, 1] *= -1.0
    out = T.copy()
    out[:, :3, :3] = Rotation.from_euler("ZYX", ypr).as_matrix()
    return out


#: The correlation of scan-to-scan pitch with odometry's that :func:`pitch_runs_opposite` takes as
#: agreement.  Sessions settle at -0.96 .. -1.0 or +0.96 .. +1.0; where odometry's pitch is poor
#: (FAST-LIO on Roundabout02's Aeva: +0.14 flipped, -0.09 not) it cannot tell.
PITCH_AGREE = 0.5


def pitch_runs_opposite(gt: np.ndarray, odom: np.ndarray, every: int = 5) -> bool:
    """Whether the scan-to-scan pitch of ``gt`` fails to run with that of LiDAR odometry ``odom``
    (both ``(n, 4, 4)``, one per scan; every ``every``-th scan compared): a correlation under
    :data:`PITCH_AGREE`.  Unknown (no motion, or odometry too poor to tell) counts as opposite:
    the 2023 files' convention."""
    def pitch_steps(T):
        T = np.asarray(T, dtype=np.float64)[::every]
        return Rotation.from_matrix(np.linalg.inv(T[:-1])[:, :3, :3] @ T[1:, :3, :3]).as_rotvec()[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(pitch_steps(gt), pitch_steps(odom))[0, 1]
    return bool(np.isnan(c) or c < PITCH_AGREE)


def fastlio_path(seq_dir) -> Path:
    """FAST-LIO's poses saved beside a HeLiPR sequence: ``<Seq>/fast_lio/<Sensor>_poses.npy``."""
    d = Path(seq_dir).expanduser()
    return d.parents[1] / "fast_lio" / f"{d.name}_poses.npy"


class Sequence:
    """One sequence directory: scans, LiDAR-frame poses, stamps, labels."""

    #: returns nearer than this are dropped from the points: HeLiMOS's Ouster scans carry
    #: (0, 0, 0) no-returns.
    NO_RETURN = 0.5
    #: False without ground truth (a HeLiPR session without ``LiDAR_GT``, any other folder of
    #: scans): :attr:`poses` is None then, for the caller to set (:func:`read_pose_file`)
    has_gt = True

    def __init__(self, seq_dir, rate: float = 10.0) -> None:
        self.dir = Path(seq_dir).expanduser()
        if (self.dir / "velodyne").is_dir():
            calib = self.dir / "calib.txt"
            Tr = read_calib_tr(calib) if calib.exists() else np.eye(4)
            self.poses = camera_to_velodyne(read_poses(self.dir / "poses.txt"), Tr)
            self._scans = [self.dir / "velodyne" / f"{k:06d}.bin" for k in range(len(self.poses))]
            times = self.dir / "times.txt"
            self.stamps = (np.loadtxt(times, dtype=np.float64).reshape(-1) if times.exists()
                           else np.arange(len(self.poses), dtype=np.float64) / rate)
        else:                                       # HeLiPR's <t_ns>.bin, or any folder of scans
            self._scans = sorted(self.dir.glob("*.bin"), key=lambda p: (len(p.stem), p.stem))   # numeric order
            if not self._scans:
                raise FileNotFoundError(f"{self.dir}: no .bin scans (nor velodyne/, the SemanticKITTI layout)")
            stems = [p.stem for p in self._scans]
            # shortcut: names are stamps only if digits past 1e12 (ns, as HeLiPR's); a folder stamped otherwise
            # (s, a times file) gets 1 / rate
            ns = all(s.isdigit() for s in stems) and int(stems[0]) > 1e12
            self.stamps = (np.array(stems, dtype=np.float64) * 1e-9 if ns
                           else np.arange(len(stems), dtype=np.float64) / rate)
            gt = self.dir.parents[1] / "LiDAR_GT" / f"{self.dir.name}_gt.txt" if len(self.dir.parents) > 1 else None
            if gt is not None and gt.exists():
                tg, Tg = read_helipr_gt(gt, fix_pitch=False)
                self.poses = Tg[_nearest(tg, self.stamps)]
                # The pitch flip only where FAST-LIO's poses beside the session say so; without them,
                # the 2023 files' flip.
                lio = fastlio_path(self.dir)
                odom = np.load(lio) if lio.exists() else None
                if odom is None or odom.shape != self.poses.shape or pitch_runs_opposite(self.poses, odom):
                    self.poses = flip_pitch(self.poses)
            else:                                   # no ground truth: the caller gives the poses
                self.has_gt = False
                self.poses = None
        self.raw = HELIPR_RAW.get(self.dir.name) if self.dir.parent.name == "LiDAR" else None
        if self.raw is not None and self.dir.name == "Aeva" and int(self._scans[0].stem) > AEVA_I_FROM:
            self.raw = AEVA_I

    def __len__(self) -> int:
        return len(self._scans)

    def points(self, k: int) -> np.ndarray:
        """(N, 3) float64, sensor frame, every return in the file."""
        if self.raw is not None:
            P = np.fromfile(self._scans[k], self.raw)
            return np.stack([P["x"], P["y"], P["z"]], axis=1).astype(np.float64)
        P = np.fromfile(self._scans[k], np.float32)
        return P.reshape(-1, 4)[:, :3].astype(np.float64)

    def labels(self, k: int) -> Optional[np.ndarray]:
        """Per-point semantic id (uint16), or None if the scan is unlabelled."""
        p = self.dir / "labels" / f"{k:06d}.label"
        if not p.exists():
            return None
        return (np.fromfile(p, np.uint32) & 0xFFFF).astype(np.uint16)

    def frames(self, start: int = 0, stop: Optional[int] = None
               ) -> Iterator[Tuple[int, np.ndarray, np.ndarray, float, Optional[np.ndarray]]]:
        """Yield ``(k, points, T_ws, stamp, labels)`` for ``k`` in [start, stop), no-returns
        dropped (``NO_RETURN``) with the labels kept aligned."""
        if self.poses is None:
            raise ValueError(f"{self.dir}: no ground truth here; set poses first (read_pose_file)")
        stop = len(self) if stop is None else min(stop, len(self))
        for k in range(start, stop):
            P, lab = self.points(k), self.labels(k)
            if lab is not None and len(lab) != len(P):
                raise ValueError(f"{self.dir}: scan {k} has {len(P)} points but {len(lab)} labels")
            keep = np.einsum("ij,ij->i", P, P) >= self.NO_RETURN ** 2
            yield (k, P[keep], self.poses[k], float(self.stamps[k]), None if lab is None else lab[keep])
