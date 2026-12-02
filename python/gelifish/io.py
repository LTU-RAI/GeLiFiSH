"""Sequences in the SemanticKITTI layout (SemanticKITTI, HeLiMOS) or raw HeLiPR.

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

Each scan takes the nearest-in-time GT pose; there are no labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["HELIPR_RAW", "AEVA_I", "Sequence", "read_calib_tr", "read_poses", "read_helipr_gt", "camera_to_velodyne"]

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

    ``fix_pitch`` negates each rotation's pitch (yaw-pitch-roll, ZYX): the files' pitch runs
    opposite to their own scans.  On Town1/Town2, Ouster and Avia alike, LiDAR odometry's
    (KISS-ICP, FAST-LIO) relative rotations correlate with the GT's at -0.9 about y (+0.8, +1.0
    about x, z), and scans stacked on the GT put one patch of ground at 2.5 m spread on a 7 deg
    slope, 0.4 m with the pitch negated; the positions are right as they are."""
    A = np.loadtxt(path, dtype=np.float64)
    T = np.tile(np.eye(4), (len(A), 1, 1))
    rot = Rotation.from_quat(A[:, 4:8])
    if fix_pitch:
        ypr = rot.as_euler("ZYX")
        ypr[:, 1] *= -1.0
        rot = Rotation.from_euler("ZYX", ypr)
    T[:, :3, :3] = rot.as_matrix()
    T[:, :3, 3] = A[:, 1:4]
    return A[:, 0] * 1e-9, T


class Sequence:
    """One sequence directory: scans, LiDAR-frame poses, stamps, labels."""

    #: returns nearer than this are dropped from the points: HeLiMOS's Ouster scans carry
    #: (0, 0, 0) no-returns.
    NO_RETURN = 0.5
    #: False for a HeLiPR session without ``LiDAR_GT``: :attr:`poses` are identities then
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
        else:
            self._scans = sorted(self.dir.glob("*.bin"), key=lambda p: int(p.stem))
            if not self._scans:
                raise FileNotFoundError(f"{self.dir}: neither velodyne/ (SemanticKITTI layout) nor "
                                        f"<t_ns>.bin scans (HeLiPR Deskewed_LiDAR/<Sensor>)")
            self.stamps = np.array([int(f.stem) for f in self._scans], dtype=np.float64) * 1e-9
            gt = self.dir.parents[1] / "LiDAR_GT" / f"{self.dir.name}_gt.txt"
            if gt.exists():
                tg, Tg = read_helipr_gt(gt)
                i = np.clip(np.searchsorted(tg, self.stamps), 1, len(tg) - 1)
                self.poses = Tg[np.where(self.stamps - tg[i - 1] <= tg[i] - self.stamps, i - 1, i)]
            else:                                   # no GT (HeLiPR's Town3): identity, run on odometry
                self.has_gt = False
                self.poses = np.tile(np.eye(4), (len(self._scans), 1, 1))
        self.raw = HELIPR_RAW.get(self.dir.name) if self.dir.parent.name == "LiDAR" else None
        if self.raw is not None and self.dir.name == "Aeva" and int(self._scans[0].stem) > AEVA_I_FROM:
            self.raw = AEVA_I

    def __len__(self) -> int:
        return len(self.poses)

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
        stop = len(self) if stop is None else min(stop, len(self))
        for k in range(start, stop):
            P, lab = self.points(k), self.labels(k)
            if lab is not None and len(lab) != len(P):
                raise ValueError(f"{self.dir}: scan {k} has {len(P)} points but {len(lab)} labels")
            keep = np.einsum("ij,ij->i", P, P) >= self.NO_RETURN ** 2
            yield (k, P[keep], self.poses[k], float(self.stamps[k]), None if lab is None else lab[keep])
