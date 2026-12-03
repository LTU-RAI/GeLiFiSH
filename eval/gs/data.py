"""SemanticKITTI-layout sequences (SemanticKITTI, HeLiMOS) and the preprocessing every method gets.

    <seq>/velodyne/NNNNNN.bin   x y z i, float32
    <seq>/labels/NNNNNN.label   uint32, semantic id in the low 16 bits (HeLiMOS: some scans only)
    <seq>/poses.txt             3x4 row-major per scan, camera frame
    <seq>/calib.txt             Tr: velodyne -> camera (identity for HeLiMOS)
"""
from pathlib import Path

import numpy as np


def voxelize(P, size):
    """``(centroids, index)``: one centroid per ``size`` voxel (floor of x, y, z / size), in
    ascending (x, y, z) voxel order, the mean of every column of ``P``; ``index`` gives each point
    the row of its voxel."""
    ijk = np.floor(P[:, :3] / size).astype(np.int64) + (1 << 20)
    u, idx = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
    n = np.bincount(idx, minlength=len(u))
    C = np.stack([np.bincount(idx, weights=P[:, c], minlength=len(u)) for c in range(P.shape[1])], 1)
    return C / n[:, None], idx


def preprocess(P, lab, min_range, max_range, voxel, intensity_max):
    """Crop by horizontal distance, scale the intensity, then voxelize (``voxel`` 0: no
    voxelization).  Intensity: divided by ``intensity_max``, the largest value the sensor's
    intensity channel can take (its specification, not what a sequence happens to reach), and
    clipped to [0, 1]; ``None``: left raw (no known full scale).

    Returns ``(points, labels, centroids, index)``: the cropped raw points and their labels
    (None stays None), what a method labels, and each raw point's row in the centroids.
    """
    r2 = P[:, 0] ** 2 + P[:, 1] ** 2
    keep = (r2 >= min_range ** 2) & (r2 <= max_range ** 2)
    P, lab = P[keep], None if lab is None else lab[keep]
    if intensity_max is not None:
        P[:, 3] = np.clip(P[:, 3] / intensity_max, 0.0, 1.0)
    C, idx = voxelize(P, voxel) if voxel else (P, np.arange(len(P)))
    return P, lab, C, idx


class Sequence:
    def __init__(self, path):
        self.dir = Path(path).expanduser()
        self.n = len(list((self.dir / "velodyne").glob("*.bin")))
        self._poses = None

    def scan(self, k):
        """``(points (N, 4) float64: x y z intensity, labels (N,) uint16 or None)`` of scan ``k``,
        sensor frame."""
        P = np.fromfile(self.dir / "velodyne" / f"{k:06d}.bin", np.float32).reshape(-1, 4)
        f = self.dir / "labels" / f"{k:06d}.label"
        lab = (np.fromfile(f, np.uint32) & 0xFFFF).astype(np.uint16) if f.exists() else None
        if lab is not None and len(lab) != len(P):
            raise ValueError(f"{f}: {len(lab)} labels for {len(P)} points")
        return P.astype(np.float64), lab

    def pose(self, k):
        """4x4 sensor -> world of scan ``k`` (KITTI's ``inv(Tr) P Tr``)."""
        if self._poses is None:
            Tr, calib = np.eye(4), self.dir / "calib.txt"
            if calib.exists():
                for line in calib.read_text().splitlines():
                    key, _, v = line.partition(":")
                    if key.strip() in ("Tr", "Tr_velo_to_cam"):
                        Tr[:3, :4] = np.array(v.split(), np.float64).reshape(3, 4)
            T = np.tile(np.eye(4), (self.n, 1, 1))
            T[:, :3, :] = np.loadtxt(self.dir / "poses.txt", dtype=np.float64).reshape(-1, 3, 4)
            self._poses = np.linalg.inv(Tr) @ T @ Tr
        return self._poses[k]
