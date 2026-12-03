"""SemanticKITTI-layout sequences (SemanticKITTI, HeLiMOS) and the preprocessing every method gets.

    <seq>/velodyne/NNNNNN.bin   x y z i, float32
    <seq>/labels/NNNNNN.label   uint32, semantic id in the low 16 bits (HeLiMOS: some scans only)
    <seq>/poses.txt             3x4 row-major per scan, camera frame
    <seq>/calib.txt             Tr: velodyne -> camera (identity for HeLiMOS)

Imports numpy only: the drivers run in the methods' own environments and import this too.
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


def preprocess(P, lab, min_range, max_range, voxel):
    """Crop by horizontal distance, then voxelize (``voxel`` 0: no voxelization).  The same
    crop and voxelization as the GS evaluation (eval/gs); the intensity column is the voxel's mean,
    unscaled (GeLiFiSH's MOS does not read it).

    Returns ``(points, labels, centroids, index)``: the cropped raw points and their labels
    (None stays None), what a method labels, and each raw point's row in the centroids.
    """
    r2 = P[:, 0] ** 2 + P[:, 1] ** 2
    keep = (r2 >= min_range ** 2) & (r2 <= max_range ** 2)
    P, lab = P[keep], None if lab is None else lab[keep]
    C, idx = voxelize(P, voxel) if voxel else (P, np.arange(len(P)))
    return P, lab, C, idx


def scan_ranges(frames, warmup, start=0, stop=None):
    """``[(lo, hi), ...]``: each contiguous run of ``frames`` in ``[start, stop)``, preceded by
    ``warmup`` scans that are run but not scored -- one fresh method run per range."""
    ks = sorted(k for k in frames if k >= start and (stop is None or k < stop))
    if not ks:
        return []
    cuts = [i for i in range(1, len(ks)) if ks[i] != ks[i - 1] + 1]
    return [(max(ks[i] - warmup, start), ks[j - 1] + 1)
            for i, j in zip([0] + cuts, cuts + [len(ks)])]


def save_mask(path, mask):
    """The mask contract between drivers and the scorer: ``n`` points, ``bits`` = packed mask,
    over the preprocessed scan's centroids (True = moving)."""
    np.savez(path, n=len(mask), bits=np.packbits(mask))


def load_mask(path, n):
    with np.load(path) as f:
        if int(f["n"]) != n:
            raise ValueError(f"{path}: {int(f['n'])} points, the preprocessed scan has {n}")
        return np.unpackbits(f["bits"], count=n).astype(bool)


class Sequence:
    def __init__(self, path):
        self.dir = Path(path).expanduser()
        self.n = len(list((self.dir / "velodyne").glob("*.bin")))

    def labelled(self):
        """Sorted indices of the scans that have a label file."""
        return sorted(int(f.stem) for f in (self.dir / "labels").glob("*.label"))

    def scan(self, k, labels=True):
        """``(points (N, 4) float64: x y z intensity, labels (N,) uint16 or None)`` of scan ``k``,
        sensor frame."""
        P = np.fromfile(self.dir / "velodyne" / f"{k:06d}.bin", np.float32).reshape(-1, 4)
        lab = None
        f = self.dir / "labels" / f"{k:06d}.label"
        if labels and f.exists():
            lab = (np.fromfile(f, np.uint32) & 0xFFFF).astype(np.uint16)
            if len(lab) != len(P):
                raise ValueError(f"{f}: {len(lab)} labels for {len(P)} points")
        return P.astype(np.float64), lab

    def poses(self):
        """``(n, 3, 4)`` sensor -> world, KITTI's ``inv(Tr) P Tr`` (the camera-frame file in the
        LiDAR frame; HeLiMOS's ``Tr`` is the identity)."""
        Tr, calib = np.eye(4), self.dir / "calib.txt"
        if calib.exists():
            for line in calib.read_text().splitlines():
                key, _, v = line.partition(":")
                if key.strip() in ("Tr", "Tr_velo_to_cam"):
                    Tr[:3, :4] = np.array(v.split(), np.float64).reshape(3, 4)
        T = np.tile(np.eye(4), (self.n, 1, 1))
        T[:, :3, :] = np.loadtxt(self.dir / "poses.txt", dtype=np.float64).reshape(-1, 3, 4)
        return (np.linalg.inv(Tr) @ T @ Tr)[:, :3]
