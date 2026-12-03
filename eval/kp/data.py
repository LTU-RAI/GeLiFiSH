"""HeLiPR streams, the preprocessing every method gets, windows and viewpoint-distance pairs.

    <root>/<seq>/Deskewed_LiDAR/<sensor>/<ns timestamp>.bin   float32 x y z i, one scan
    <root>/<seq>/LiDAR_GT/global_<sensor>_gt.txt              t[ns] x y z qx qy qz qw, sensor -> world

Imports numpy and scipy only.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def voxelize(P, size):
    """``(centroids, index)``: one centroid per ``size`` voxel (floor of x, y, z / size), in
    ascending (x, y, z) voxel order, the mean of every column of ``P``; ``index`` gives each point
    the row of its voxel.  The same function as the GS and MOS evaluations (eval/gs, eval/mos)."""
    ijk = np.floor(P[:, :3] / size).astype(np.int64) + (1 << 20)
    u, idx = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
    n = np.bincount(idx, minlength=len(u))
    C = np.stack([np.bincount(idx, weights=P[:, c], minlength=len(u)) for c in range(P.shape[1])], 1)
    return C / n[:, None], idx


def preprocess(P, min_range, max_range, voxel):
    """Crop by horizontal distance, then one centroid per voxel (``voxel`` 0: none): ``(M, 4)``
    float64.  The intensity column is the voxel's mean, unscaled: no method here reads it."""
    r2 = P[:, 0] ** 2 + P[:, 1] ** 2
    P = P[(r2 >= min_range ** 2) & (r2 <= max_range ** 2)]
    return voxelize(P, voxel)[0] if voxel else P


def quat_to_R(q):
    """``(n, 3, 3)`` rotations of ``(n, 4)`` quaternions ``qx qy qz qw``."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


class Stream:
    """One scan stream (sequence, sensor): the scan files and, per scan, the GT pose nearest in time."""

    def __init__(self, root, seq, sensor):
        self.root, self.seq, self.sensor = Path(root).expanduser(), seq, sensor
        d = self.root / seq / "Deskewed_LiDAR" / sensor
        self.files = sorted(d.glob("*.bin"), key=lambda p: int(p.stem))
        if not self.files:
            raise FileNotFoundError(f"no .bin scans under {d}")
        gt = np.loadtxt(self.root / seq / "LiDAR_GT" / f"global_{sensor}_gt.txt", ndmin=2)
        gt = gt[np.argsort(gt[:, 0])]
        stamps = np.array([float(p.stem) for p in self.files])
        i = np.clip(np.searchsorted(gt[:, 0], stamps), 1, len(gt) - 1)
        i = np.where(stamps - gt[i - 1, 0] <= gt[i, 0] - stamps, i - 1, i)
        self.poses = np.tile(np.eye(4), (len(self.files), 1, 1))
        self.poses[:, :3, :3] = quat_to_R(gt[i, 4:8])
        self.poses[:, :3, 3] = gt[i, 1:4]

    def __len__(self):
        return len(self.files)

    def read(self, k, pre):
        """Scan ``k`` preprocessed, sensor frame, (M, 4) float64."""
        P = np.fromfile(self.files[k], np.float32).reshape(-1, 4).astype(np.float64)
        return preprocess(P[np.isfinite(P).all(1)], pre["min_range"], pre["max_range"], pre["voxel"])

    def steps(self, k, n, min_step):
        """The window's scans: ``k``, then the following scans, skipping any that moved less than
        ``min_step`` m (3-D) from the last one kept, until ``n``: consecutive while driving, but a
        stop cannot fill the window with copies of one view."""
        keep = [k]
        for j in range(k + 1, len(self)):
            if len(keep) == n:
                break
            if np.linalg.norm(self.poses[j][:3, 3] - self.poses[keep[-1]][:3, 3]) >= min_step:
                keep.append(j)
        return keep

    def window(self, k, pre, N_scans, min_step):
        """The window's scans in scan ``k``'s frame, merged and voxelized again: (W, 4) float32."""
        inv, out = np.linalg.inv(self.poses[k]), []
        for j in self.steps(k, N_scans, min_step):
            P, T = self.read(j, pre), inv @ self.poses[j]
            out.append(np.c_[P[:, :3] @ T[:3, :3].T + T[:3, 3], P[:, 3]])
        W = np.vstack(out)
        return (voxelize(W, pre["voxel"])[0] if len(out) > 1 and pre["voxel"] else W).astype(np.float32)


def heading(poses):
    """Yaw of each pose's x axis in the world XY plane [rad]."""
    return np.arctan2(poses[:, 1, 0], poses[:, 0, 0])


def dyaw(a, b):
    """Absolute heading difference [deg], 0 ... 180."""
    return np.degrees(np.abs((b - a + np.pi) % (2 * np.pi) - np.pi))


def n_scans(win, sensor):
    """Scans in a window of ``sensor``: ``win["N_scans"]``, times ``win["scale"][sensor]`` for the sparse ones."""
    return win["N_scans"] * win.get("scale", {}).get(sensor, 1)


def keyframes(poses, K, n_scans, rng):
    """``K`` keyframes spread uniformly and at random over the trajectory: cut it into ``K`` pieces of
    equal path length (XY) and draw one scan from each, so a stop does not pile keyframes up.  The last
    ``n_scans`` scans are left out (their window would be short)."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2, 3], axis=0), axis=1))][: len(poses) - n_scans]
    piece = np.minimum((K * s / s[-1]).astype(np.int64), K - 1)
    return np.array([rng.choice(np.flatnonzero(piece == p)) for p in np.unique(piece)], np.int64)


def band_pairs(pa, kf, pb, bands, yaw_max):
    """``[(i, j, band, xy distance, heading difference)]``: for each keyframe ``i`` of A and each band,
    the scan ``j`` of B whose XY distance is closest to the band's target, among the scans heading within
    ``yaw_max`` degrees of ``i`` (so a band is a translation, not the other lane driven the other way).
    Every band then holds the same places, so a trend over the bands is the viewpoint distance, not the
    scenery.  ``bands``: name -> (target, lo, hi) metres."""
    reach = max(hi for _, _, hi in bands.values())
    tree, ya, yb, out = cKDTree(pb[:, :2, 3]), heading(pa), heading(pb), []
    for i in kf:
        js = np.asarray(tree.query_ball_point(pa[i, :2, 3], reach), np.int64)
        js = js[dyaw(ya[i], yb[js]) < yaw_max] if len(js) else js
        if not len(js):
            continue
        d = np.hypot(*(pb[js, :2, 3] - pa[i, :2, 3]).T)
        for name, (t, lo, hi) in bands.items():
            inb = np.flatnonzero((d >= lo) & (d < hi))
            if len(inb):
                m = inb[np.argmin(np.abs(d[inb] - t))]
                out.append((int(i), int(js[m]), name, float(d[m]), float(dyaw(ya[i], yb[js[m]]))))
    return out


def yaw_pairs(pa, kf, pb, bins, reach):
    """``[(i, j, bin, xy distance, heading difference)]``: for each keyframe ``i`` of A and each heading
    bin, the scan ``j`` of B nearest in XY within ``reach`` metres whose heading differs from ``i``'s by
    ``lo`` <= dyaw < ``hi`` degrees.  ``bins``: name -> (lo, hi)."""
    tree, ya, yb, out = cKDTree(pb[:, :2, 3]), heading(pa), heading(pb), []
    for i in kf:
        js = np.asarray(tree.query_ball_point(pa[i, :2, 3], reach), np.int64)
        if not len(js):
            continue
        d, a = np.hypot(*(pb[js, :2, 3] - pa[i, :2, 3]).T), dyaw(ya[i], yb[js])
        for name, (lo, hi) in bins.items():
            inb = np.flatnonzero((a >= lo) & (a < hi))
            if len(inb):
                m = inb[np.argmin(d[inb])]
                out.append((int(i), int(js[m]), name, float(d[m]), float(a[m])))
    return out


def window_id(stream, k):
    return f"{stream.seq}_{stream.sensor}_{k}"
