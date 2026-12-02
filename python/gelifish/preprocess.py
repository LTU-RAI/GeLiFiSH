"""The preprocessing every scan goes through first, in the sensor frame: a crop, then a
voxelization.  Block 1 of the method; every lane reads the result.

* **Crop**: returns outside ``[min_range, max_range]`` horizontally of the sensor are
  removed.  ``min_range`` takes out the car carrying the sensor (its body travels with the
  sensor and is not part of the world); ``max_range`` the returns too sparse and noisy to
  use.
* **Voxelize**: one centroid per ``input_voxel`` voxel (anchored at the sensor), so the
  ground, moving-object and keypoint lanes see the same density-normalized scan.

It is a resampling, not a mask: the preprocessed scan is the scan, and per-point outputs
(ground labels, moving labels) are per point of it.  :func:`preprocess` gives it;
:func:`voxelize`'s index maps the points of a cropped scan to its rows, which is how labels
are scored against raw ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = ["PreprocessConfig", "keep", "crop", "voxelize", "preprocess"]


@dataclass
class PreprocessConfig:
    """The input every lane reads.  ``min_range`` takes out the car carrying the sensor (the
    benchmarks label nothing there), ``max_range`` the returns too sparse to use (GS's range, as
    Patchwork++).  ``voxel`` is the centroid grid: one density-normalized scan for all lanes."""

    min_range: float = 3.0             # m, horizontal
    max_range: float = 80.0            # m, horizontal
    voxel: float = 0.1                 # m

    def validate(self) -> None:
        if self.min_range < 0.0:
            raise ValueError("min_range must be >= 0")
        if self.max_range <= self.min_range:
            raise ValueError("max_range must exceed min_range")
        if self.voxel <= 0.0:
            raise ValueError("voxel must be positive")


def keep(points: np.ndarray, min_range: float, max_range: float) -> np.ndarray:
    """Boolean index of the points of a sensor-frame scan whose horizontal distance
    from the sensor lies in ``[min_range, max_range]``.  Non-finite points are out."""
    p = np.asarray(points)
    r2 = p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1]
    return (r2 >= min_range * min_range) & (r2 <= max_range * max_range)


def crop(points: np.ndarray, min_range: float, max_range: float) -> np.ndarray:
    """The points of a sensor-frame scan within ``[min_range, max_range]`` horizontally."""
    p = np.asarray(points)
    return p[keep(p, min_range, max_range)]


def voxelize(points: np.ndarray, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(centroids, index)``: one centroid per occupied ``voxel`` voxel (floor of the
    coordinate over ``voxel``), in ascending (x, y, z) voxel order, the mean of every column
    of ``points``; ``index`` gives each point the row of its voxel.  Pure numpy, and the order is part of the
    contract: a baseline driver carrying a copy gets masks over the centroids that line up with ours row for row."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) == 0:
        return p.copy(), np.zeros(0, np.int64)
    ijk = np.floor(p[:, :3] / voxel).astype(np.int64) + (1 << 20)
    u, idx = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
    n = np.bincount(idx, minlength=len(u))
    out = np.stack([np.bincount(idx, weights=p[:, c], minlength=len(u)) for c in range(p.shape[1])], 1)
    return out / n[:, None], idx


def preprocess(points: np.ndarray, min_range: float, max_range: float, voxel: float) -> np.ndarray:
    """The scan as every lane reads it: cropped, then one centroid per ``voxel`` voxel."""
    return voxelize(crop(points, min_range, max_range), voxel)[0]
