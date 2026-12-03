"""The preprocessing every scan goes through first, in the sensor frame: a crop, then a
voxelization.  Block 1 of the method; every lane reads the result.

* **Crop**: returns outside ``[min_range, max_range]`` horizontally of the sensor are
  removed.  ``min_range`` takes out the car carrying the sensor (its body travels with the
  sensor and is not part of the world); ``max_range`` the returns too sparse and noisy to
  use.
* **Voxelize**: one centroid per ``voxel`` voxel (anchored at the sensor), so the
  ground, moving-object and keypoint lanes see the same density-normalized scan.

It is a resampling, not a mask: the preprocessed scan is the scan, and per-point outputs
(ground labels, moving labels) are per point of it.  :func:`preprocess` gives it;
:func:`voxelize`'s index maps the points of a cropped scan to its rows, which is how labels
are scored against raw ground truth.

The work is ``cpp/gelifish/include/gelifish/preprocess/preprocess.hpp``: ``keep(points, min_range,
max_range)``, ``crop(...)``, ``voxelize(points, voxel) -> (centroids, index)`` and ``preprocess(points,
min_range, max_range, voxel)``, on (N, 3+) points (every column averaged).
"""
from __future__ import annotations

from gelifish._core import PreprocessConfig, crop, keep, preprocess, voxelize

__all__ = ["PreprocessConfig", "keep", "crop", "voxelize", "preprocess"]
