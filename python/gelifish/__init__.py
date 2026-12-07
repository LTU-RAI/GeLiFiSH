"""GeLiFiSH: pose-free ground, moving-point labels and persistent keypoints for LiDAR.

The chain, each lane reading only the ones before it:
preprocess -> ground -> moving objects -> keypoints (:class:`Gelifish` wires it).
Load a config with :func:`gelifish.config.load`.
"""
from gelifish.ground import GroundConfig, GroundSegmenter, LocalPlane
from gelifish.keypoints import (KeypointConfig, KeypointEstimator, KeypointReport,
                                KeypointState, Keypoints)
from gelifish.mos import MosConfig, MovingSegmenter
from gelifish.pipeline import Config, Gelifish, Report, Scan
from gelifish.preprocess import PreprocessConfig, crop, keep, preprocess, voxelize

from gelifish._core import __version__  # the core's CMake project version
__all__ = [
    "Config", "Gelifish", "Report", "Scan",
    "PreprocessConfig", "crop", "keep", "preprocess", "voxelize",
    "GroundConfig", "GroundSegmenter", "LocalPlane",
    "MosConfig", "MovingSegmenter",
    "KeypointConfig", "KeypointEstimator", "KeypointReport", "KeypointState", "Keypoints",
]
