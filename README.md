<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
  <img src="assets/logo_light.svg" alt="GeLiFiSH: Geometric LiDAR Filtering with Sequential Hypothesis testing">
</picture>

### Recursive LiDAR Keypoint Estimation with Ground and Moving Object Segmentation

[![arXiv](https://img.shields.io/badge/Arxiv-2611.30402-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2611.30402)
![Python](https://img.shields.io/badge/Python-00599C?logo=python&logoColor=ffdd54)
![C++](https://img.shields.io/badge/C++-00599C?logo=cplusplus&logoColor=white)
![Learning-free](https://img.shields.io/badge/Learning--free-55A868)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)
[![InLiER](https://img.shields.io/badge/InLiER-keypoint_detector-4C72B0)](https://github.com/LTU-RAI/InLiER)
[![GS](https://img.shields.io/badge/GS-ground_segmentation-DA8BC3)](docs/library.md#each-block-on-its-own)
[![MOS](https://img.shields.io/badge/MOS-moving_object_segmentation-C44E52)](docs/library.md#each-block-on-its-own)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)

[**Nikolaos Stathoulopoulos**](https://github.com/nstathou) · [**George Nikolakopoulos**](https://github.com/geonikolak)

</div>

## 💡 Introduction

LiDAR registration and loop closure often rely on sparse keypoints, which must remain repeatable across sessions,
viewpoints, and sensors. To handle differing scan patterns, detectors typically operate on accumulated submaps, which
introduces latency and processes each submap independently, so repeated observations are never fused. Height-based
detectors also reference structure to an estimated ground, so its inconsistency across sessions propagates into the
keypoints. Moreover, dynamic objects leave ghost trails that can be mistaken for static structure.

**GeLiFiSH** is a learning-free
filter that recursively estimates persistent keypoints at scan rate. A height-structure detector
([InLiER](https://github.com/LTU-RAI/InLiER)'s) runs on a rolling voxel map, and detections initialize tracks with a
position, covariance, and existence probability, accepted or rejected by a sequential probability ratio test.

```
raw scan ─► preprocess ─► ground (GS) ─► mos (MOS) ─► keypoints (KP)
            crop +        plane +        free-space    rolling map, 
            voxelize      patches        cues, growth  tracks, log-odds test
```

- **Ground segmentation** provides a sensor-agnostic height reference: each scan is segmented on its own, with no map,
  no pose and no sensor-height prior.
- **Moving object segmentation** removes dynamic points before map insertion, so ghost trails never become static
  structure.
- **Keypoint estimation** fuses repeated observations of the same keypoint instead of processing each submap
  independently, and keeps it only while the evidence holds.

With one parameter set and no sensor-height prior, both segmentation modules outperform their baselines on average.
On SemanticKITTI, HeLiMOS, and HeLiPR, spanning five LiDARs and multiple sessions, GeLiFiSH attains the highest
average keypoint repeatability among the compared detectors.

<table>
  <tr>
    <td align="center"><img src="assets/sensors/ouster.png" alt="" height="24" align="absmiddle"> <b>Ouster OS2-128</b><br><img src="assets/helipr_ouster.gif" alt="GeLiFiSH on HeLiPR, Ouster OS2-128" width="100%"/></td>
    <td align="center"><img src="assets/sensors/aeva.png" alt="" height="24" align="absmiddle"> <b>Aeva Aeries II</b><br><img src="assets/helipr_aeva.gif" alt="GeLiFiSH on HeLiPR, Aeva Aeries II" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/sensors/avia.png" alt="" height="24" align="absmiddle"> <b>Livox Avia</b><br><img src="assets/helipr_avia.gif" alt="GeLiFiSH on HeLiPR, Livox Avia" width="100%"/></td>
    <td align="center"><img src="assets/sensors/velodyne.png" alt="" height="24" align="absmiddle"> <b>Velodyne VLP-16</b><br><img src="assets/helipr_velodyne.gif" alt="GeLiFiSH on HeLiPR, Velodyne VLP-16" width="100%"/></td>
  </tr>
</table>

<p align="center"><sub>GeLiFiSH running on four LiDARs from <a href="https://sites.google.com/view/heliprdataset">HeLiPR</a>.
<b>Purple</b>: ground. <b>Red</b>: moving objects. Keypoints are colored by the structure shape assigned by
<a href="https://github.com/LTU-RAI/InLiER">InLiER</a>'s detector.</sub></p>

## 📰 Latest News

- **[2026-12-08]** 🏷️ **v1.0.1** — `gelifish.run` takes any folder of `.bin` scans, with poses from a file (`--poses`: `.npy`, KITTI or TUM rows), HeLiPR poses get the pitch sign each GT version needs, and the live viewer is updated. See [Run](#️-run) and [Data](docs/data.md).
- **[2026-12-07]** 🎉 The code is **live**: v1.0.0 is released with the C++ core, Python bindings, ROS 2 node and evaluation scripts.
- **[2026-12-07]** 🏷️ Tag [`iv27`](https://github.com/LTU-RAI/GeLiFiSH/tree/iv27) reproduces the paper results.
- **[2026-11-14]** 📤 The paper is **submitted**, and the preprint is on [arXiv](https://arxiv.org/abs/2611.30402).

## 🚀 Quickstart

Python ≥ 3.10, a C++17 compiler, CMake ≥ 3.21 and Eigen (`sudo apt install build-essential cmake libeigen3-dev`): the core compiles during `pip install`.

```bash
git clone https://github.com/LTU-RAI/GeLiFiSH.git
cd GeLiFiSH
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 cmake ninja
pip install --no-build-isolation -e "./python[viz]"      # viz: the live viewer, optional

python3 -c "import gelifish; print(gelifish.__version__)"
# v1.0.2
```

Full details, extras and the C++ setup are in [Installation](docs/installation.md).

### As a library

```python
import gelifish as gf
from gelifish import config

est = gf.Gelifish(config.load())          # config/gelifish.yaml
for points, T_ws, stamp in stream:        # sensor-frame (N, 3+), 4x4 sensor -> world
    report = est.update(gf.Scan(points=points, T_ws=T_ws, stamp=stamp))
    ground = est.ground_labels()          # GS, per point of est.scan
    moving = est.moving_labels()          # MOS online, same points
kp = est.keypoints_world()                # persistent: p, Sigma_pos, Sigma_support, Sigma_shape, logodds, ...
```

## 🕹️ Run

```bash
. .venv/bin/activate                          # the venv from the Quickstart
python -m gelifish.run --seq <folder of .bin scans> --poses <poses file> [--frames A-B] [--viz]
python -m gelifish.run --seq <HeLiMOS>/Deskewed_LiDAR/Ouster --frames 3990-4500 [--set mos.grow=false] [--viz]
```

Runs headless, with a live table in the terminal; `--viz` also opens the live viewer. `--seq` is any folder of
`.bin` scans (float32 x y z i), with its poses in `--poses`: a `.npy` of `(n, 4, 4)` or text rows of 12 (KITTI
3x4), one per scan, or text rows of 8 (TUM `t x y z qx qy qz qw`), nearest in time. A dataset's sequence
(SemanticKITTI layout, HeLiPR session) runs on its ground truth unless `--poses` gives others.

## 📚 Documentation

| guide | what's in it |
|---|---|
| [Installation](docs/installation.md) | prerequisites, extras, building the core, the C++ target, use as a submodule |
| [Library API](docs/library.md) | the Python and C++ interfaces, delayed labels, each block on its own |
| [Data](docs/data.md) | what a scan needs, how to bring your own, and the supported datasets (SemanticKITTI, HeLiMOS, HeLiPR) |
| [ROS 2](ros/README.md) | the `gelifish_ros` node, launch, parameters, RViz |
| [Evaluation](eval/README.md) | reproduce the paper's experiments: GS and MOS, keypoint repeatability and registration, runtime |

## 🙏 Acknowledgements

Built on [**InLiER**](https://github.com/LTU-RAI/InLiER)'s keypoint detector. Evaluated on
[**SemanticKITTI**](https://semantic-kitti.org), [**HeLiMOS**](https://sites.google.com/view/helimos) and
[**HeLiPR**](https://sites.google.com/view/heliprdataset). The live viewer uses
[**Iridescence**](https://github.com/koide3/iridescence).

## 📝 Citation

If you find **GeLiFiSH** useful in your research, please consider citing:

```bibtex
@article{stathoulopoulos2026gelifish,
  author={Stathoulopoulos, Nikolaos and Nikolakopoulos, George},
  title={{GeLiFiSH: Recursive LiDAR Keypoint Estimation with Ground and Moving Object Segmentation}},
  journal={arXiv preprint arXiv:2611.30402},
  year={2026}
}
```

or the keypoint detector it builds on, **InLiER**:

```bibtex
@article{stathoulopoulos2026inlier,
  author={Stathoulopoulos, Nikolaos and Nikolakopoulos, George},
  journal={IEEE Robotics and Automation Letters},
  title={{InLiER: Learning-Free Heterogeneous LiDAR Place Recognition via Intermediate Mixed-Radix Structural Keypoint Tokenization}},
  year={2026},
  volume={11},
  number={10},
  pages={11275-11282},
  doi={10.1109/LRA.2026.3723737}
}
```

## 📬 Contact

Questions or issues: [niksta@ltu.se](mailto:niksta@ltu.se) or open an issue
[here](https://github.com/LTU-RAI/GeLiFiSH/issues).
