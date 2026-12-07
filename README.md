<div align="center">

# Recursive LiDAR Keypoint Estimation with Ground and Moving Object Segmentation

[![arXiv](https://img.shields.io/badge/Arxiv-2611.30402-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2611.30402)

![Python](https://img.shields.io/badge/Python-00599C?logo=python&logoColor=ffdd54)
![C++](https://img.shields.io/badge/C++-00599C?logo=cplusplus&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)

[**Nikolaos Stathoulopoulos**](https://github.com/nstathou) · [**George Nikolakopoulos**](https://github.com/geonikolak)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gelifish_dark.gif">
    <img src="assets/gelifish_light.gif" alt="GeLiFiSH" width="412">
  </picture>
</p>

## 💡 Introduction

**GeLiFiSH** (**Ge**ometric **Li**DAR **Fi**ltering with **S**equential **H**ypothesis testing) is a LiDAR pipeline for heterogeneous sensors: pose-free **ground**
segmentation, **moving-point** labels and persistent **keypoint** estimation.

```
raw scan ─► preprocess ─► ground (GS) ─► mos (MOS) ─► keypoints (KP)
            crop +        plane +        free-space    rolling map, 
            voxelize      patches        cues, growth  tracks, log-odds test
```

- **preprocess** (`gelifish.preprocess`): crop (3-80 m horizontally, the car
  carrying the sensor and the returns too sparse to use), then one centroid per
  voxel size. Every block reads this one scan; per-point outputs are per point of it.
- **ground** (`gelifish.ground`, GS): each scan alone in its sensor frame, no map and
  no pose. A local plane near the sensor (prior: the previous scan's), ground
  patches grown from it on 1 m columns, and a point is ground within `delta` of its
  patch (else the plane) unless it is the foot of a wall. Needs only a roughly level
  sensor. A sanity gate in the pipeline re-seeds the plane when the sensor's height over it
  leaves `ground.h_nom` ± `ground.gate` (2 ± 3 m), holding the last good plane for up to
  `ground.hold_max` scans. Its plane, carried into the local frame by the scan's pose, is the ground
  reference of the two blocks below.
- **mos** (`gelifish.mos`, MOS): a point is a seed when enough of the last 30 scans (a
  ring of range images) saw past it, counting only the views it could have been seen
  in, or when its voxel, in a memory of free space kept per 0.25 m voxel around the
  sensor, was seen free. Seeds grow into whole objects over 8-connected BEV
  components of the scan's own points. Labels are **online** and **delayed** (a scan
  labelled `delay` scans late, voted by the scans after it too). No training, one
  setting for all sensors.
- **keypoints** (`gelifish.keypoints`, KP): InLiER's detector (height slices, BEV
  `max_z - min_z`, local maxima) over a rolling local map, estimating the keypoints
  themselves: hypothesized persistent tracks with novelty-gated evidence (hits and seen-through
  misses, a log-odds test), a position covariance (`Sigma_pos`, the standard error of the mean of the
  detections), the spread of the points behind the latest detection (`Sigma_support`) and a surface covariance
  (`Sigma_shape`). Points MOS calls moving stay out of the map (`keypoints.clean`), and
  a track the scan saw *past* is missed (`see_through`, reading MOS's ring).

## 📰 Latest News

- **[2026-11-14]** 📤 The paper is **submitted**, and the preprint is on [arXiv](https://arxiv.org/abs/2611.30402).

## 🚀 Quickstart

### Install

Python (the core is built with it):

```
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 cmake ninja
pip install --no-build-isolation -e "./python[viz]"      # viz: the live viewer, optional
```

The core needs numpy, scipy, pyyaml, tqdm (progress bars) and Eigen headers. OpenMP is used if found: the ring's votes,
the voxel memory and the keypoint shapes split over `OMP_NUM_THREADS`, and the results do not
depend on it. The `viz` extra adds pyridescence (it needs a display). `--no-build-isolation` matters: with isolation the build tree records
a throwaway `/tmp/pip-build-env` cmake, and the editable rebuild fails on every later import.
Editing `cpp/` or `python/pybind/` rebuilds on import.

C++ (header-only, CMake target `gelifish::gelifish`):

```cmake
add_subdirectory(third_party/GeLiFiSH/cpp/gelifish)      # a git submodule, or
find_package(gelifish REQUIRED)                          # after cmake --install of cpp/gelifish
target_link_libraries(my_target PRIVATE gelifish::gelifish)
```

As a submodule of another Python package: `pip install --no-build-isolation ./third_party/GeLiFiSH/python`,
or `gelifish @ git+<url>#subdirectory=python` in its dependencies.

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

The same in C++, where the work happens (`Gelifish` wraps it):

```cpp
#include "gelifish/pipeline/pipeline.hpp"

gelifish::Pipeline pipe;                                  // gelifish::Config{}: the defaults of config/gelifish.yaml
for (const auto& s : stream) {                            // points (n, c >= 3) row-major, sensor frame; T_ws 4x4 row-major
  gelifish::Report r = pipe.update(s.points.data(), s.n, s.c, s.T_ws, s.stamp);
  auto ground = pipe.ground_labels();                     // per point of pipe.scan()
  auto moving = pipe.moving_labels();
}
gelifish::Keypoints kp = pipe.keypoints_world();          // flat arrays: p (K, 3), Sigma_pos (K, 9), ...
```

`est.scan` is the preprocessed scan the labels are per point of
(`gf.voxelize(...)[1]` maps a cropped raw scan to its rows, to score against raw
labels). For delayed labels set `mos.delay` (e.g. `--set mos.delay=10`) and call
`est.moving_labels_delayed()` (None until that scan exists). The world frame must be
gravity-aligned (z up); poses are an input, not an estimate.

Each block runs on its own:

```python
gs = gf.GroundSegmenter()                 # pose-free
for points in scans:
    ground = gs(points)                   # per point of gs.preprocess(points)
```

`gf.MovingSegmenter` takes the aligned-local scan, the sensor position and GS's
`LocalPlane`; `gf.KeypointEstimator` the same plus the ring (`ms.ring`) for
`see_through`. `Pipeline` (`cpp/gelifish/include/gelifish/pipeline/pipeline.hpp`) is the one place they meet.

## ⚙️ Config

`config/gelifish.yaml`: one section per block (`preprocess`, `ground`, `mos`,
`keypoints`), each key a field of that block's config struct
(`cpp/gelifish/include/gelifish/config.hpp`, bound as `gelifish.<Block>Config`), every value the
default. Unknown keys fail at load. From the command line,
`--set SECTION.KEY=VALUE` (repeatable, value as YAML), via
`config.add_args` / `config.from_args`. The yaml is read in Python only; in C++ the structs' defaults are the
same values. Fields that cross lanes have one owner:
`ground.band` (the height under which a point is ground for MOS and the seen-through
test), `preprocess.min_range` / `max_range` / `voxel`, `ground.shear` (whether
downstream heights follow the plane's gradient).

The detector fields `keypoints.{N_h, z_min, z_max, cell_size, xy_max, window}` and
`ground.{ransac_iters, low_band, ransac_min_inliers}` are base InLiER's at base's
defaults; anything that builds InLiER descriptors from these keypoints must keep them
equal to its InLiER config. Lengths tied to a lattice are in its units:
`keypoints.gate_cells` in cells, `keypoints.shape_radius` in buffer voxels (a ball over
the buffer; 3 x 0.5 m is base InLiER's 1.5 m).

## 🗃️ Data

The pipeline takes, per scan, the points in the sensor frame, the pose `T_ws` (sensor -> a
gravity-aligned world, z up) and a stamp. These can come from any source. A ROS 2 node is planned for
streams. Offline, `gelifish.io.Sequence(<folder>)` reads the datasets as they are distributed, with no
conversion:

| dataset | folder | read from it |
|---|---|---|
| SemanticKITTI | `<root>/sequences/<seq>` | `velodyne/NNNNNN.bin` (float32 x y z i), `labels/NNNNNN.label` (uint32, semantic id in the low 16 bits; optional), `poses.txt` (3x4 per scan, camera frame), `calib.txt` (`Tr`, velodyne -> camera), `times.txt` (optional) |
| HeLiMOS | one sensor folder (`Ouster`, `Aeva`, `Avia`, `Velodyne`) | the same layout with an identity `Tr`. Only some scans have labels, in chunks, and `{train,val,test}.txt` beside the sensor folders lists them |
| HeLiPR | `<root>/<Seq>/Deskewed_LiDAR/<Sensor>` | `<t_ns>.bin` (float32 x y z i); poses from `<root>/<Seq>/LiDAR_GT/<Sensor>_gt.txt` (`t_ns x y z qx qy qz qw`, local frame), nearest in time |
| HeLiPR raw | `<root>/<Seq>/LiDAR/<Sensor>` | the sensors' own records (`gelifish.io.HELIPR_RAW`), same poses |

KITTI poses go through `inv(Tr) P Tr` into the LiDAR frame. HeLiPR rotations have their pitch negated
(`read_helipr_gt`: the files' pitch runs opposite to their own scans). A HeLiPR session without a GT file
gets identity poses (`Sequence.has_gt` is False). Returns nearer than 0.5 m (no-returns) are dropped.

## 🕹️ Run and view

```
python -m gelifish.run --seq <HeLiMOS>/Deskewed_LiDAR/Ouster --frames 3990-4500 [--set mos.grow=false] [--viz]
```

Any SemanticKITTI-layout sequence, or a raw HeLiPR `<Seq>/Deskewed_LiDAR/<Sensor>` (scans in place,
poses from `LiDAR_GT/<Sensor>_gt.txt`, the local frame) (`gelifish.io.Sequence`). It starts with the
GeLiFiSH banner: the version, then the configuration's starred (⭐) fields as in use (`gelifish._core.banner`,
also printed by the ROS node). Headless by default: on a terminal, a live table redrawn in place (the progress, then one row per recent scan: points, ground
and moving counts, keypoint counters, the time per lane; as many rows and columns as the window holds).
Piped or redirected, the pipeline's summary line (`Gelifish.summary()`) every `--log-every` scans (10; 0 =
never) instead. Both end with the mean time per scan. The table's first draw scrolls the banner into the
terminal's scrollback; the table itself has a one-line title.

`--viz` (or `python -m gelifish.viz`, the same options) also draws it in the live viewer. The scan is coloured by
the GS / MOS labels (toggles in the panel), tracks by shape class and state, with ellipsoids of the
support (`Sigma_support`, the spread of the points behind the latest detection). The panel also has point
sizes (keypoints, scan, buffer) and colour modes (keypoints: shape / height / evidence / flat; scan and
buffer: grey / viridis / turbo / flat). Its settings are saved on exit to
`~/.config/gelifish/viz.json` (`$XDG_CONFIG_HOME`) and restored on the next run; `--sigma` overrides the
saved one.

## 🤖 ROS 2

`ros/` is a ROS 2 (Jazzy) package, `gelifish_ros`: a node that runs the pipeline on a PointCloud2 stream posed by
TF (a deskewed cloud preferred, e.g. FAST-LIO's), publishing the labelled scan and the keypoints with their ellipsoids (this
scan's and the whole map).
Build it with colcon from the workspace; see [ros/README.md](ros/README.md).

## 📊 Evaluation

`eval/` runs the paper's experiments: GS and MOS on SemanticKITTI and HeLiMOS, keypoint repeatability and
registration on HeLiPR, and the runtime per scan. How to run them: [eval/README.md](eval/README.md).

## 🗂️ Layout

| path | what |
|---|---|
| `config/gelifish.yaml` | the defaults, one section per lane |
| `cpp/gelifish/include/gelifish/config.hpp` | every lane's config struct: fields, defaults, validation |
| `cpp/gelifish/include/gelifish/preprocess/` | crop + voxelization |
| `cpp/gelifish/include/gelifish/pipeline/` | `Pipeline`: the lanes chained per scan, frames, origin, sanity gate, lane timing |
| `cpp/gelifish/include/gelifish/common/` | voxel packing, lattice, range-image bin (shared) |
| `cpp/gelifish/include/gelifish/ground/` | GS segmenter, RANSAC seed plane |
| `cpp/gelifish/include/gelifish/mos/` | range-image ring, voxel memory, region growing, the segmenter (seeds, online and delayed labels) |
| `cpp/gelifish/include/gelifish/keypoints/` | map, detector, tracks, per-scan window (ROI, cell table), the per-scan update, `Sigma_pos`, keypoints |
| `python/pybind/` | one pybind11 module (`gelifish._core`): the config structs, preprocessing, a binding file per lane, the pipeline |
| `python/gelifish/preprocess.py` | `keep`, `crop`, `voxelize`, `preprocess` (wrappers) |
| `python/gelifish/ground.py` | `GroundSegmenter`, `LocalPlane` |
| `python/gelifish/mos.py` | `MovingSegmenter` (wrapper), `grow_moving` |
| `python/gelifish/keypoints.py` | `KeypointEstimator` (wrapper), `Keypoints`, `KeypointReport`, `KeypointState` |
| `python/gelifish/pipeline.py` | `Scan`, `Report`, `Gelifish` (wrapper of `Pipeline`, the lanes as views), `ground_patch_world` |
| `python/gelifish/config.py` | yaml <-> `Config`, `--config` / `--set` |
| `python/gelifish/io.py` | SemanticKITTI-layout and HeLiPR reader |
| `python/gelifish/run.py` | runner over a sequence: headless log, or `--viz` |
| `python/gelifish/table.py` | the live terminal table of `run.py` |
| `python/gelifish/viz.py` | live viewer |
| `ros/` | the ROS 2 package `gelifish_ros`: node, launch, parameters, RViz config |
| `eval/` | the paper's experiments: a runner and config per experiment (`gs/`, `mos/`, `kp/`, `timing/`) |

## 📚 Documentation

| guide | what's in it |
|---|---|
| [ROS 2](ros/README.md) | the `gelifish_ros` node, launch, parameters, RViz |
| [Evaluation](eval/README.md) | reproduce the paper's experiments |
| [Configuration](config/gelifish.yaml) | every default, one section per lane |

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
  title={{Recursive LiDAR Keypoint Estimation with Ground and Moving Object Segmentation}},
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
