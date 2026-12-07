# Library API

GeLiFiSH is a library first: you feed it scans with their poses, one at a time, and read labels and keypoints back after
each one. The same pipeline is available from Python (`gelifish.Gelifish`) and C++ (`gelifish::Pipeline`); the Python
class wraps the C++ one, so both give the same results.

## What goes in

Per scan:

| input | what | notes |
|---|---|---|
| `points` | `(N, 3+)` array, **sensor frame** | x y z first; extra columns (intensity) are ignored |
| `T_ws` | `(4, 4)` sensor → world | the pose comes from your odometry; GeLiFiSH does not estimate it |
| `stamp` | seconds, optional | recorded on each keypoint it observes; the scan index stands in if omitted |

The world frame has to be gravity-aligned (z up). Nothing else is assumed about it, and no sensor height is needed.
The pose quality bounds the quality of the keypoint map; the ground block does not use it at all.

## Python

```python
import gelifish as gf
from gelifish import config

est = gf.Gelifish(config.load())          # config/gelifish.yaml; gf.Gelifish() uses the built-in defaults
for points, T_ws, stamp in stream:
    report = est.update(gf.Scan(points=points, T_ws=T_ws, stamp=stamp))
    ground = est.ground_labels()          # bool, one per point of est.scan
    moving = est.moving_labels()          # bool, same points
kp = est.keypoints_world()                # the persistent keypoints so far
```

### What comes out

Everything refers to the scan `update` saw last.

| call | returns |
|---|---|
| `est.scan` | the preprocessed scan, `(V, 3)` in the sensor frame: cropped, one centroid per voxel. **Every per-point output is per point of this array**, not of your raw scan |
| `est.ground_labels()` | `(V,)` bool, True for ground (`delta` overrides `ground.delta`) |
| `est.ground_heights()` | `(V,)` height of each point over the ground estimate, what the labels threshold |
| `est.moving_labels()` | `(V,)` bool, True for moving points (online) |
| `est.moving_labels_delayed()` | the same for an earlier scan, voted by the scans after it; see below |
| `est.keypoints_world()` | a `Keypoints` object in the world frame |
| `est.summary()` | one log line: counts and times |
| `report` | `update`'s diagnostics: point counts, time per block (`report.lanes`), keypoint counters (`report.keypoints`) |

To score the labels against labels of your raw scan, `gf.voxelize(...)[1]` maps a cropped raw scan to the rows of `est.scan`.
If you have preprocessed the points yourself, pass `gf.Scan(..., preprocessed=True)` and they are used as they are.

### Keypoints

`est.keypoints_world()` returns the persistent tracks as arrays, one row per keypoint:

| field | what |
|---|---|
| `p` `(K, 3)` | position: the mean of the detections |
| `Sigma_pos` `(K, 3, 3)` | how well `p` is known: the standard error of that mean |
| `Sigma_support` `(K, 3, 3)` | the spread of the points behind the latest detection |
| `Sigma_shape` `(K, 3, 3)`, `shape_ok` | the surface scatter around it, and whether the neighbourhood was good enough to trust it |
| `logodds`, `n_novel`, `n_miss` | the evidence: log-odds of existence, the detections that counted for it, the seen-through misses that counted against it |
| `ids` | a track id that stays the same for as long as the keypoint lives |
| `t_ref`, `last_scan` | the mean stamp of its detections, and the last scan that matched it |
| `T_ground` | `(4, 4)` world → a frame with the local ground at z = 0 |

`est.keypoints_world(persistent_only=False)` also returns the candidates that have not yet earned their place.
`since=k` leaves out the tracks that ended before scan `k`, for a per-scan view.

### Delayed labels

The online labels use only what has been seen so far. If you can wait a few scans, set `mos.delay` (for example
`--set mos.delay=10`, or `config.load(overrides={"mos.delay": 10})`) and ask for `est.moving_labels_delayed()`: the labels
of the scan `delay` updates back, voted by the scans after it too. It returns `None` until that scan exists.

## C++

The work happens here, and `Gelifish` wraps it. Link `gelifish::gelifish` ([Installation](installation.md#c)), then:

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

The calls and their outputs match the Python ones above, with arrays flattened row-major (a `(K, 3, 3)` covariance is
`K * 9` numbers). To change the configuration, fill in a `gelifish::Config` and pass it to the `Pipeline`; the constructor
validates it and throws on a bad value.

## Each block on its own

The three blocks are also classes of their own, for when you need only one (or want to feed one a different input).

```python
gs = gf.GroundSegmenter()                 # pose-free
for points in scans:
    ground = gs(points)                   # per point of gs.preprocess(points)
```

`gf.MovingSegmenter` takes the scan in the aligned-local frame (the world frame minus the first sensor position),
the sensor position and the ground's `LocalPlane`; `gf.KeypointEstimator` takes the same, plus the ring of range images
(`ms.ring`) for the seen-through test. `Pipeline` (`cpp/gelifish/include/gelifish/pipeline/pipeline.hpp`) is the one
place where they meet, and the best reference for how they are wired.
