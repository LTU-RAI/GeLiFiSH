# gelifish_ros

ROS 2 (Jazzy) node of GeLiFiSH: per LiDAR scan, ground labels, moving-object labels and the persistent keypoints,
from the C++ `gelifish::Pipeline` (the same code the Python package and `eval/` run).

## Build

The repository goes in a workspace's `src/` as it is: colcon finds only this package in it (`cpp/` and `python/`
carry `COLCON_IGNORE`), and the header-only core comes in from the same checkout (`add_subdirectory(../cpp/gelifish)`).
On a new machine with ROS 2 Jazzy:

    mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src && git clone <repository url> GeLiFiSH
    cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
    rosdep install --from-paths src/GeLiFiSH/ros --ignore-src -y      # rclcpp, tf2_ros, ..., Eigen
    colcon build --packages-select gelifish_ros
    source install/setup.bash

Build without a Python virtual environment active: ament needs the system Python (`catkin_pkg`). CMake 3.21 or newer.
The Python package (`pip install ./python`, the main README) is separate and not needed by the node.

## Run

    ros2 launch gelifish_ros gelifish.launch.py cloud_topic:=<points> world_frame:=<frame> [rviz:=true] [use_sim_time:=true]

or set `cloud_topic` / `world_frame` in a copy of `config/gelifish.yaml` and pass it as `params_file:=...`.

- **Input** (`cloud_topic`): a PointCloud2 in the sensor's frame, any layout with float32 or float64 `x y z`. A
  **deskewed** cloud is preferred: GeLiFiSH takes each scan as one rigid snapshot. For example FAST-LIO's
  `/cloud_registered_body` (frame `body`) with `world_frame:=camera_init`, or GLIM's deskewed points.
- **Pose**: TF, `world_frame` <- the cloud's frame at the cloud's stamp, waiting up to `tf_timeout`; without it the
  scan is skipped. `world_frame` must be gravity-aligned (z up), as a LIO's odometry frame is.
- **QoS**: best effort by default, as sensor drivers publish. For a bag or another reliable publisher set
  `input_reliable: true`, or large clouds may be dropped.
- **Bags**: play with `--clock` and launch with `use_sim_time:=true`. A bag that restarts (time going back) starts
  the pipeline over.

## Topics

| topic | type | frame | content |
|---|---|---|---|
| `~/scan` | PointCloud2 | the cloud's | the preprocessed scan (one centroid per `preprocess.voxel` voxel): `x y z`, `ground`, `moving` (uint8; online labels) |
| `~/ground`, `~/moving` | PointCloud2 | the cloud's | those points alone (`publish_ground_cloud`, `publish_moving_cloud`) |
| `~/keypoints` | PointCloud2 | `world_frame` | the persistent keypoints observed in this scan: `x y z`, `id`, `logodds`, `n_novel`, `shape_ok`, and `pos_*`, `shape_*`, `support_*` (the upper triangles xx xy xz yy yz zz of `Sigma_pos`, `Sigma_shape`, `Sigma_support`) |
| `~/keypoints_global` | PointCloud2 | `world_frame` | every persistent keypoint so far (the map), same fields |
| `~/markers`, `~/markers_global` | MarkerArray | `world_frame` | the ellipsoids of those keypoints (`marker_covariance` at `marker_sigma`), coloured by shape class: linear cyan, planar green, scatter orange |
| `~/stats` | diagnostic_msgs/DiagnosticStatus | - | per scan: `scan`, `points`, `voxels`, `ground`, `moving`, `detected`, `matched`, `tracks`, `persistent` (counts) and `ms`, `preprocess_ms`, `ground_ms`, `mos_ms`, `keypoints_ms`, as key/value strings |

The labels are per point of the preprocessed scan, not of the input cloud. A topic nobody subscribes to is not built.

## Monitor

    ros2 run gelifish_ros monitor [--topic /gelifish/stats]

draws a live table of `~/stats` in its own terminal, redrawn in place: the scan rate, elapsed time and mean time
per scan, then one row per recent scan (as many as the window is tall; the least important columns go when it is
narrow). It is the same table as `python -m gelifish.run` (`python/gelifish/table.py`, installed beside it).

## Log

Every `log_period` seconds the node logs the scan rate, the mean time per scan and the skipped scans since the last
line, then the last scan's summary:

    <rate> Hz, mean <ms> ms, <n> skipped | scan <k> | <n> points, <n> voxels | ground <n> | moving <n> |
    keypoints <n> detected, <n> matched, <n> tracks, <n> persistent | <ms> ms (preprocess <ms>, ground <ms>, mos <ms>, keypoints <ms>)

(one line in the log). `moving` is left out with `mos.enabled: false`, the keypoint counts with `keypoints.enabled: false`.

## Parameters

`config/gelifish.yaml`: the node's parameters, then every field of the pipeline as `section.key`
(`ground.gate`, `mos.delay`, `keypoints.shape_radius`, ...) at its default, the values of the repository's
`config/gelifish.yaml` (see there for what each means). Optional fields take a negative value for unset (derived).
They are read once at startup; an invalid value stops the node with the reason.
