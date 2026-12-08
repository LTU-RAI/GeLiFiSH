# Data

## Your own data

GeLiFiSH needs, per scan, the points in the sensor frame and the pose `T_ws` (sensor → a gravity-aligned world, z up),
and optionally a time stamp. Where they come from is up to you; there are three ways in.

- **From code.** Hand each scan to the [library](library.md): `est.update(gf.Scan(points=..., T_ws=..., stamp=...))`. This
  is the way to use GeLiFiSH inside your own pipeline, or on a format not listed here.
- **From a ROS 2 stream.** The node takes a PointCloud2 topic and gets the pose from TF: see [ros/README.md](../ros/README.md).
- **From a folder of scans.** `python -m gelifish.run --seq <folder>` reads any folder in the SemanticKITTI layout, so
  your own recordings run with no code if you lay them out like this:

  ```
  <seq>/velodyne/000000.bin      float32 x y z i per point, one file per scan, numbered from 0
  <seq>/poses.txt                one line per scan: 12 numbers, a row-major 3x4 sensor -> world pose
  <seq>/times.txt                optional, one time stamp in seconds per scan (default: 10 Hz)
  <seq>/calib.txt                optional, `Tr:` + 12 numbers; leave it out if the poses are already of the LiDAR
  <seq>/labels/000000.label      optional, uint32 per point, the semantic id in the low 16 bits (only to score)
  ```

  Without a `calib.txt` the poses are taken as they are. With one, they are taken in the camera frame and converted
  (see below). Returns nearer than 0.5 m (no-returns) are dropped when reading.

## Supported datasets

`gelifish.io.Sequence(<folder>)` reads these as they are distributed, with no conversion:

| dataset | folder | read from it |
|---|---|---|
| SemanticKITTI | `<root>/sequences/<seq>` | `velodyne/NNNNNN.bin` (float32 x y z i), `labels/NNNNNN.label` (uint32, semantic id in the low 16 bits; optional), `poses.txt` (3x4 per scan, camera frame), `calib.txt` (`Tr`, velodyne -> camera), `times.txt` (optional) |
| HeLiMOS | one sensor folder (`Ouster`, `Aeva`, `Avia`, `Velodyne`) | the same layout with an identity `Tr`. Only some scans have labels, in chunks, and `{train,val,test}.txt` beside the sensor folders lists them |
| HeLiPR | `<root>/<Seq>/Deskewed_LiDAR/<Sensor>` | `<t_ns>.bin` (float32 x y z i); poses from `<root>/<Seq>/LiDAR_GT/<Sensor>_gt.txt` (`t_ns x y z qx qy qz qw`, local frame), nearest in time |
| HeLiPR raw | `<root>/<Seq>/LiDAR/<Sensor>` | the sensors' own records (`gelifish.io.HELIPR_RAW`), same poses |

KITTI poses go through `inv(Tr) P Tr` into the LiDAR frame. The 2023 HeLiPR GT files (Town1, Town2) run
their pitch opposite to their own scans; later ones (Town3, Roundabout, the v2 GT) do not. So HeLiPR
rotations have their pitch negated unless FAST-LIO's poses beside the session
(`<root>/<Seq>/fast_lio/<Sensor>_poses.npy`) show the file's pitch already runs with the scans
(`gelifish.io.pitch_runs_opposite`); without them, it is negated. A HeLiPR session without a GT file, or
any other folder of `.bin` scans, has no poses (`Sequence.has_gt` is False): give them from a file
(`gelifish.run --poses`, `gelifish.io.read_pose_file`). Returns nearer than 0.5 m (no-returns) are dropped.

