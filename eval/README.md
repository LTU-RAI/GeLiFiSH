# Evaluation

The paper's experiments with GeLiFiSH:

- **GS**: ground segmentation on SemanticKITTI (precision, recall, F1) and cross-sensor consistency on HeLiMOS
  (IoU, agreement), with the ablation of the plane prior and the ground patches;
- **MOS**: moving object segmentation on SemanticKITTI and HeLiMOS (moving-class IoU, precision, recall), online
  and delayed;
- **KP**: keypoint repeatability across sessions and sensors on HeLiPR (chance-corrected kappa), and keypoint-only
  registration of the same pairs (success rate, RTE, RRE);
- **runtime**: the steady-state time per scan of the whole pipeline, per lane and sensor.

Each experiment is a runner with a config (`eval/<experiment>/config.yaml`) that states its protocol in comments.

## Setup

Install the package as in the [main README](../README.md#install); it brings everything the runners need.

The datasets are read as distributed (layouts: the main README's Data section), from three environment variables:

| variable | points to | used by |
|---|---|---|
| `GELIFISH_SEMANTICKITTI` | SemanticKITTI's `sequences` folder (00-10 with labels) | GS, MOS |
| `GELIFISH_HELIMOS` | HeLiMOS: the sensor folders (`Aeva`, `Avia`, `Ouster`, `Velodyne`) and `{train,val,test}.txt` | GS, MOS |
| `GELIFISH_HELIPR` | HeLiPR's root: `<Seq>/Deskewed_LiDAR/<Sensor>` and `<Seq>/LiDAR_GT/global_<Sensor>_gt.txt` for Roundabout01/03, Town01/03, Bridge02/03 | KP, runtime |

Expected layout of each dataset (a path below is relative to its variable; `NNNNNN` is the zero-padded scan index, `<t_ns>` the scan's nanosecond timestamp):

```
$GELIFISH_SEMANTICKITTI/            # the `sequences` folder
└── 00 ... 10/
    ├── velodyne/NNNNNN.bin         # float32 x y z intensity
    ├── labels/NNNNNN.label         # uint32, semantic id in the low 16 bits
    ├── poses.txt                   # one 3x4 row-major pose per scan, camera frame
    └── calib.txt                   # line `Tr: ...` (velodyne -> camera)

$GELIFISH_HELIMOS/
├── Aeva/  Avia/  Ouster/  Velodyne/    # one KITTI-style sequence per sensor
│   ├── velodyne/NNNNNN.bin
│   ├── labels/NNNNNN.label         # only some scans (chunks); the rest are unlabelled
│   ├── poses.txt
│   └── calib.txt                   # optional: Tr defaults to identity
├── train.txt  val.txt  test.txt    # scan indices of each split (MOS reads the split set in its config)

$GELIFISH_HELIPR/
└── <Seq>/                          # Roundabout01, Roundabout03, Town01, Town03, Bridge02, Bridge03
    ├── Deskewed_LiDAR/<Sensor>/<t_ns>.bin   # float32 x y z intensity
    └── LiDAR_GT/global_<Sensor>_gt.txt      # rows: t_ns x y z qx qy qz qw (sensor -> world)
```

`<Sensor>` is `Ouster`, `Aeva`, `Avia` or `Velodyne`. Scan files are ordered by index (SemanticKITTI, HeLiMOS) or by timestamp (HeLiPR); each KITTI-style `poses.txt` has one row per scan, so the row count must equal the number of `.bin` files. HeLiPR poses are matched to scans by nearest timestamp.

KP and the runtime read HeLiPR's `global_<Sensor>_gt.txt` poses as distributed (no pitch correction), as in the paper.

## Run

From the repository root:

| experiment | command | writes |
|---|---|---|
| GS | `python eval/gs/run.py --out eval/out/gs/results.json` | P, R, F1 per SemanticKITTI sequence; IoU, agreement per HeLiMOS sensor; ms per scan |
| MOS | `python eval/mos/run.py --out eval/out/mos/results.json` | moving IoU, P, R per sequence / sensor, online and delayed; ms per scan |
| KP | `python eval/kp/run.py --out eval/out/kp/results.json` | kappa (with r, r0 and a bootstrap interval) per later-session sensor and pair group; ms per window |
| registration | `python eval/kp/register.py --work eval/out/kp_work/<setup> --out eval/out/kp/register.json` | success, RTE, RRE per later-session sensor and distance band |
| runtime | `python eval/timing/steady.py --out eval/out/timing.json` | ms per scan per lane (preprocess, ground, mos, keypoints) and for the delayed labels, per sensor |

Each runner prints its results; GS, MOS and KP also write their tables as `<out>.md` beside the JSON. `<setup>` is
the hash of KP's protocol, printed by `run.py`. `eval/out/` is ignored by git.

Short runs: `--stop N` (GS, MOS: the scans below N), `--routes Roundabout01` and `--keyframes K` (KP: one route,
K keyframes; a different `--keyframes` gives a different `<setup>`), `--routes` / `--sensors` / `--timed` (runtime).
KP's `methods.gelifish.set` takes GeLiFiSH config overrides (`{SECTION.KEY: value}`) on top of the defaults.

## Cores

The runtimes are only comparable on an otherwise idle machine, one thread per process:

- **GS** and the **runtime** run in the calling process: pin it, `taskset -c 2 python eval/gs/run.py ...`.
- **MOS** runs one job (method, dataset, sequence) at a time, pinned to the first CPU of `run.cores`.
- **KP** splits each chunk's windows over `run.cores`, one driver process per CPU. Give it one CPU per physical core,
  all of one kind (e.g. `"0,2,4"` where 0-1, 2-3, 4-5 are hyperthread siblings). Its window staging runs
  `run.stage_workers` processes and keeps a chunk's windows in `run.stage_dir` (`/dev/shm` by default, up to ~15 GB).

`run.cores: all` uses every CPU the process may run on; list CPUs (`"0-5,10-31"`) to leave some out.
`run.cores` pins only the workers. To keep the runner process itself off the left-out CPUs too, start it under
`taskset` with the same list, e.g. `taskset -c 0-5,10-31 python eval/kp/run.py ...`; the workers inherit it.
