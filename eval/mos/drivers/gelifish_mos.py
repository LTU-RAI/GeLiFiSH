"""GeLiFiSH MOS (learning-free, CPU, GT poses): masks for the scored scans.

    python drivers/gelifish_mos.py JOB.json

Runs ``gelifish.Gelifish`` with its defaults (the keypoint lane off: the runtime is the ground and
moving lanes') once per range of the job, on the preprocessed scans (``data.preprocess``) with
the sequence's GT poses.  Variants:

  online   the scan's labels when it arrives (the 30 scans before it vote)
  delayed  the scan's labels 10 scans late, the 10 scans after it vote too; the last scans of a
           range take the future they have

Every scan of a range is labelled by the variants asked for, warm-up included, and all of it is
timed: the variants share one runtime.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import Sequence, preprocess, save_mask  

DELAY = 10


def main(job):
    import gelifish as gf
    seq, out, pre = Sequence(job["seq"]), Path(job["out"]), job["pre"]
    scored, want = set(job["scored"]), set(job["variants"])
    cfg = gf.Config()
    cfg.preprocess.min_range, cfg.preprocess.max_range = pre["min_range"], pre["max_range"]
    if pre["voxel"] > 0:
        cfg.preprocess.voxel = pre["voxel"]
    cfg.mos.delay = DELAY if "delayed" in want else 0
    cfg.keypoints.enabled = False
    poses = seq.poses()
    for v in want:
        (out / v).mkdir(parents=True, exist_ok=True)

    def save(variant, k, mask):
        if k in scored:
            save_mask(out / variant / f"{k:06d}.npz", mask)

    seconds = scans = 0
    for lo, hi in job["ranges"]:
        est = gf.Gelifish(cfg)
        for k in range(lo, hi):
            _, _, C, _ = preprocess(*seq.scan(k, labels=False), **pre)
            T = np.eye(4)
            T[:3] = poses[k]
            (out / "progress").write_text(str(k))
            t0 = time.perf_counter()
            est.update(gf.Scan(points=C[:, :3], T_ws=T, stamp=float(k), preprocessed=True))
            online = est.moving_labels() if "online" in want else None
            late = est.moving_labels_delayed() if "delayed" in want else None
            seconds += time.perf_counter() - t0
            if online is not None:
                save("online", k, online)
            if late is not None:
                save("delayed", k - DELAY, late)
        if "delayed" in want:                      # the last scans: the future there is
            for lag in range(DELAY - 1, -1, -1):
                t0 = time.perf_counter()
                late = est.moving_labels_delayed(lag)
                seconds += time.perf_counter() - t0
                if late is not None:
                    save("delayed", hi - 1 - lag, late)
        scans += hi - lo
    (out / "timing.json").write_text(json.dumps({"seconds": seconds, "scans": scans}))


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
