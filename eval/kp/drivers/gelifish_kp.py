"""GeLiFiSH KP: the window's scans fed one by one to the recursive estimator; its persistent keypoints after the last.

    python drivers/gelifish_kp.py JOB.json

The stage holds merged windows only, so this reads the window's scans itself (``data.Stream`` from ``job["data"]``:
the same scans, preprocessing and GT poses the window is built from) and gives them, oldest first, to a fresh
``gelifish.Gelifish`` per window (GS, MOS, KP; the package defaults with the job's preprocessing, then ``opts.set``,
e.g. ``{"ground.gate": 0}``).  Output: the persistent tracks after the window's last scan, in the keyframe's frame,
as ``x y z logodds state n_novel Sigma_pos Sigma_support n_flicker n_miss``, the covariances as their upper triangle
(xx xy xz yy yz zz); score = the log-odds.  ``<out>/config.json``:
the configuration it ran with (every field, after the overrides) and the package.  ``<out>/timing.json``: the time of
each window's updates and readout (reading and preprocessing the scans excluded, as the stage's are).
``<out>/lanes.json``: that time split by the pipeline's lanes (``Report.lanes``), the readout counted as keypoints.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import gelifish
from gelifish import Gelifish, Scan, config
from gelifish.keypoints import KeypointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import Stream, n_scans  # noqa: E402

UPPER = np.triu_indices(3)
LANES = ("preprocess", "ground", "mos", "keypoints")


def estimate(st, k, d, cfg):
    """``(rows, seconds, lanes)`` of the window of scan ``k`` of stream ``st`` (``d``: the job's ``data``): the
    persistent tracks in the keyframe's frame, as the module docstring's columns; ``lanes``: the seconds by lane,
    adding up to ``seconds``."""
    steps = st.steps(int(k), n_scans(d["window"], st.sensor), d["window"]["min_step"])
    scans = [st.read(j, d["preprocess"]) for j in steps]
    est = Gelifish(cfg)
    lanes = dict.fromkeys(LANES, 0.0)
    t0 = time.perf_counter()
    for j, P in zip(steps, scans):
        r = est.update(Scan(points=P, T_ws=st.poses[j], preprocessed=True))
        for lane in LANES:
            lanes[lane] += r.lanes[lane]
    s = est.keypoints.track_arrays()
    keep = s["state"] == int(KeypointState.PERSISTENT)
    p = est.to_world(s["mu"][keep])
    dt = time.perf_counter() - t0
    lanes["keypoints"] += dt - sum(lanes.values())
    T = np.linalg.inv(st.poses[int(k)])
    R = T[:3, :3]
    cov = lambda S: (R @ S @ R.T)[:, UPPER[0], UPPER[1]].reshape(-1, 6)
    return np.c_[p @ R.T + T[:3, 3], s["logodds"][keep], s["state"][keep], s["n_novel"][keep], cov(s["Sigma_pos"][keep]),
                 cov(s["Sigma_support"][keep]), s["n_flicker"][keep], s["n_miss"][keep]], dt, lanes


def main(job):
    out, d, timing, lanes, streams = Path(job["out"]), job["data"], {}, {}, {}
    out.mkdir(parents=True, exist_ok=True)
    sets = job.get("opts", {}).get("set") or {}
    cfg = config.load(overrides={**{f"preprocess.{k}": v for k, v in d["preprocess"].items()}, **sets})
    (out / "config.json").write_text(json.dumps({"config": asdict(cfg), "gelifish": gelifish.__version__,
                                                 "path": gelifish.__file__}, indent=1))
    for w in job["windows"]:
        seq, sensor, k = w.rsplit("_", 2)
        if (seq, sensor) not in streams:
            streams[seq, sensor] = Stream(d["root"], seq, sensor)
        rows, timing[w], lanes[w] = estimate(streams[seq, sensor], k, d, cfg)
        np.savetxt(out / f"{w}.txt", rows, fmt="%.6g")
    (out / "timing.json").write_text(json.dumps(timing))
    (out / "lanes.json").write_text(json.dumps({lane: {w: s[lane] for w, s in lanes.items()} for lane in LANES}))


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
