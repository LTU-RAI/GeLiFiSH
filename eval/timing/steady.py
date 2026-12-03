"""Steady-state per-scan time of the whole pipeline: every scan of a stream from a start scan on, the first n_warm untimed.

    python eval/timing/steady.py --out eval/out/timing.json [--warm 100] [--timed 1000] [--start 2999]
                                 [--routes Roundabout01 Town01 Bridge02] [--sensors Ouster Aeva Avia Velodyne]

Each route and sensor in turn, on the CPU this process is pinned to (``taskset -c N``).  Each starts at the Ouster's
scan ``--start``, the other sensors at their scan nearest to it in time.  Per scan, the scan read and preprocessed
first (untimed, as a driver gets it): ``update`` (online: its wall time; split by ``Report.lanes`` into preprocess,
ground, mos and keypoints) and ``moving_labels_delayed()`` after it (delayed; ``mos.delay`` 10, as the MOS
evaluation).  Per run: the means over the timed scans and the online p95; per sensor: the means over its runs.
Dataset root: the environment variable GELIFISH_HELIPR (poses: ``eval/kp/data.py``'s ``Stream``).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kp"))
from data import Stream 
from gelifish import Gelifish, Scan, config  

LANES = ("preprocess", "ground", "mos", "keypoints")
PRE = {"min_range": 3.0, "max_range": 80.0, "voxel": 0.1}


def run(st, k0, n_warm, n_timed):
    """One stream from scan ``k0``: ``{seq, sensor, k0, n, points, ms_mean, ms_total_online, ms_total_with_delayed,
    ms_total_online_p95}``."""
    cfg = config.load(overrides={**{f"preprocess.{k}": v for k, v in PRE.items()}, "mos.delay": 10})
    est, rows = Gelifish(cfg), []
    for j in tqdm(range(k0, min(k0 + n_warm + n_timed, len(st))), unit="scan", desc=f"{st.seq} {st.sensor}", leave=False):
        P = st.read(j, PRE)
        t0 = time.perf_counter()
        r = est.update(Scan(points=P, T_ws=st.poses[j], preprocessed=True))
        t1 = time.perf_counter()
        est.moving_labels_delayed()
        t2 = time.perf_counter()
        rows.append([len(P), *(r.lanes[lane] for lane in LANES), t1 - t0, t2 - t1])
    A = np.array(rows)[n_warm:]
    ms = 1e3 * A[:, 1:]                                      # the lanes, online, delayed
    online, delayed = ms[:, len(LANES)], ms[:, len(LANES) + 1]
    return {"seq": st.seq, "sensor": st.sensor, "k0": k0, "n": len(A), "points": float(A[:, 0].mean()),
            "ms_mean": dict(zip(LANES + ("delayed",), [*ms[:, :len(LANES)].mean(0).round(2).tolist(),
                                                        round(float(delayed.mean()), 2)])),
            "ms_total_online": round(float(online.mean()), 2),
            "ms_total_with_delayed": round(float((online + delayed).mean()), 2),
            "ms_total_online_p95": round(float(np.percentile(online, 95)), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--timed", type=int, default=1000)
    ap.add_argument("--start", type=int, default=2999, help="the Ouster scan each route starts at")
    ap.add_argument("--routes", nargs="*", default=["Roundabout01", "Town01", "Bridge02"])
    ap.add_argument("--sensors", nargs="*", default=["Ouster", "Aeva", "Avia", "Velodyne"])
    a = ap.parse_args()
    root, res = os.environ["GELIFISH_HELIPR"], []
    for seq in tqdm(a.routes, unit="route", desc="routes"):
        t = float(Stream(root, seq, "Ouster").files[a.start].stem)
        for sensor in a.sensors:
            st = Stream(root, seq, sensor)
            k0 = int(np.argmin(np.abs(np.array([float(p.stem) for p in st.files]) - t)))
            res.append(run(st, k0, a.warm, a.timed))
            tqdm.write(json.dumps(res[-1]))
    summary = {}
    for s in dict.fromkeys(r["sensor"] for r in res):
        R = [r for r in res if r["sensor"] == s]
        summary[s] = {k: round(float(np.mean([r["ms_mean"][k] for r in R])), 2) for k in LANES + ("delayed",)}
        summary[s]["online"] = round(float(np.mean([r["ms_total_online"] for r in R])), 2)
        summary[s]["with_delayed"] = round(float(np.mean([r["ms_total_with_delayed"] for r in R])), 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "runs": res}, indent=1))
