"""Keypoint repeatability: the methods x HeLiPR pair sets of a config.

    python eval/kp/run.py [--config eval/kp/config.yaml] [--keyframes K] [--n-scans N] [--routes Roundabout01 ...]
                          [--sensors Ouster ...] [--work eval/out/kp_work] [--out eval/out/kp/results.json]

The run goes in chunks, one per (route, reference sensor of the earlier session): its pairs (data.py), the
windows they need built once into ``run.stage_dir``, every method's driver run on all of them (split over
``run.cores``, one process per core), every pair scored (protocols.py), the windows deleted.  A chunk's result per method is
``<work>/<setup>/<route>_<sensor>/<method>.json`` and its keypoints ``<method>.kp.npz`` (window id -> rows); a method
with a result is not run again (``<setup>`` hashes everything the numbers depend on).  The tables come from all
results of the setup.  ``--routes`` / ``--sensors`` select a part, ``--keyframes`` / ``--n-scans`` override the
config's window.  ``$VAR`` in the config's strings is taken from the environment (the dataset root).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from tqdm import tqdm

from data import Stream, band_pairs, keyframes, n_scans, window_id, yaw_pairs
from methods import METHODS
from protocols import nms, score_pair, summarize, surface

ROOT = Path(__file__).resolve().parent
RUN = {"cores": "all", "stage_workers": 8, "stage_dir": "/dev/shm/gelifish_eval", "retries": 1}
_streams = {}


def stream(root, seq, sensor):
    if (seq, sensor) not in _streams:
        _streams[seq, sensor] = Stream(root, seq, sensor)
    return _streams[seq, sensor]


def parse_cores(spec):
    """``"0-5,8-31"`` -> ``[0, ..., 5, 8, ..., 31]``."""
    if str(spec) == "all":                      # every CPU this process may run on
        return sorted(os.sched_getaffinity(0))
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def build(a):
    """Worker: one window into the stage folder.  A failure is retried once and reported with the window's id."""
    root, seq, sensor, k, pre, win, stage = a
    st = stream(root, seq, sensor)
    for attempt in (1, 2):
        try:
            return st.window(k, pre, n_scans(win, sensor), win["min_step"]).tofile(Path(stage) / f"{window_id(st, k)}.bin")
        except Exception as e:
            print(f"\nstaging {window_id(st, k)}, attempt {attempt}: {e!r}", file=sys.stderr, flush=True)
            if attempt == 2:
                raise RuntimeError(f"staging {window_id(st, k)} failed twice") from e


def chunk_pairs(cfg, a, b, xa, sensors):
    """``[(sensor_b, group, i, j, xy distance, heading difference)]`` of the chunk: ``window.K`` keyframes of
    ``a``/``xa`` against the scans of ``b`` for each sensor, by distance band (same heading) and by heading bin."""
    root, win, pc = cfg["datasets"]["helipr"]["root"], cfg["window"], cfg["pairs"]
    sa = stream(root, a, xa)
    kf = keyframes(sa.poses, win["K"], n_scans(win, xa), np.random.default_rng([win["seed"], zlib.crc32(a.encode())]))
    bands = {n: tuple(v) for n, v in pc["bands"].items()}
    bins = {n: tuple(v) for n, v in pc["yaw"]["bins"].items()}
    pairs = []
    for yb in sensors:
        pb = stream(root, b, yb).poses
        pairs += [(yb, g, i, j, d, t) for i, j, g, d, t in band_pairs(sa.poses, kf, pb, bands, pc["band_yaw"])
                  + yaw_pairs(sa.poses, kf, pb, bins, pc["yaw"]["reach"])]
    return sorted(pairs, key=lambda p: (p[2], sensors.index(p[0])))     # by keyframe: its tree is built once


def run_driver(method, spec, ids, stage, out, cores, retries, bar, extra):
    """Run a method's driver on the staged windows, split over ``cores``: one process per core, pinned to it (one
    thread), on a contiguous part of the windows (a part reads the fewest streams); ``{id: seconds}``.  The parts write
    to ``out/part<p>`` and are merged into ``out`` (keypoints, ``timing.json``, ``lanes.json``, part 0's
    ``config.json``).  A part whose driver exits non-zero is run again, up to ``retries`` times.  ``extra`` goes into
    the job as it is: ``data`` (root, preprocess, window) lets a driver read the window's scans itself, ``opts`` is the
    method's config entry."""
    n = min(len(cores), len(ids))
    parts = [ids[p * len(ids) // n:(p + 1) * len(ids) // n] for p in range(n)]
    env = {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    shutil.rmtree(out, ignore_errors=True)

    def start(p):
        d, job = out / f"part{p}", out.parent / f"{method}.part{p}.job.json"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        job.write_text(json.dumps({"method": method, "stage": str(stage), "out": str(d), "windows": parts[p], **extra}))
        with open(out.parent / f"{method}.part{p}.log", "w") as log:
            return subprocess.Popen(["taskset", "-c", str(cores[p]), sys.executable, str(ROOT / spec["driver"]), str(job)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)

    running, tries = {p: start(p) for p in range(n)}, dict.fromkeys(range(n), 0)
    bar.reset(total=len(ids))
    try:
        while running:
            time.sleep(1)
            for p, r in list(running.items()):
                if r.poll() is None:
                    continue
                del running[p]
                if r.returncode:
                    if tries[p] == retries:
                        raise RuntimeError(f"{method}: driver exit {r.returncode} on part {p}, its output: "
                                           f"{method}.part{p}.log in the chunk's work folder")
                    tries[p] += 1
                    tqdm.write(f"RETRY {method} part {p}: driver exit {r.returncode}, log {out.parent / f'{method}.part{p}.log'}")
                    running[p] = start(p)
            bar.n = sum(sum(f.endswith(".txt") for f in os.listdir(out / f"part{p}")) for p in range(n))
            bar.refresh()
    finally:
        for r in running.values():                                 # a part failed for good: stop the others
            r.kill()
    timing, lanes = {}, {}
    for p in range(n):
        d = out / f"part{p}"
        timing.update(json.loads((d / "timing.json").read_text()))
        if (d / "lanes.json").exists():
            for lane, t in json.loads((d / "lanes.json").read_text()).items():
                lanes.setdefault(lane, {}).update(t)
        if p == 0 and (d / "config.json").exists():
            (d / "config.json").rename(out / "config.json")
        for w in parts[p]:
            (d / f"{w}.txt").rename(out / f"{w}.txt")
    if lanes:
        (out / "lanes.json").write_text(json.dumps(lanes))
    return timing


def load_kp(path):
    """x y z score and any extra columns the driver wrote."""
    return np.loadtxt(path, ndmin=2) if path.stat().st_size else np.zeros((0, 4))


def do_chunk(cfg, args, a, b, xa, setup, sensors):
    """One chunk: stage, run the methods without a result, score, save."""
    run, metric, pre, win = cfg["run"], cfg["metric"], cfg["preprocess"], cfg["window"]
    root = cfg["datasets"]["helipr"]["root"]
    res_dir = args.work / setup / f"{a}_{xa}"
    todo = [m for m in cfg["methods"] if not (res_dir / f"{m}.json").exists()]
    if not todo:
        tqdm.write(f"{a} {xa}: every method has a result, skipped")
        return
    tqdm.write(f"{a} {xa}: finding pairs ...")
    pairs = chunk_pairs(cfg, a, b, xa, sensors)
    sa = stream(root, a, xa)
    sb = {y: stream(root, b, y) for y in sensors}
    wins = sorted({(a, xa, i) for _, _, i, _, _, _ in pairs} | {(b, y, j) for y, _, _, j, _, _ in pairs})
    ids = [f"{s}_{y}_{k}" for s, y, k in wins]
    tqdm.write(f"{a} {xa}: {len(pairs)} pairs ({', '.join(f'{g} {c}' for g, c in Counter(p[1] for p in pairs).items())}), "
               f"{len(ids)} windows; to run: {' '.join(todo)}")
    tmp = Path(run["stage_dir"]).expanduser() / f"{setup}_{a}_{xa}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "win").mkdir(parents=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    try:
        jobs = [(root, s, y, k, pre, win, str(tmp / "win")) for s, y, k in wins]
        t0 = time.time()
        with Pool(run["stage_workers"]) as pool:
            for _ in tqdm(pool.imap_unordered(build, jobs, chunksize=4), total=len(jobs), unit="win",
                          desc=f"{a} {xa}: staging".ljust(34), leave=False):
                pass
        tqdm.write(f"  staged {len(ids)} windows in {time.time() - t0:.0f} s")
        timing, sets = {}, {}
        for k, m in enumerate(todo, 1):
            t0 = time.time()
            bar = tqdm(total=len(ids), unit="win", desc=f"{a} {xa}: [{k}/{len(todo)}] {m}".ljust(34), leave=False)
            try:
                timing[m] = run_driver(m, METHODS[m], ids, tmp / "win", tmp / "kp" / m, parse_cores(run["cores"]),
                                       run["retries"], bar,
                                       {"data": {"root": root, "preprocess": pre, "window": win}, "opts": cfg["methods"][m]})
            finally:
                bar.close()
            sets[m] = {w: load_kp(tmp / "kp" / m / f"{w}.txt") for w in ids}
            np.savez_compressed(res_dir / f"{m}.kp.npz", **{w: x.astype(np.float32) for w, x in sets[m].items()})
            tqdm.write(f"  [{k}/{len(todo)}] {m}: {time.time() - t0:.0f} s, {1e3 * np.mean(list(timing[m].values())):.0f} ms/window, "
                       f"{np.mean([len(x) for x in sets[m].values()]):.0f} keypoints/window")
        t0 = time.time()
        results = {m: {"stats": []} for m in todo}
        thin = {m: {w: nms(x, metric["nms"]) for w, x in sets[m].items()} for m in todo}
        trees, surf = {}, {}
        for n, (y, _, i, j, _, _) in enumerate(tqdm(pairs, unit="pair", desc=f"{a} {xa}: scoring".ljust(34), leave=False)):
            ia, ib = window_id(sa, i), window_id(sb[y], j)
            CA = np.fromfile(tmp / "win" / f"{ia}.bin", np.float32).reshape(-1, 4)
            CB = np.fromfile(tmp / "win" / f"{ib}.bin", np.float32).reshape(-1, 4)
            if ia not in trees:                                  # the keyframes come in order: one at a time
                trees, surf = {ia: cKDTree(CA[:, :3])}, {ia: surface(CA, metric["voxel"])}
            tb = cKDTree(CB[:, :3])
            T_ba = np.linalg.inv(sb[y].poses[j]) @ sa.poses[i]
            out = score_pair({m: (thin[m][ia], thin[m][ib]) for m in todo}, (surf[ia], surface(CB, metric["voxel"])),
                             (trees[ia], tb), T_ba, metric, np.random.default_rng([metric["seed"], n]))
            for m, st in out.items():
                results[m]["stats"].append(st)
        for m, r in results.items():
            r.update(method=m, route=f"{a}_{b}", sensor_a=xa, pairs=[list(p) for p in pairs])
            r["windows"] = ids
            r["kp"] = [len(sets[m][w]) for w in ids]
            r["ms"] = [1e3 * timing[m][w] for w in ids]
            cf = tmp / "kp" / m / "config.json"                     # a driver's record of its own configuration
            if cf.exists():
                r["driver_config"] = json.loads(cf.read_text())
            lf = tmp / "kp" / m / "lanes.json"                      # a driver's split of its time: {lane: {id: seconds}}
            if lf.exists():
                r["lanes"] = {lane: [1e3 * t[w] for w in ids] for lane, t in json.loads(lf.read_text()).items()}
            (res_dir / f"{m}.json").write_text(json.dumps(r))
        tqdm.write(f"  scored {len(pairs)} pairs in {time.time() - t0:.0f} s, saved {res_dir}")
    finally:
        for f in (tmp / "kp").glob("*.log"):                       # the drivers' output, kept: the stage is not
            shutil.copy(f, res_dir / f.name)
        shutil.rmtree(tmp, ignore_errors=True)


def fmt(v):
    return "-" if v is None or v != v else f"{v:.1f}"


def tables(s, cfg, names):
    """``[(title, head, rows)]`` from a summary: the pairs, then per eps and later-session sensor the
    chance-corrected repeatability kappa of each method per group (distance bands, heading bins), with the chance
    r0 and the keypoints of X and Y in the overlap at the first group."""
    metric, ds = cfg["metric"], cfg["datasets"]["helipr"]
    groups = list(cfg["pairs"]["bands"]) + list(cfg["pairs"]["yaw"]["bins"])
    ref, first = "/".join(ds["reference"]), groups[0]
    title = lambda m: METHODS[m]["title"] if m in METHODS else m
    row = {(r["method"], r["sensor_b"], r["group"]): r for r in s["rows"]}
    geo = {(g["sensor_b"], g["group"]): g for g in s["geometry"]}
    out = [(f"pairs | count / mean XY offset [m] / mean heading difference [deg], {ref} earlier, later sensor per row",
            [""] + groups, [[y] + [f"{geo[y, g]['pairs']} / {geo[y, g]['dist']:.1f} / {geo[y, g]['dyaw']:.0f}"
                                   if (y, g) in geo else "-" for g in groups] for y in ds["sensors"]])]
    for e, eps in enumerate(metric["eps"]):
        for y in ds["sensors"]:
            rows = [[title(m)] + [fmt(row[m, y, g]["kappa"][e]) if (m, y, g) in row else "-" for g in groups]
                    + [fmt(row[m, y, first]["r0"][e]), fmt(row[m, y, first]["nX"]), fmt(row[m, y, first]["nY"]),
                       fmt(s["cost"][m][1])]
                    for m in names if (m, y, first) in row]
            out.append((f"{ref} -> {y} | chance-corrected repeatability kappa [%] at eps {eps:g} m",
                        [""] + groups + [f"r0 {first}", f"nX {first}", f"nY {first}", "ms/window"], rows))
    return out


def markdown(title, head, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
                     + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def show(title, head, rows):
    w = max(len(r[0]) for r in rows + [head])
    print(f"\n== {title}")
    for r in [head] + rows:
        print(f"{r[0]:{w}}  " + "  ".join(f"{c:>9}" for c in r[1:]))


def expand(o):
    """``$VAR`` / ``${VAR}`` in every string of the config (the dataset root)."""
    if isinstance(o, dict):
        return {k: expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [expand(v) for v in o]
    return os.path.expandvars(o) if isinstance(o, str) else o


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--keyframes", type=int, help="override window.K (keyframes per route)")
    ap.add_argument("--n-scans", type=int, help="override window.N_scans")
    ap.add_argument("--routes", nargs="+", help="only the routes whose earlier session is named here")
    ap.add_argument("--sensors", nargs="+", help="only these sensors, reference and later session")
    ap.add_argument("--work", type=Path, default=ROOT.parent / "out" / "kp_work", help="results per chunk and method")
    ap.add_argument("--out", type=Path, help="write the tables as <out>.md and the numbers as <out>")
    args = ap.parse_args()
    cfg = expand(yaml.safe_load(args.config.read_text()))
    cfg["run"] = {**RUN, **cfg.get("run", {})}
    if args.keyframes:
        cfg["window"]["K"] = args.keyframes
    if args.n_scans:
        cfg["window"]["N_scans"] = args.n_scans
    ds = cfg["datasets"]["helipr"]
    if args.sensors:
        ds["sensors"] = [s for s in ds["sensors"] if s in args.sensors]
        ds["reference"] = [s for s in ds["reference"] if s in args.sensors]
    for m in cfg["methods"]:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m!r}; available: {', '.join(METHODS)}")
    cfg["methods"] = {m: v or {} for m, v in cfg["methods"].items()}
    names = list(cfg["methods"])
    setup = hashlib.sha1(json.dumps([cfg["preprocess"], cfg["window"], cfg["pairs"], cfg["metric"], ds["sensors"],
                                     ds["reference"]], sort_keys=True).encode()).hexdigest()[:8]
    print(f"setup {setup}: N_scans {cfg['window']['N_scans']} (x {cfg['window'].get('scale', {})}), K {cfg['window']['K']}, reference "
          f"{' '.join(ds['reference'])}, sensors {' '.join(ds['sensors'])}, work {args.work / setup}")

    chunks = [(a, b, xa) for a, b in ds["routes"] if not args.routes or a in args.routes for xa in ds["reference"]]
    print(f"{len(chunks)} chunks: {', '.join(f'{a} {xa}' for a, _, xa in chunks)}; methods: {' '.join(names)}")
    for a, b, xa in tqdm(chunks, unit="chunk", desc="chunks".ljust(34), position=0):
        do_chunk(cfg, args, a, b, xa, setup, ds["sensors"])

    done = [json.loads(f.read_text()) for a, b, xa in chunks for f in sorted((args.work / setup / f"{a}_{xa}").glob("*.json"))]
    if not done:
        raise SystemExit("no results")
    s = summarize(done)
    dc = {}
    for r in done:
        if "driver_config" in r:
            dc.setdefault(r["method"], set()).add(json.dumps(r["driver_config"], sort_keys=True))
    dc = {m: [json.loads(c) for c in sorted(cs)] for m, cs in dc.items()}
    for m, cs in dc.items():
        if len({json.dumps(c["config"], sort_keys=True) for c in cs}) > 1:
            print(f"WARNING {m}: its chunks ran with different configurations (driver_config in the --out JSON)")
    tabs = tables(s, cfg, [m for m in names if any(r["method"] == m for r in done)])
    for t in tabs:
        show(*t)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".md").write_text("\n".join(markdown(*t) for t in tabs))
        args.out.write_text(json.dumps({"setup": setup, "config": cfg, **s, "driver_config": dc}, indent=1))


if __name__ == "__main__":
    main()
