"""Moving-object-segmentation evaluation: the methods x datasets x metrics of a config.

    python eval/mos/run.py [--config eval/mos/config.yaml] [--stop N] [--datasets semantickitti helimos]
                           [--work eval/out/mos_work] [--keep-masks] [--out eval/out/mos/results.json]

Every (method, sequence / sensor) is a job, run alone and one after the other in the config's
order: the method's driver runs pinned to the first of ``run.cores`` and writes masks, the core
scores them (protocols.py).  ``--out`` writes every number as JSON, with the per-scan confusion,
and the tables as ``<out>.md``.  ``--stop N``: scans below N only (smoke runs).  ``--resume``: keep
the rows already in ``--out``.  ``$VAR`` in the config's strings is taken from the environment (the
dataset roots).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from data import Sequence
from methods import METHODS
from protocols import plan, score, scores

ROOT = Path(__file__).resolve().parent
#: dataset name -> the config key listing its sequences / sensors
SETS = {"semantickitti": "sequences", "helimos": "sensors"}
METRICS = ("iou", "precision", "recall", "runtime")
HEAD = {"iou": "IoU [%]", "precision": "P [%]", "recall": "R [%]", "runtime": "time [ms/scan]"}
RUN = {"cores": "all", "threads": 1, "keep_masks": False, "retries": 1, "stage_dir": None}


def parse_cores(spec):
    """``"0-5,8-31"`` -> ``[0, ..., 5, 8, ..., 31]``."""
    if str(spec) == "all":                      # every CPU this process may run on
        return sorted(os.sched_getaffinity(0))
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def progress(job, work):
    """``(scans done, what it is doing)`` of a running driver, or None if it has not shown yet, read
    from the index of the scan it is on, which the driver writes to ``<out>/progress``.  Scans of the
    warm-up count."""
    ranges = job["ranges"]
    try:
        k = int((job["out"] / "progress").read_text())
        r = next(i for i, (lo, hi) in enumerate(ranges) if lo <= k < hi)
        what, done = "running", sum(hi - lo for lo, hi in ranges[:r]) + k - ranges[r][0] + 1
    except (OSError, ValueError, StopIteration):
        return None
    return done, what + (f", range {r + 1}/{len(ranges)}" if len(ranges) > 1 else "")


def execute(job, pre, cores, keep, retries, stage, bar):
    """Run a job's driver on ``cores``, score its masks: ``{variant: {"conf": (scans, 3), "runtime":
    ms, "attempts": n}}``.  A driver that exits non-zero is run again, up to ``retries`` times (its
    failed log is kept beside the job).  ``stage``: directory for the drivers' staged scans;
    ``bar``: the job's progress bar."""
    out = job["out"]
    stage = None if stage is None else Path(stage).expanduser() / job["method"] / job["dataset"] / job["set"]
    work = out / "work" if stage is None else stage
    spec = dict(method=job["method"], dataset=job["dataset"], seq=str(job["seq"]), out=str(out),
                ranges=job["ranges"], scored=job["scored"], pre=pre,
                variants=list(job["variants"].values()), device=job["device"],
                threads=job["threads"], stage=None if stage is None else str(stage))
    for attempt in range(retries + 1):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        (out / "job.json").write_text(json.dumps(spec))
        bar.reset()
        bar.set_postfix_str("starting" + (f", attempt {attempt + 1}" if attempt else ""))
        env = {**os.environ, **{v: str(len(cores)) for v in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
        try:
            with open(out / "log.txt", "w") as log:
                r = subprocess.Popen(["taskset", "-c", ",".join(map(str, cores)), job["python"],
                                      str(job["driver"]), str(out / "job.json")],
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
                while True:
                    try:
                        r.wait(1)
                        break
                    except subprocess.TimeoutExpired:
                        st = progress(job, work)
                        if st:
                            bar.n = max(bar.n, st[0])
                            bar.set_postfix_str(st[1], refresh=False)
                        bar.refresh()
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
        if not r.returncode:
            break
        failed_log = out.with_name(f"{out.name}.failed{attempt}.log")
        shutil.copy(out / "log.txt", failed_log)
        if attempt < retries:
            tqdm.write(f"RETRY {job['method']} {job['dataset']} {job['set']}: driver exit "
                       f"{r.returncode}, log {failed_log}")
    if r.returncode:
        raise RuntimeError(f"driver exit {r.returncode}, see {failed_log}")
    bar.n = bar.total
    bar.set_postfix_str("scoring")
    t = json.loads((out / "timing.json").read_text())
    seq, res = Sequence(job["seq"]), {}
    for v, d in job["variants"].items():
        res[v] = {"conf": score(seq, out / d, job["scored"], pre),
                  "runtime": 1e3 * t["seconds"] / t["scans"], "attempts": attempt + 1}
        if not keep:
            shutil.rmtree(out / d)
    return res


def fmt(v):
    return "-" if v is None or v != v else f"{v:.2f}"


def table(res, labels, dname, sets, metric):
    """``(header, rows)`` of strings: a row per method variant, a column per set, then the mean."""
    head = [""] + list(sets) + ["mean"]
    rows = []
    for (m, v), label in labels.items():
        d = res[m][v][dname]
        rows.append([label] + [fmt(d["rows"].get(s, {}).get(metric)) for s in sets]
                    + [fmt((d["summary"].get(metric) or {}).get("mean"))])
    return head, rows


def show(title, head, rows):
    w = max(len(r[0]) for r in rows + [head])
    print(f"\n== {title}")
    for r in [head] + rows:
        print(f"{r[0]:{w}}  " + "  ".join(f"{c:>7}" for c in r[1:]))


def markdown(title, head, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(head) + " |",
                      "|---|" + "---:|" * (len(head) - 1)]
                     + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def expand(o):
    """``$VAR`` / ``${VAR}`` in every string of the config (the dataset roots)."""
    if isinstance(o, dict):
        return {k: expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [expand(v) for v in o]
    return os.path.expandvars(o) if isinstance(o, str) else o


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--stop", type=int, default=None, help="scans below N only")
    ap.add_argument("--datasets", nargs="+", help="only these (default: all in the config)")
    ap.add_argument("--work", type=Path, default=ROOT / "work", help="masks and driver logs")
    ap.add_argument("--keep-masks", action="store_true", help="keep the masks (config: run.keep_masks)")
    ap.add_argument("--out", type=Path, help="write the numbers as JSON, and the tables as <out>.md")
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows already in --out, run only the jobs that have none")
    a = ap.parse_args()
    if a.resume and not (a.out and a.out.exists()):
        raise SystemExit("--resume needs an existing --out file")
    cfg = expand(yaml.safe_load(a.config.read_text()))
    pre, run = cfg["preprocess"], {**RUN, **cfg.get("run", {})}
    keep = a.keep_masks or run["keep_masks"]

    jobs, plans, meta = [], {}, {}
    for mname, mcfg in cfg["methods"].items():
        mcfg, spec = mcfg or {}, METHODS.get(mname)
        if spec is None:
            raise SystemExit(f"unknown method {mname!r}; available: {', '.join(METHODS)}")
        variants = mcfg.get("variants", list(spec["variants"]))
        bad = [v for v in variants if v not in spec["variants"]]
        if bad:
            raise SystemExit(f"{mname}: unknown variant {bad}; available: {', '.join(spec['variants'])}")
        device = mcfg.get("device", spec["devices"][0])
        if device not in spec["devices"]:
            raise SystemExit(f"{mname}: device {device!r}; available: {', '.join(spec['devices'])}")
        threads = mcfg.get("threads", run["threads"] if device == "cuda" else 1)
        if threads > len(parse_cores(run["cores"])):
            raise SystemExit(f"{mname}: {threads} threads, but run.cores has {len(parse_cores(run['cores']))}")
        meta[mname] = dict(title=spec["title"], device=device, threads=threads, variants=variants)
        for dname, ds in cfg["datasets"].items():
            if a.datasets and dname not in a.datasets:
                continue
            if dname not in SETS:
                raise SystemExit(f"unknown dataset {dname!r}; available: {', '.join(SETS)}")
            bad = [m for m in ds.get("metrics", METRICS) if m not in METRICS]
            if bad:
                raise SystemExit(f"{dname}: unknown metric {bad}; available: {', '.join(METRICS)}")
            sets = ds[SETS[dname]]
            if dname == "semantickitti" and spec["learned"] and "learned_sequences" in ds:
                sets = [s for s in sets if s in ds["learned_sequences"]]
            for s in sets:
                seq = Sequence(Path(ds["root"]).expanduser() / s)
                if (dname, s) not in plans:
                    plans[dname, s] = plan(dname, ds, seq, a.stop)
                ranges, scored = plans[dname, s]
                if not scored:                      # e.g. --stop below the split's first scan
                    continue
                jobs.append(dict(method=mname, dataset=dname, set=s, seq=seq.dir, ranges=ranges,
                                 scored=scored, device=device, threads=threads,
                                 variants={v: spec["variants"][v] for v in variants},
                                 python=os.path.expanduser(mcfg.get("python", sys.executable)),
                                 driver=ROOT / spec["driver"],
                                 out=a.work / mname / dname / s))
    for j in jobs:
        if not j["driver"].exists():
            raise SystemExit(f"{j['method']}: driver {j['driver']} is missing")

    res = {}
    if a.resume:
        prev = json.loads(a.out.read_text())
        if prev["meta"]["preprocess"] != pre:
            raise SystemExit(f"--resume: {a.out} was run with preprocess {prev['meta']['preprocess']}, "
                             f"the config has {pre}")
        res = prev["results"]

        def done_before(j):     # every variant has its row, over the same scans
            return all(len(res.get(j["method"], {}).get(v, {}).get(j["dataset"], {}).get("rows", {})
                           .get(j["set"], {}).get("per_scan", [])) == len(j["scored"]) for v in j["variants"])
        n = len(jobs)
        jobs = [j for j in jobs if not done_before(j)]
        tqdm.write(f"resume: {n - len(jobs)} of {n} jobs already in {a.out}, running {len(jobs)}")

    cores = parse_cores(run["cores"])
    done, failed = [], []
    for j in tqdm(jobs, unit="job", desc="jobs".ljust(28), position=0):
        name = f"{j['method']} {j['dataset']} {j['set']}"
        bar = tqdm(total=sum(hi - lo for lo, hi in j["ranges"]), unit="scan", position=1, leave=False,
                   desc=name.ljust(28))
        try:
            done.append((j, execute(j, pre, cores[:j["threads"]], keep, run["retries"], run["stage_dir"], bar)))
            tqdm.write(f"done   {name}")
        except Exception as e:                      # one failed job does not stop the run
            failed.append((j, e))
            tqdm.write(f"FAILED {name}: {e}")
        finally:
            bar.close()

    for j, r in done:
        for v, x in r.items():
            tp, fp, fn = (int(c) for c in x["conf"].sum(0))
            row = {**scores(tp, fp, fn), "runtime": x["runtime"], "tp": tp, "fp": fp, "fn": fn,
                   "scans": len(j["scored"]), "attempts": x["attempts"],
                   "per_scan": [[k, *map(int, c)] for k, c in zip(j["scored"], x["conf"])]}
            res.setdefault(j["method"], {}).setdefault(v, {}).setdefault(
                j["dataset"], {"rows": {}, "summary": {}})["rows"][j["set"]] = row
    for m, vs in res.items():
        for v, ds_res in vs.items():
            for dname, d in ds_res.items():
                n_sets = len(cfg["datasets"][dname][SETS[dname]])
                if len(d["rows"]) == n_sets:          # a mean only when every set was run
                    for k in METRICS:
                        x = [r[k] for r in d["rows"].values()]
                        d["summary"][k] = {"mean": float(np.mean(x)),
                                           "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0}

    md = []
    for dname, ds in cfg["datasets"].items():
        if (a.datasets and dname not in a.datasets) or not any(dname in vs for m in res.values()
                                                               for vs in m.values()):
            continue
        sets = ds[SETS[dname]]
        for metric in ds.get("metrics", METRICS):
            labels = {}
            for m, mt in meta.items():
                for v in mt["variants"]:
                    if dname in res.get(m, {}).get(v, {}):
                        dev = "GPU" if mt["device"] == "cuda" else f"CPU {mt['threads']} thread"
                        labels[m, v] = f"{mt['title']} {v}" + (f" ({dev})" if metric == "runtime" else "")
            title = (f"{dname} | {HEAD[metric]} | crop {pre['min_range']:g}-{pre['max_range']:g} m, "
                     f"voxel {pre['voxel']:g} m")
            head, rows = table(res, labels, dname, sets, metric)
            show(title, head, rows)
            md.append(markdown(title, head, rows))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"meta": {"preprocess": pre, "run": run, "methods": meta},
                                     "results": res}, indent=1))
        a.out.with_suffix(".md").write_text("\n".join(md))
    if failed:
        raise SystemExit(f"{len(failed)} job(s) failed: " + ", ".join(
            f"{j['method']}/{j['dataset']}/{j['set']}" for j, _ in failed))


if __name__ == "__main__":
    main()
