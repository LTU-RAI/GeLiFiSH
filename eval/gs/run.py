"""Ground-segmentation evaluation: the methods x datasets x metrics of a config.

    python eval/gs/run.py [--config eval/gs/config.yaml] [--stop N] [--datasets semantickitti helimos] [--out results.json]

Prints one table per method and dataset; ``--out`` also writes every number as JSON.  ``$VAR`` in the config's
strings is taken from the environment (the dataset roots).  Run it on
one core (``taskset -c 2``) for comparable runtimes: the BLAS / OpenMP threads default to 1 here.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse
import json
from functools import partial
from pathlib import Path

import yaml
import tqdm

from methods import METHODS
from protocols import PROTOCOLS

HEAD = {"precision": "P [%]", "recall": "R [%]", "f1": "F1 [%]", "iou": "IoU [%]",
        "agreement": "Agree [%]", "runtime": "time [ms]"}


def fmt(v):
    if v is None:
        return "-"
    return f"{v[0]:.2f} ± {v[1]:.2f}" if isinstance(v, (tuple, list)) else f"{v:.2f}"


def table(res, metrics):
    """``(header, rows)`` of strings: a row per sequence / sensor, then the mean."""
    head = [""] + [HEAD[m] for m in metrics] + ["frames"]
    rows = [[n] + [fmt(r.get(m)) for m in metrics] + [str(r["frames"])] for n, r in res["rows"].items()]
    return head, rows + [["mean"] + [fmt(res["summary"].get(m)) for m in metrics] + [""]]


def show(title, head, rows):
    w = max(len(r[0]) for r in rows)
    print(f"\n== {title}")
    for r in [head] + rows:
        print(f"{r[0]:{w}}  " + "  ".join(f"{c:>14}" for c in r[1:-1]) + f"   {r[-1]}")


def markdown(title, head, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(head) + " |",
                      "|---|" + "---:|" * (len(head) - 1)]
                     + ["| " + " | ".join(c if r[0] != "mean" or not c else f"**{c}**" for c in r) + " |"
                        for r in rows]) + "\n"


def expand(o):
    """``$VAR`` / ``${VAR}`` in every string of the config (the dataset roots)."""
    if isinstance(o, dict):
        return {k: expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [expand(v) for v in o]
    return os.path.expandvars(o) if isinstance(o, str) else o


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    ap.add_argument("--stop", type=int, default=None, help="scans [0, N) of each sequence / reference scans < N")
    ap.add_argument("--datasets", nargs="+", help="only these (default: all in the config)")
    ap.add_argument("--out", type=Path, help="write the numbers as JSON, and the tables as <out>.md")
    a = ap.parse_args()
    cfg = expand(yaml.safe_load(a.config.read_text()))

    pre, results, md = cfg["preprocess"], {}, []
    for mname, params in cfg["methods"].items():
        params = dict(params or {})
        cls, only = params.pop("method", mname), params.pop("datasets", None)    # a variant: its method, where it runs
        if cls not in METHODS:
            raise SystemExit(f"unknown method {cls!r}; available: {', '.join(METHODS)}")
        make = partial(METHODS[cls], **params)
        for dname, ds in cfg["datasets"].items():
            if (a.datasets and dname not in a.datasets) or (only and dname not in only):
                continue
            if dname not in PROTOCOLS:
                raise SystemExit(f"unknown dataset {dname!r}; available: {', '.join(PROTOCOLS)}")
            protocol, available = PROTOCOLS[dname]
            metrics = ds.get("metrics", available)
            bad = [m for m in metrics if m not in available]
            if bad:
                raise SystemExit(f"{dname}: unknown metric {bad}; available: {', '.join(available)}")
            tqdm.tqdm.write(f"-- {mname} | {dname}")
            res = protocol(ds, pre, make, a.stop)
            results.setdefault(mname, {})[dname] = res
            title = (f"{mname} | {dname} | crop {pre['min_range']:g}-{pre['max_range']:g} m, "
                     f"voxel {pre['voxel']:g} m")
            head, rows = table(res, metrics)
            show(title, head, rows)
            md.append(markdown(title, head, rows))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(results, indent=1))
        a.out.with_suffix(".md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
