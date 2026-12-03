"""Keypoint-only registration: can a method's keypoints alone register a real revisit (another session, any sensor)?

    python eval/kp/register.py --work eval/out/kp_work/<setup> [--config eval/kp/config.yaml] [--out eval/out/kp/register.json]
    python eval/kp/register.py --check            (self-check on synthetic data, prints ``ok``)

Run after run.py.  Pairs: the setup's distance bands (``register.groups``, the repeatability's), every later-session
sensor (the reference's too).  Each side: the window's keypoints as the driver wrote them (``<method>.kp.npz``),
thinned like the repeatability metric (``metric.nms``); no overlap crop (it uses GT), no descriptor.  The estimator
is the same for every method of the config: 6-DoF ICP from the identity (each window in its own keyframe frame, so
the initial error is the revisit itself), mutual nearest neighbours within a gate that shrinks along
``register.gates``, ``register.iters`` point-to-point steps per gate (the closed-form rigid fit of the
correspondences, Kabsch).  Per later sensor, band and method: success (RTE < ``success[0]`` m and RRE < ``success[1]``
deg); RTE and RRE, means over the successful pairs (and medians over every pair), each with its standard deviation
over a bootstrap of the keyframes (``protocols.BOOT`` draws), keypoints per side, final correspondences, ms per pair;
``identity``: no registration.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from data import Stream
from methods import METHODS
from protocols import BOOT, nms

ROOT = Path(__file__).resolve().parent


def title(name):
    return "identity" if name == "identity" else METHODS[name]["title"]


def icp(A, B, gates=(12.0, 8.0, 5.0, 3.0, 2.0, 1.0, 0.5), iters=5):
    """``(T, n)``: T (4x4) mapping A's frame into B's, from the identity, and the last step's correspondences."""
    R, t, n = np.eye(3), np.zeros(3), 0
    if len(A) >= 3 and len(B) >= 3:
        tb = cKDTree(B)
        for g in gates:
            for _ in range(iters):
                Q = A @ R.T + t
                d, j = tb.query(Q, distance_upper_bound=g)
                i = np.flatnonzero(np.isfinite(d))
                i = i[cKDTree(Q).query(B[j[i]])[1] == i]            # mutual
                j, n = j[i], len(i)
                if n < 3:
                    break
                mp, mq = Q[i].mean(0), B[j].mean(0)                 # Kabsch: Q -> Rd Q + td
                U, _, Vt = np.linalg.svd((Q[i] - mp).T @ (B[j] - mq))
                Rd = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
                td = mq - Rd @ mp
                R, t = Rd @ R, Rd @ t + td
                if np.linalg.norm(Rd - np.eye(3)) + np.linalg.norm(td) < 1e-6:
                    break
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, n


def errors(T, T_gt):
    """RTE [m], RRE [deg]."""
    return (float(np.linalg.norm(T[:3, 3] - T_gt[:3, 3])),
            float(np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3].T @ T_gt[:3, :3]).as_rotvec()))))


def run(work, cfg):
    """Per pair: its geometry and, per method (and ``identity``), [RTE, RRE, nX, nY, correspondences, ms]."""
    reg, root, methods = cfg["register"], cfg["datasets"]["helipr"]["root"], list(cfg["methods"])
    streams, recs = {}, []

    def stream(s, y):
        if (s, y) not in streams:
            streams[s, y] = Stream(root, s, y)
        return streams[s, y]
    for d in sorted(p for p in work.iterdir() if all((p / f"{m}.json").exists() for m in methods)):
        meta = json.loads((d / f"{methods[0]}.json").read_text())
        (a, b), xa = meta["route"].split("_"), meta["sensor_a"]
        kp = {m: np.load(d / f"{m}.kp.npz") for m in methods}
        thin = {}

        def side(m, w):
            if (m, w) not in thin:
                thin[m, w] = nms(kp[m][w].astype(np.float64), cfg["metric"]["nms"])
            return thin[m, w]
        n0 = len(recs)
        for y, g, i, j, dist, dyaw in tqdm(meta["pairs"], unit="pair", desc=f"{a} {xa}", leave=False):
            if g not in reg["groups"]:                             # the bands, every later sensor
                continue
            T_gt = np.linalg.inv(stream(b, y).poses[j]) @ stream(a, xa).poses[i]
            rec = {"route": a, "sensor_b": y, "group": g, "i": i, "j": j, "dist": dist, "dyaw": dyaw}
            rec["identity"] = [*errors(np.eye(4), T_gt), 0, 0, 0, 0.0]
            for m in methods:
                X, Y = side(m, f"{a}_{xa}_{i}"), side(m, f"{b}_{y}_{j}")
                t0 = time.perf_counter()
                T, n = icp(X[:, :3], Y[:, :3], gates=reg["gates"], iters=reg["iters"])
                rec[m] = [*errors(T, T_gt), len(X), len(Y), n, 1e3 * (time.perf_counter() - t0)]
            recs.append(rec)
        tqdm.write(f"{a} {xa}: {len(recs) - n0} pairs")
    return recs


def wmedian(v, w):
    """The weighted median of ``v`` (P,) under each row of ``w`` (B, P)."""
    o = np.argsort(v)
    c = np.cumsum(w[:, o], 1)
    return v[o][np.argmax(c >= 0.5 * c[:, -1:], 1)]


def summary(recs, cfg):
    """A row per later sensor, band and method.  Errors: ``rte_ok`` / ``rre_ok`` the means over the successful pairs
    (the usual registration accuracy), ``rte`` / ``rre`` the medians over every pair (for ``identity``: the initial
    error).  Printed as tables."""
    reg = cfg["register"]
    te, re = reg["success"]
    var = ["identity"] + list(cfg["methods"])
    rows = []
    rng = np.random.default_rng(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        for y in sorted({r["sensor_b"] for r in recs}):
            print(f"\nOuster -> {y}: success % / RTE m / RRE deg (means over the successful pairs; identity: median "
                  f"initial error)")
            print(f"  {'':44s}" + "".join(f"{g:>22s}" for g in reg["groups"]))
            line = {v: f"  {title(v):44s}" for v in var}
            for g in reg["groups"]:
                R = [r for r in recs if r["sensor_b"] == y and r["group"] == g]
                if not R:
                    continue
                kf = np.unique([f"{r['route']}_{r['i']}" for r in R], return_inverse=True)[1]
                w = rng.multinomial(kf.max() + 1, np.full(kf.max() + 1, 1 / (kf.max() + 1)), size=BOOT)[:, kf]   # pair weights
                ok = {}
                for v in var:
                    x = np.array([r[v] for r in R], float)
                    ok[v] = ((x[:, 0] < te) & (x[:, 1] < re)).astype(float)
                    bs = 100 * (w @ ok[v]) / w.sum(1)
                    cond = lambda e: ((float(np.sum(ok[v] * e) / ok[v].sum()),
                                       float(np.nanstd((w @ (ok[v] * e)) / (w @ ok[v])))) if ok[v].any()
                                      else (float("nan"), float("nan")))     # no successful pair
                    (rte_ok, rte_ok_sd), (rre_ok, rre_ok_sd) = cond(x[:, 0]), cond(x[:, 1])
                    rows.append(dict(sensor_b=y, group=g, variant=v, title=title(v), pairs=len(R),
                                     dist=float(np.mean([r["dist"] for r in R])), success=100 * ok[v].mean(),
                                     success_sd=float(bs.std()), success_ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                                     rte_ok=rte_ok, rte_ok_sd=rte_ok_sd, rre_ok=rre_ok, rre_ok_sd=rre_ok_sd,
                                     rte=float(np.median(x[:, 0])), rte_sd=float(wmedian(x[:, 0], w).std()),
                                     rre=float(np.median(x[:, 1])), rre_sd=float(wmedian(x[:, 1], w).std()),
                                     nX=float(x[:, 2].mean()), nY=float(x[:, 3].mean()), corr=float(x[:, 4].mean()),
                                     ms=float(x[:, 5].mean())))
                    r = rows[-1]
                    e = (r["rte"], r["rre"]) if v == "identity" else (r["rte_ok"], r["rre_ok"])
                    line[v] += f"{r['success']:10.1f} /{e[0]:5.2f} /{e[1]:5.2f}"
            print("\n".join(line.values()))
    return rows


def check():
    rng = np.random.default_rng(0)
    A = rng.uniform(-30, 30, (200, 3)) * [1, 1, 0.2]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler("z", 5, degrees=True).as_matrix(), [1.5, -1.2, 0.3]   # 1.9 m, 5 deg
    B = A @ T[:3, :3].T + T[:3, 3]
    est, n = icp(A, B + rng.normal(0, 0.05, B.shape))
    assert n == 200 and errors(est, T)[0] < 0.05 and errors(est, T)[1] < 0.2, errors(est, T)
    assert icp(A[:2], B)[1] == 0 and np.allclose(icp(A[:2], B)[0], np.eye(4))      # too few points: the identity
    v, w = np.array([3.0, 1.0, 2.0, 10.0]), np.array([[1, 1, 1, 0], [0, 1, 0, 3], [1, 1, 1, 1.]])
    assert wmedian(v, w).tolist() == [2.0, 10.0, 2.0]                     # 1 2 3 | 1 10 10 10 | 1 2 3 10
    print("ok")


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
    ap.add_argument("--work", type=Path, help="<work>/<setup> of run.py, with a result of every method")
    ap.add_argument("--out", type=Path, help="write the rows and the per-pair records here (JSON)")
    ap.add_argument("--check", action="store_true", help="self-check on synthetic data")
    args = ap.parse_args()
    if args.check:
        return check()
    cfg = expand(yaml.safe_load(args.config.read_text()))
    recs = run(args.work, cfg)
    rows = summary(recs, cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"work": str(args.work), "register": cfg["register"], "bands": cfg["pairs"]["bands"],
                                        "reference": cfg["datasets"]["helipr"]["reference"], "rows": rows,
                                        "pairs": recs}, indent=1))


if __name__ == "__main__":
    main()
