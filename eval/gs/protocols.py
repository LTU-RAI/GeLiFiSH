"""The two evaluation protocols.  Each takes ``(dataset config, preprocess config, make, stop)``
and returns ``{"rows": {name: {metric: value}}, "summary": {metric: value}}``; a value is a float,
a ``(mean, std)`` pair (runtime: ms per scan; std with n - 1) or None.

``python protocols.py`` runs a self-check on toy data.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm import tqdm

from data import Sequence, preprocess

#: road, parking, sidewalk, other-ground, lane-marking, terrain
GROUND = (40, 44, 48, 49, 60, 72)
#: unlabeled, outlier
IGNORE = (0, 1)
VEGETATION = 70
#: HeLiMOS / SemanticKITTI-MOS moving labels are 251 and above
MOVING = 251


def _std(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _intensity_max(cfg, what):
    v = cfg.get("intensity_max")
    if v == "raw":
        return None
    if not (isinstance(v, (int, float)) and v > 0):
        raise ValueError(f"{what}: set intensity_max (the largest value of the sensor's intensity "
                         f"channel, from its specification; 'raw' to leave it unscaled) in the "
                         f"config; got {v!r}")
    return float(v)


def _time(t):
    return (float(np.mean(t)), _std(t)) if len(t) else (np.nan, np.nan)


def score_scan(pred, lab):
    """``(P, R, F1)`` in % of one scan under Patchwork++'s protocol (its ``patchworkpp`` mode):
    ground = the six classes, unlabeled / outlier / vegetation are not scored; None if nothing is
    predicted ground (the scan is skipped)."""
    if not pred.any():
        return None
    gt = np.isin(lab, GROUND)
    ok = ~np.isin(lab, IGNORE + (VEGETATION,))
    tp, fp, fn = (int(np.sum(m & ok)) for m in (pred & gt, pred & ~gt, ~pred & gt))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 100 * p, 100 * r, 100 * (2 * p * r / (p + r) if p + r else 0.0)


def semantickitti(ds, pre, make, stop=None):
    rows, prf, times = {}, [], []
    for s in ds["sequences"]:
        seq, method = Sequence(Path(ds["root"]).expanduser() / s), make()
        imax = _intensity_max(ds, "semantickitti")
        scores, t = [], []
        for k in tqdm(range(seq.n if stop is None else min(stop, seq.n)), desc=f"semantickitti {s}", unit="scan"):
            _, lab, C, idx = preprocess(*seq.scan(k), **pre, intensity_max=imax)
            t0 = perf_counter()
            g = method(C)
            t.append(1e3 * (perf_counter() - t0))
            r = None if lab is None else score_scan(g[idx], lab)
            if r:
                scores.append(r)
        p, r, f = np.mean(scores, 0) if scores else (np.nan,) * 3
        rows[s] = {"precision": p, "recall": r, "f1": f, "runtime": _time(t), "frames": len(scores)}
        prf.append((p, r, f))
        times += t
    prf = np.array(prf)
    summary = {m: (float(np.nanmean(prf[:, i])), _std(prf[:, i][~np.isnan(prf[:, i])]))
               for i, m in enumerate(("precision", "recall", "f1"))}
    summary["runtime"] = _time(times)
    return {"rows": rows, "summary": summary}


def helimos(ds, pre, make, stop=None):
    root, ref, sensors = Path(ds["root"]).expanduser(), ds["reference"], ds["sensors"]
    seqs = {s: Sequence(root / s) for s in sensors}
    methods = {s: make() for s in sensors}
    imax = {s: _intensity_max(v, f"helimos {s}") for s, v in sensors.items()}
    times = {s: [] for s in sensors}
    counts = {s: np.zeros(4, np.int64) for s in sensors if s != ref}   # both, ref only, other only, neither
    offset = {s: sensors[s].get("frame_offset", 0) for s in counts}

    def voxels(s, k):
        """World voxels (sorted keys, ground bool) of scan ``k`` of sensor ``s``."""
        P, lab, C, idx = preprocess(*seqs[s].scan(k), **pre, intensity_max=imax[s])
        t0 = perf_counter()
        g = methods[s](C)[idx]
        times[s].append(1e3 * (perf_counter() - t0))
        T = seqs[s].pose(k)
        ijk = np.floor((P[:, :3] @ T[:3, :3].T + T[:3, 3]) / ds["world_voxel"]).astype(np.int64) + (1 << 20)
        u, inv = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
        mov = np.zeros(len(P), bool) if lab is None else lab >= MOVING
        n, ng, nm = (np.bincount(inv, weights=w, minlength=len(u)) for w in (np.ones(len(P)), g, mov))
        keep = nm == 0                     # a voxel holding a moving point is out
        return u[keep], (ng / n)[keep] >= 0.5     # majority label

    end = seqs[ref].n if stop is None else min(stop, seqs[ref].n)
    for ko in tqdm(range(end), desc="helimos", unit="scan"):
        pairs = [(x, ko + offset[x]) for x in counts]
        pairs = [(x, kx) for x, kx in pairs if ko < seqs[x].n and 0 <= kx < seqs[x].n]
        if not pairs:
            continue
        ur, lr = voxels(ref, ko)
        for x, kx in pairs:
            ux, lx = voxels(x, kx)
            _, ir, ix = np.intersect1d(ur, ux, assume_unique=True, return_indices=True)
            a, b = lr[ir], lx[ix]
            counts[x] += (np.sum(a & b), np.sum(a & ~b), np.sum(~a & b), np.sum(~a & ~b))

    rows = {}
    for s in sensors:
        row = {"runtime": _time(times[s]), "frames": len(times[s])}
        if s != ref:
            c = counts[s]
            row["iou"] = 100 * c[0] / c[:3].sum() if c[:3].sum() else np.nan
            row["agreement"] = 100 * (c[0] + c[3]) / c.sum() if c.sum() else np.nan
        rows[s] = row
    summary = {m: float(np.mean([r[m] for r in rows.values() if m in r])) for m in ("iou", "agreement")}
    summary["runtime"] = _time(sum(times.values(), []))
    return {"rows": rows, "summary": summary}


#: dataset name -> (protocol, its metrics)
PROTOCOLS = {"semantickitti": (semantickitti, ("precision", "recall", "f1", "runtime")),
             "helimos": (helimos, ("iou", "agreement", "runtime"))}


if __name__ == "__main__":
    from data import voxelize
    lab = np.array([40, 40, 70, 0, 10])                   # ground, ground, vegetation, unlabeled, car
    pred = np.array([1, 0, 1, 1, 1], bool)                # tp, fn, (not scored), (not scored), fp
    assert score_scan(pred, lab) == (50.0, 50.0, 50.0)
    assert score_scan(np.zeros(5, bool), lab) is None
    C, idx = voxelize(np.array([[0, 0, 0, 1], [0.05, 0, 0, 3], [1, 0, 0, 5.]]), 0.1)
    assert idx.tolist() == [0, 0, 1] and np.allclose(C, [[0.025, 0, 0, 2], [1, 0, 0, 5]])
    P, _, C, idx = preprocess(np.array([[1, 0, 0, 0], [10, 0, 5, 0], [100, 0, 0, 0.]]), None, 3.0, 80.0, 0.1, 1.0)
    assert len(P) == 1 and idx.tolist() == [0]            # the near and the far return are cropped
    I = np.array([[5 + i, 0, 0, v] for i, v in enumerate((51., 255., 400.))])
    assert np.allclose(preprocess(I, None, 3.0, 80.0, 0, 255.)[0][:, 3], (0.2, 1.0, 1.0))   # / full scale, clipped
    assert np.allclose(preprocess(I, None, 3.0, 80.0, 0, None)[0][:, 3], (51., 255., 400.))   # raw
    print("ok")
