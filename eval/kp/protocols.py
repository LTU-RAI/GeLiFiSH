"""The repeatability protocol: scoring one pair, summarising pairs into tables.

A pair is the same place seen from two poses: window X (scan ``i`` of the earlier session, the reference
sensor) and window Y (scan ``j`` of the later session, any sensor), each with its keypoints ``(n, 4+)``
x y z score [extra columns] in its own window frame and ``T_ba`` mapping X's frame into Y's.

  thinning  every method's keypoints first go through the same non-maximum suppression: by score (the
            driver's order where it has none), a keypoint within ``nms`` of a kept one is dropped.  Without it
            one-to-one matching would count a cluster of near-duplicates (a detector's seeds pulled to the same
            spot) as one match against many keypoints.
  overlap   the keypoints are cropped to the overlap after extraction: a keypoint counts only where the
            other view observed the spot, its position mapped into the other window's frame having a point
            of that window's cloud within ``gate``.  nX, nY: the counted keypoints of X and Y.
  matches   M: one-to-one correspondences, counted keypoints of X and Y that are each other's nearest
            neighbour and lie within ``eps``.
  r         M / min(nX, nY) (Mikolajczyk et al., IJCV 2005): the share of the sparser set found in the other.
  chance    r0: the same for nX and nY random points of each window's overlap, drawn from its cloud reduced to
            one point per ``voxel`` cell (uniform over the observed surface, not over the returns).
  kappa     (R - R0) / (1 - R0) in %, R and R0 the means of r and r0 over every pair: 0 = no better than
            keypoints placed at random at the method's own counts, 100 = every keypoint of the sparser set matched.
            Density alone raises r0 with r, so it cancels.  A pair where the method has no keypoint in the overlap
            on either side (min(nX, nY) = 0) is a miss, r = r0 = 0 (counted as ``failed``).
  ci, sd    95 % interval and standard deviation of kappa over a bootstrap of the keyframes (a keyframe's pairs
            share its window X, so they are resampled together), ``BOOT`` draws: sd is kappa's standard error.

``python protocols.py`` runs a self-check on toy data (prints ``ok``).
"""
import numpy as np
from scipy.spatial import cKDTree

BOOT = 2000


def seen(kp, T, tree, gate):
    """Rows of ``kp`` whose spot, mapped by ``T``, the cloud of ``tree`` observed (a point within ``gate``)."""
    if not len(kp):
        return np.zeros(0, bool)
    q = kp[:, :3] @ T[:3, :3].T + T[:3, 3]
    return np.isfinite(tree.query(q, distance_upper_bound=gate)[0])


def nms(kp, r):
    """``kp`` thinned: rows by score, highest first (stable), a row within ``r`` of a kept one dropped."""
    if r <= 0 or len(kp) < 2:
        return kp
    kp = kp[np.argsort(-kp[:, 3], kind="stable")]
    keep = np.ones(len(kp), bool)
    for i, nb in enumerate(cKDTree(kp[:, :3]).query_ball_point(kp[:, :3], r)):
        if keep[i]:
            keep[[j for j in nb if j > i]] = False
    return kp[keep]


def surface(cloud, voxel):
    """One point of ``cloud`` per ``voxel`` cell: the chance draws' support."""
    v = np.floor(cloud[:, :3] / voxel).astype(np.int64)
    v -= v.min(0)
    _, i = np.unique((v[:, 0] * (v[:, 1].max() + 1) + v[:, 1]) * (v[:, 2].max() + 1) + v[:, 2], return_index=True)
    return cloud[i, :3]


def mutual(A, B, eps):
    """``[M per eps]``: rows of ``A`` and ``B`` (same frame) that are each other's nearest neighbour within eps."""
    if not len(A) or not len(B):
        return [0 for _ in eps]
    d, j = cKDTree(B[:, :3]).query(A[:, :3])
    one = cKDTree(A[:, :3]).query(B[:, :3])[1][j] == np.arange(len(A))
    return [int((one & (d < e)).sum()) for e in eps]


def score_pair(sets, surfaces, trees, T_ba, metric, rng):
    """``{method: [(M, M0, nX, nY) per eps]}`` of one pair.  ``sets``: method -> (A, B), its keypoints in each
    window; ``surfaces``: (X, Y) clouds reduced by ``surface``; ``trees``: (X cloud tree, Y cloud tree)."""
    gate, eps = metric["gate"], metric["eps"]
    T_ab = np.linalg.inv(T_ba)
    to_b = lambda P: P[:, :3] @ T_ba[:3, :3].T + T_ba[:3, 3]
    SX, SY = surfaces[0][seen(surfaces[0], T_ba, trees[1], gate)], surfaces[1][seen(surfaces[1], T_ab, trees[0], gate)]
    out = {}
    for m, (A, B) in sets.items():
        A, B = A[seen(A, T_ba, trees[1], gate)], B[seen(B, T_ab, trees[0], gate)]
        R = [S[rng.choice(len(S), n, replace=n > len(S))] if len(S) else S[:0] for S, n in ((SX, len(A)), (SY, len(B)))]
        out[m] = [(M, M0, len(A), len(B)) for M, M0 in zip(mutual(to_b(A), B, eps), mutual(to_b(R[0]), R[1], eps))]
    return out


def summarize(results):
    """Pooled means.  ``results``: iterable of per-(chunk, method) dicts with ``method``, ``pairs``
    ([[sensor_b, group, i, j, dist, dyaw]]), ``stats`` ((P, E, 4) (M, M0, nX, nY)), ``kp`` and ``ms`` (per window,
    with their ``windows`` ids).  Returns ``{"rows": [...], "geometry": [...], "cost": {method: [kp per window, ms
    mean, ms std, threads]}, "cost_sensor": {method: {sensor: ms mean}}, "lane_sensor": {method: {sensor: {lane: ms
    mean}}} (a driver that splits its time: ``lanes``, {lane: ms per window}), "kp_sensor": {method: {sensor: keypoints
    per window}}, "n_sensor": {method: {sensor: windows}}}``; a row is ``{method, sensor_b, group, kappa, ci, sd, r, r0 (per eps, %), nX, nY,
    pairs, failed}``: r and r0 the means over all pairs (a pair with min(nX, nY) = 0, counted in ``failed``, as 0),
    kappa from them, ci its [lo, hi], sd its bootstrap standard deviation, nX and nY means; geometry ``{sensor_b, group, pairs, dist, dyaw}`` means."""
    acc, geo, kp, ms, thr, sen, ksen, lsen = {}, {}, {}, {}, {}, {}, {}, {}
    for r in results:
        m = r["method"]
        sb = np.array([p[0] for p in r["pairs"]])
        key = np.array([f"{r.get('route', '')}_{r.get('sensor_a', '')}_{p[2]}" for p in r["pairs"]])   # the keyframe
        grp = np.array([p[1] for p in r["pairs"]])
        st = np.asarray(r["stats"], np.float64).reshape(len(sb), -1, 4)
        kp.setdefault(m, []).extend(r.get("kp", []))
        ms.setdefault(m, []).extend(r.get("ms", []))
        thr[m] = r.get("threads", 1)
        for w, t, n in zip(r.get("windows", []), r.get("ms", []), r.get("kp", [])):
            sen.setdefault(m, {}).setdefault(w.rsplit("_", 2)[1], []).append(t)     # id: <seq>_<sensor>_<scan>
            ksen.setdefault(m, {}).setdefault(w.rsplit("_", 2)[1], []).append(n)
        for lane, v in r.get("lanes", {}).items():
            for w, t in zip(r["windows"], v):
                lsen.setdefault(m, {}).setdefault(w.rsplit("_", 2)[1], {}).setdefault(lane, []).append(t)
        for y, g in set(zip(sb.tolist(), grp.tolist())):
            sel = (sb == y) & (grp == g)
            geo.setdefault((y, g), {}).setdefault(m, []).append(np.array([p[4:6] for p in r["pairs"]], float)[sel])
            acc.setdefault((m, y, g), []).append((st[sel], key[sel]))
    rows, rng = [], np.random.default_rng(0)
    kappa = lambda R: 100 * (R[..., 0] - R[..., 1]) / (1 - R[..., 1])
    for (m, y, g), parts in acc.items():
        s = np.concatenate([p[0] for p in parts])                   # (P, E, 4)
        lo = np.minimum(s[:, 0, 2], s[:, 0, 3])
        rr = s[:, :, :2] / np.maximum(lo, 1)[:, None, None]          # (P, E, (r, r0)); lo = 0: M = M0 = 0, a miss
        R, R0 = rr.mean(0).T
        c = np.unique(np.concatenate([p[1] for p in parts]), return_inverse=True)[1]
        csum = np.zeros((c.max() + 1, *rr.shape[1:]))
        np.add.at(csum, c, rr)
        W = rng.multinomial(len(csum), np.full(len(csum), 1 / len(csum)), size=BOOT)   # keyframes drawn per replicate
        boot = kappa(np.einsum("bc,cek->bek", W, csum) / (W @ np.bincount(c))[:, None, None])
        rows.append(dict(method=m, sensor_b=y, group=g, kappa=(100 * (R - R0) / (1 - R0)).tolist(),
                         ci=np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(), sd=boot.std(0).tolist(), r=(100 * R).tolist(),
                         r0=(100 * R0).tolist(), nX=float(s[:, 0, 2].mean()), nY=float(s[:, 0, 3].mean()), pairs=len(s),
                         failed=int((lo == 0).sum())))
    geometry = []
    for (y, g), per in geo.items():
        d = np.concatenate(next(iter(per.values())))                 # the pairs are the same for every method
        geometry.append(dict(sensor_b=y, group=g, pairs=len(d), dist=float(d[:, 0].mean()), dyaw=float(d[:, 1].mean())))
    cost = {m: [float(np.mean(kp[m])) if kp[m] else float("nan"), float(np.mean(ms[m])) if ms[m] else float("nan"),
                float(np.std(ms[m], ddof=1)) if len(ms[m]) > 1 else 0.0, thr[m]] for m in kp}
    return {"rows": rows, "geometry": geometry, "cost": cost,
            "cost_sensor": {m: {y: float(np.mean(t)) for y, t in d.items()} for m, d in sen.items()},
            "lane_sensor": {m: {y: {lane: float(np.mean(t)) for lane, t in d.items()} for y, d in per.items()}
                            for m, per in lsen.items()},
            "kp_sensor": {m: {y: float(np.mean(n)) for y, n in d.items()} for m, d in ksen.items()},
            "n_sensor": {m: {y: len(t) for y, t in d.items()} for m, d in sen.items()}}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cloud = np.c_[rng.uniform(-20, 20, (40000, 2)), np.zeros(40000), np.zeros(40000)]     # a flat floor
    trees = (cKDTree(cloud[:, :3]), cKDTree(cloud[:, :3]))
    T = np.eye(4)
    assert 6300 < len(surface(cloud, 0.5)) <= 80 * 80 and len(surface(cloud[:1], 0.5)) == 1     # a few cells empty
    A = np.array([[0, 0, 0, 1], [5, 5, 0, 3], [100, 0, 0, 2.]])                          # the last one is off the floor
    B = np.array([[0.2, 0, 0, 1], [5, 5.9, 0, 3], [-9, -9, 0, 1], [-9, 9, 0, 1]])
    assert mutual(A[:2], B, [0.5, 1.0]) == [1, 2]                                       # 0.2 m and 0.9 m apart
    assert mutual(np.array([[0, 0, 0], [0.3, 0, 0]]), np.array([[0.1, 0, 0]]), [0.5]) == [1]   # one-to-one, not 2
    assert mutual(A[:0], B, [0.5]) == [0] and mutual(A, B[:0], [0.5]) == [0]
    C = np.array([[0, 0, 0, 1], [0.3, 0, 0, 2], [0.7, 0, 0, 0], [3, 0, 0, 0]])
    assert nms(C, 0.5)[:, 0].tolist() == [0.3, 3.0] and len(nms(C, 0)) == 4               # 0.3 wins, 0 and 0.7 within 0.5
    metric, S = {"gate": 1.0, "eps": [0.5]}, surface(cloud, 0.5)
    out = score_pair({"m": (A, B)}, (S, S), trees, T, metric, rng)["m"]
    assert out[0][0] == 1 and out[0][2:] == (2, 4)                                      # nX = 2: off-floor cropped
    P = np.c_[S[rng.choice(len(S), 400, replace=False)], np.zeros(400)]
    Q = np.c_[S[rng.choice(len(S), 400, replace=False)], np.zeros(400)]
    pairs = [["O", "1m", 0, 0, 1.0, 2.0]] * 30
    run = lambda X, Y: summarize([{"method": "m", "pairs": pairs, "stats": [score_pair({"m": (X, Y)}, (S, S), trees, T,
                                                                                       metric, rng)["m"] for _ in pairs]}])["rows"][0]
    same, rand = run(P, P + [0.1, 0, 0, 0]), run(P, Q)
    assert same["r"] == [100.0] and same["kappa"][0] > 90                               # all matched, far above chance
    assert rand["r"][0] > 10 and abs(rand["kappa"][0]) < 5                              # dense random: r > 0, kappa ~ 0
    res = [{"method": "m", "pairs": [["O", "1m", 0, 0, 1.0, 2.0], ["O", "1m", 1, 1, 1.4, 4.0], ["A", "1m", 0, 1, 1.0, 0.0]],
            "stats": [[[1, 0, 2, 5]], [[0, 0, 0, 3]], [[0, 0, 4, 4]]], "kp": [10, 20, 30],
            "ms": [5.0, 7.0, 1.0], "windows": ["R01_Ouster_0", "R03_Ouster_9", "R03_Avia_4"],   # (pairs, eps, (M, M0, nX, nY))
            "lanes": {"a": [2.0, 3.0, 0.5], "b": [3.0, 4.0, 0.5]}}]
    rows = {(r["sensor_b"], r["group"]): r for r in summarize(res)["rows"]}
    assert rows["O", "1m"]["r"] == [25.0] and rows["O", "1m"]["kappa"] == [25.0] and rows["O", "1m"]["failed"] == 1
    assert rows["O", "1m"]["nY"] == 4.0 and rows["A", "1m"]["r"] == [0.0]
    assert np.allclose(rows["A", "1m"]["ci"], [[0, 0]]) and rows["A", "1m"]["sd"] == [0.0]   # one keyframe: no spread
    assert 10 < rows["O", "1m"]["sd"][0] < 25                                            # 0 / 25 / 50: sd 17.7
    lo_, hi_ = rows["O", "1m"]["ci"][0]
    assert lo_ == 0 and hi_ == 50 and lo_ <= rows["O", "1m"]["kappa"][0] <= hi_          # keyframes 0 (r .5) and 1 (r 0)
    assert summarize(res)["cost_sensor"] == {"m": {"Ouster": 6.0, "Avia": 1.0}}
    assert summarize(res)["lane_sensor"] == {"m": {"Ouster": {"a": 2.5, "b": 3.5}, "Avia": {"a": 0.5, "b": 0.5}}}
    assert summarize([{k: v for k, v in res[0].items() if k != "lanes"}])["lane_sensor"] == {}      # a driver without a split
    assert summarize(res)["kp_sensor"] == {"m": {"Ouster": 15.0, "Avia": 30.0}}
    assert summarize(res)["n_sensor"] == {"m": {"Ouster": 2, "Avia": 1}}
    g = {(r["sensor_b"], r["group"]): r for r in summarize(res + [{**res[0], "pairs": res[0]["pairs"][:1],
                                                                   "stats": [[[1, 0, 2, 5]]]}])["geometry"]}
    assert g["O", "1m"]["pairs"] == 3 and abs(g["O", "1m"]["dist"] - 3.4 / 3) < 1e-9          # pooled over chunks
    print("ok")
