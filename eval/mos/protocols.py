"""The MOS protocol: which scans a method runs and which are scored, and the moving-class IoU of
its masks.

Scored scans are the labelled ones (SemanticKITTI: every scan of the sequence; HeLiMOS: the
labelled scans of ``split``).  A method is run fresh on every range of ``scan_ranges`` -- the
sequence for SemanticKITTI, each contiguous chunk of the split started ``warmup`` scans earlier
for HeLiMOS -- and only the scored scans of a range are labelled and scored.  The IoU is the
official one: the confusion (tp, fp, fn) summed over the scored scans, unlabeled / outlier (0, 1)
ignored, 251 and above moving.  A mask is over the preprocessed scan's centroids; each raw
cropped point is scored with its voxel's label.

``python protocols.py`` runs a self-check on toy data.
"""
from pathlib import Path

import numpy as np

from data import load_mask, preprocess, scan_ranges

#: SemanticKITTI-MOS / HeLiMOS moving labels are 251 and above
MOVING = 251
#: unlabeled, outlier
IGNORE = (0, 1)


def plan(name, ds, seq, stop=None):
    """``(ranges, scored)`` of one sequence / sensor: the scan ranges a method is run on and the
    scans scored.  ``stop``: only scans below it (smoke runs)."""
    end = seq.n if stop is None else min(stop, seq.n)
    labelled = [k for k in seq.labelled() if k < end]
    if name == "semantickitti":
        return [(0, end)], labelled
    split = ds.get("split", "test")
    if split == "all":
        frames = set(labelled)
    else:
        listed = np.loadtxt(Path(ds["root"]).expanduser() / f"{split}.txt", dtype=int)
        frames = set(listed.reshape(-1).tolist()) & set(labelled)
    return scan_ranges(frames, ds.get("warmup", 80), 0, end), sorted(frames)


def confusion(pred, lab):
    """``(tp, fp, fn)`` of a bool mask over the raw points of one scan, labelled points only."""
    valid, gt = ~np.isin(lab, IGNORE), lab >= MOVING
    return (int(np.sum(pred & gt & valid)), int(np.sum(pred & ~gt & valid)),
            int(np.sum(~pred & gt & valid)))


def scores(tp, fp, fn):
    """IoU, precision, recall in %."""
    def pct(a, b):
        return 100.0 * a / b if b else float("nan")
    return {"iou": pct(tp, tp + fp + fn), "precision": pct(tp, tp + fp), "recall": pct(tp, tp + fn)}


def score(seq, mask_dir, scored, pre, bar=None):
    """``(len(scored), 3)`` int64: the (tp, fp, fn) of each scored scan against the masks in
    ``mask_dir`` (``NNNNNN.npz``).  ``bar``: a progress bar, advanced once per scan."""
    out = np.zeros((len(scored), 3), np.int64)
    for i, k in enumerate(scored):
        _, lab, C, idx = preprocess(*seq.scan(k), **pre)
        out[i] = confusion(load_mask(Path(mask_dir) / f"{k:06d}.npz", len(C))[idx], lab)
        if bar is not None:
            bar.update()
    return out


if __name__ == "__main__":
    import tempfile
    from data import save_mask
    lab = np.array([251, 251, 10, 10, 0, 1, 252])               # moving x2, static x2, ignored x2, moving
    pred = np.array([1, 0, 1, 0, 1, 1, 1], bool)                # tp, fn, fp, tn, (ignored), (ignored), tp
    assert confusion(pred, lab) == (2, 1, 1)
    s = scores(2, 1, 1)
    assert (s["iou"], s["precision"], s["recall"]) == (50.0, 100 * 2 / 3, 100 * 2 / 3)
    assert np.isnan(scores(0, 0, 0)["iou"])
    assert scan_ranges({10, 11, 12, 50, 51}, 5, 0, None) == [(5, 13), (45, 52)]
    assert scan_ranges({2, 3}, 5, 0, None) == [(0, 4)]          # the warm-up stops at the start
    m = np.array([1, 0, 1, 1, 0, 0, 1, 1, 0], bool)
    with tempfile.TemporaryDirectory() as d:
        save_mask(Path(d) / "m.npz", m)
        assert (load_mask(Path(d) / "m.npz", 9) == m).all()
    P = np.array([[1, 0, 0, 0], [10, 0, 5, 0], [100, 0, 0, 0.]])
    P, _, C, idx = preprocess(P, None, 3.0, 80.0, 0.1)
    assert len(P) == 1 and idx.tolist() == [0]                  # the near and the far return are cropped
    print("ok")
