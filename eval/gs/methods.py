"""Ground segmentation methods.

A method is built per sequence / sensor (``make()``: it may keep state between the
scans it is called on) and called with one preprocessed scan, ``(N, 4)`` float64 (x y z intensity)
in the sensor frame; it returns a bool mask ``(N,)``, True = ground.  Add a method: a class here and a
``METHODS`` entry.
"""


class GeLiFiSH:
    """GeLiFiSH's ground segmentation: each scan alone in its sensor frame, no pose; the previous scan's
    plane is its only state, so one instance per sequence / sensor.  ``prior=False`` forgets that plane before every scan, so RANSAC seeds it again (the
    ablation of the prior).  ``params``: any ``GroundConfig`` field (``cells=False``: no patches, labels
    against the plane alone), plus ``max_range`` (the segmenter's patch grid; keep it at the config's crop)."""

    def __init__(self, max_range=80.0, prior=True, **params):
        import gelifish as gf
        self.prior = prior
        self.gs = gf.GroundSegmenter(gf.GroundConfig(**params), gf.PreprocessConfig(max_range=max_range))

    def __call__(self, P):
        if not self.prior:
            self.gs.reset()
        self.gs.update(P, preprocessed=True)          # the scan is already cropped and voxelized
        return self.gs.labels(P)


METHODS = {"gelifish": GeLiFiSH}
