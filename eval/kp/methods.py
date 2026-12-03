"""The keypoint methods.

A method is a driver: ``python drivers/<name>.py JOB.json``.  The job (written by ``run.py``) names the ``method``,
``stage`` (a folder of windows, ``<id>.bin``: float32 x y z i, in the keyframe's frame), ``windows`` (the ids to run),
``out``, ``data`` (``root``, ``preprocess``, ``window``: for a driver that reads the window's scans itself) and
``opts`` (the method's config entry).  The driver writes ``<out>/<id>.txt`` (x y z score [extra columns], same frame;
an empty file if there are none) for every window, and ``<out>/timing.json`` (``{id: seconds}``: the method's own work
on that window, file I/O excluded).  Add a method: a driver and a ``METHODS`` entry.
"""

METHODS = {
    "gelifish": {"title": "GeLiFiSH KP", "driver": "drivers/gelifish_kp.py"},   # score: track log-odds
}
