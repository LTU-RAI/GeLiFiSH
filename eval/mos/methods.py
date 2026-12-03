"""The MOS methods.

A method is a driver: ``<python> drivers/<name>.py JOB.json``.  The job (written by ``run.py``) names the
sequence, the scan ranges to run, the scored scans, the preprocessing, the variants and the device; the
driver writes ``<out>/<variant>/NNNNNN.npz`` (``data.save_mask``) for every scored scan and variant, and
``<out>/timing.json`` (``{"seconds", "scans"}``: the method's own wall time over the scans it ran, warm-up
included, scoring excluded).  Add a method: a driver and a ``METHODS`` entry.

``variants`` maps the config's name to the driver's output folder; ``learned``: trained on SemanticKITTI,
so the config's ``learned_sequences`` apply there.
"""

METHODS = {
    "gelifish": {"title": "GeLiFiSH", "driver": "drivers/gelifish_mos.py", "learned": False,
                 "variants": {"online": "online", "delayed": "delayed"}, "devices": ("cpu",)},
}
