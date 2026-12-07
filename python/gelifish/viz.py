"""The live viewer: ``python -m gelifish.viz --seq <dir> --frames A-B``.

The rolling map as it accumulates, the ground plane fitted under it, every
keypoint track with its state -- candidate or persistent, how much evidence it
has, how repeatably the detector places it, what shape its neighbourhood has --
and the scan coloured by the GS ground and MOS moving labels.

:class:`Viewer` is a pyridescence window (the `viz` extra): an orbit camera, a
scene anchored at the first pose (float32 buffers), a play / pause / step pump,
and the ImGui panel.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from gelifish.keypoints import KeypointState

#: Point sizes, in metres (``set_point_shape(size, metric=True, ...)``): keypoints are markers and
#: hold their real-world size as you zoom, the clouds are texture.
KP_SIZE = 0.33
CLOUD_SIZE = 0.1
MAP_SIZE = 0.05
#: The scan is labelled at full resolution, then drawn one point per voxel of this size.
CUR_VOXEL = 0.5
TRAJ_COLOR = (1.00, 0.85, 0.10, 1.0)
#: Black, not grey: the scan is grey-coded by height and a grey background takes the ramp's bottom.
BG_COLOR = (0.0, 0.0, 0.0, 1.0)
#: The pose triad, drawn as `glk.Lines` (a real thickness): short enough not to spear the scan.
AXIS_LENGTH = 3.0
AXIS_THICKNESS = 0.25

#: Colour tables, interpolated between anchors: matplotlib's viridis (32) and turbo (16), sampled
#: and written out (no matplotlib in the viz extra), and a grey ramp lifted off black so low points
#: stay visible and stopped short of white so the markers keep it.
_VIRIDIS = np.array([
    [ 68,   1,  84], [ 71,  13,  96], [ 72,  24, 106], [ 72,  35, 116],
    [ 71,  46, 124], [ 69,  56, 130], [ 66,  65, 134], [ 62,  74, 137],
    [ 58,  84, 140], [ 54,  93, 141], [ 50, 101, 142], [ 46, 109, 142],
    [ 43, 117, 142], [ 40, 125, 142], [ 37, 132, 142], [ 34, 140, 141],
    [ 31, 148, 140], [ 30, 156, 137], [ 32, 163, 134], [ 37, 171, 130],
    [ 46, 179, 124], [ 58, 186, 118], [ 72, 193, 110], [ 88, 199, 101],
    [108, 205,  90], [127, 211,  78], [147, 215,  65], [168, 219,  52],
    [192, 223,  37], [213, 226,  26], [234, 229,  26], [253, 231,  37],
], dtype=np.float32)
_TURBO = np.array([
    [ 48,  18,  59], [ 65,  67, 167], [ 71, 113, 233], [ 62, 155, 254],
    [ 34, 197, 226], [ 26, 228, 182], [ 70, 248, 132], [136, 255,  78],
    [185, 246,  53], [225, 221,  55], [250, 186,  57], [253, 141,  39],
    [240,  91,  18], [214,  53,   6], [175,  24,   1], [122,   4,   3],
], dtype=np.float32)
_GREY = np.linspace(60.0, 210.0, 16)[:, None].repeat(3, axis=1).astype(np.float32)


@contextlib.contextmanager
def _muted_stderr():
    """Silence fd 2, C++ writes included, for the duration of the block."""
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        sys.stderr.flush()
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _import_pyridescence():
    """pyridescence's three modules (its import prints a C++ deprecation warning on fd 2, muted)."""
    try:
        with _muted_stderr():
            from pyridescence import glk, guik, imgui
    except ModuleNotFoundError as exc:  # pragma: no cover - install-dependent
        raise ModuleNotFoundError("the live viewer needs pyridescence: "
                                  'pip install --no-build-isolation "./python[viz]"') from exc
    return glk, guik, imgui


def _to_world(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    R = np.asarray(pose[:3, :3], dtype=np.float32)
    t = np.asarray(pose[:3, 3], dtype=np.float32)
    return (np.asarray(points, dtype=np.float32) @ R.T) + t


def _ramp(norm: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Look ``norm`` (in 0..1) up in ``lut``, interpolating between anchors."""
    x = np.clip(norm, 0.0, 1.0) * (len(lut) - 1)
    lo_i = np.floor(x).astype(np.int32)
    hi_i = np.minimum(lo_i + 1, len(lut) - 1)
    frac = (x - lo_i)[..., None]
    return lut[lo_i] * (1.0 - frac) + lut[hi_i] * frac


def _height_colors(points: np.ndarray, lut: np.ndarray, span: tuple | None = None) -> np.ndarray:
    """(m, 4) float32 RGBA coding each point's height through ``lut``; ``span`` pins the range."""
    z = np.asarray(points, dtype=np.float64)[:, 2]
    if span is None:
        span = (float(z.min()), float(z.max())) if z.size else (0.0, 1.0)
    lo, hi = span
    norm = np.zeros_like(z) if hi <= lo else (z - lo) / (hi - lo)
    rgba = np.ones((len(z), 4), dtype=np.float32)
    rgba[:, :3] = _ramp(norm, lut) / 255.0
    return rgba

#: Track colour by shape class -- the same three classes the tokenizer bins
#: into, so a colour here names a sub-bin there.
SHAPE_COLOR = {"linear": (0.20, 0.85, 0.95), "planar": (0.35, 0.90, 0.40),
               "scatter": (0.95, 0.60, 0.20)}
#: Candidates are drawn through, not hidden: a track that never turns persistent is
#: as informative as one that does, and hiding it makes spawning invisible.
CANDIDATE_ALPHA = 0.30
#: The floor of the log-odds brightness ramp.  Zero would make a fresh spawn
#: black, i.e. indistinguishable from not being drawn at all.
LOGODDS_FLOOR = 0.25

#: Colour modes.  Points (the scan, the buffer) are coded by height through a ramp or drawn flat;
#: keypoints by shape class (brightness = evidence), height, evidence alone, or flat.
POINT_MODES = ("grey", "viridis", "turbo", "flat")
KP_MODES = ("shape", "height", "evidence", "flat")
#: The covariance the ellipsoids draw: `Sigma_pos`, the standard error of the position (centimetres
#: to decimetres, shrinks with the hits), or `Sigma_support`, the spread of the points behind the
#: latest detection (decimetres across).
COV_MODES = ("position", "support")
_RAMPS = {"grey": _GREY, "viridis": _VIRIDIS, "turbo": _TURBO}
SCAN_FLAT = (0.80, 0.80, 0.80, 1.0)
KP_FLAT = (1.0, 1.0, 1.0, 1.0)

#: The panel's settings, kept between runs.  Written on exit, read on start.
SETTINGS = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "gelifish" / "viz.json"
_SAVED = ("_show_buffer", "_show_scan", "_show_ground", "_show_ground_labels", "_show_moving",
          "_show_kp", "_show_candidates", "_show_cov", "_cov_mode", "_follow", "_fps_cap", "_sigma",
          "_kp_size", "_scan_size", "_buffer_size", "_scan_color", "_buffer_color", "_kp_color")
_CHOICES = {"_scan_color": POINT_MODES, "_buffer_color": POINT_MODES, "_kp_color": KP_MODES,
            "_cov_mode": COV_MODES}

GROUND_COLOR = (0.30, 0.30, 0.38, 1.0)
#: Scan points the estimator labels ground (GS, SemanticKITTI's road purple)
#: / moving (MOS), over the grey height ramp the rest of the scan keeps.  Only the
#: current scan carries labels; the map (buffer) is drawn plain.
GROUND_LABEL_COLOR = (1.0, 0.0, 1.0, 1.0)
MOVING_COLOR = (1.0, 0.15, 0.15, 1.0)
MAP_COLOR = (0.45, 0.45, 0.5, 1.0)
#: Ground scan points are drawn this fraction of the scan's point size, so the road does not
#: hide what stands on it.
GROUND_SCALE = 0.7
#: Label bits, per point.
GROUND, MOVING = 1, 2
GROUND_THICKNESS = 0.04
COV_THICKNESS = 0.05
#: Keypoint-covariance ellipsoid resolution.  Sixteen segments is a circle at
#: the size these are drawn and an eighth of the vertices of a smooth one.
COV_SEGMENTS = 16


def _keys(Q: np.ndarray, size: float) -> np.ndarray:
    """Packed int64 voxel keys of ``Q`` on a ``size`` grid, 21 bits per axis
    (+-1e6 voxels around the frame's origin: the sensor, or the viewer's anchor)."""
    ijk = np.floor(Q / size).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _vox_or(Q: np.ndarray, lab: np.ndarray, size: float):
    """Occupied ``size`` voxels of ``Q``: sorted keys, the index of each voxel's
    first point (base's ``_voxel`` keeps the first too) and the OR of its labels."""
    key, first, inv = np.unique(_keys(Q, size), return_index=True, return_inverse=True)
    out = np.zeros(len(key), dtype=np.uint8)
    np.bitwise_or.at(out, inv, lab)
    return key, first, out


def _point_colors(P: np.ndarray, mode: str, flat, span=None) -> np.ndarray:
    """``(n, 4)`` RGBA of ``P`` by colour ``mode``: height through a ramp, or one flat colour."""
    if mode == "flat":
        return np.tile(np.asarray(flat, dtype=np.float32), (len(P), 1))
    return _height_colors(P, _RAMPS[mode], span)


def _shape_colors(Sigma_shape, shape_ok, n_shape) -> np.ndarray:
    """``(K, 3)`` RGB by geometry cue: an untrustworthy neighbourhood is scatter, then
    linearity ``(l2 - l1) / l2`` > 0.6 is linear, then planarity ``(l1 - l0) / l2`` > 0.5
    is planar (``l0 <= l1 <= l2`` the eigenvalues of ``Sigma_shape``)."""
    lam = np.linalg.eigvalsh(np.asarray(Sigma_shape, dtype=np.float64))
    l0, l1, l2 = lam[:, 0], lam[:, 1], lam[:, 2]
    big = l2 > 1e-12
    linearity = np.where(big, (l2 - l1) / np.where(big, l2, 1.0), 0.0)
    planarity = np.where(big, (l1 - l0) / np.where(big, l2, 1.0), 0.0)

    trusted = np.asarray(shape_ok, dtype=bool) & (np.asarray(n_shape) > 0)
    out = np.tile(np.asarray(SHAPE_COLOR["scatter"], dtype=np.float32), (len(lam), 1))
    out[trusted & (planarity > 0.5)] = SHAPE_COLOR["planar"]
    out[trusted & (linearity > 0.6)] = SHAPE_COLOR["linear"]
    return out


def ellipsoid_lines(mu: np.ndarray, S: np.ndarray, k: float = 3.0,
                    segments: int = COV_SEGMENTS) -> np.ndarray:
    """``(K, 6*segments, 3)`` line-segment pairs: three rings per covariance.

    One ring in each principal plane of ``S``, at ``k`` standard deviations --
    the cheapest drawing that still shows an ellipsoid's orientation, which a
    sphere at the mean radius would throw away.  Returned as consecutive vertex
    pairs, which is what ``glk.Lines`` draws.
    """
    mu = np.asarray(mu, dtype=np.float64).reshape(-1, 3)
    S = np.asarray(S, dtype=np.float64).reshape(-1, 3, 3)
    if len(mu) == 0:
        return np.zeros((0, 6 * segments, 3))

    w, V = np.linalg.eigh(S)                       # columns of V are the axes
    r = k * np.sqrt(np.clip(w, 0.0, None))         # (K, 3) semi-axes

    t = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    ring = np.zeros((3, segments, 3))              # unit rings, eigen frame
    ring[0, :, 0], ring[0, :, 1] = c, s
    ring[1, :, 1], ring[1, :, 2] = c, s
    ring[2, :, 2], ring[2, :, 0] = c, s

    P = ring[None] * r[:, None, None, :]           # (K, 3, segments, 3)
    P = np.einsum("kij,krsj->krsi", V, P) + mu[:, None, None, :]
    return np.stack([P, np.roll(P, -1, axis=2)], axis=3).reshape(len(mu), -1, 3)


class Viewer:
    """A window that shows the pipeline's map, tracks and labels as they are built."""

    def __init__(self, est, *, sigma: float | None = None, title: str = "gelifish") -> None:
        self._glk, self._guik, self._imgui = _import_pyridescence()
        self._viewer = self._guik.LightViewer.instance(title=title)
        self._viewer.use_orbit_camera_control(200.0)
        self._viewer.set_clear_color(np.array(BG_COLOR, dtype=np.float32))
        self._viewer.disable_xy_grid()      # the default grid sits at the anchor, under the first scan
        # Paused on the first scan: the window opens with it drawn and waits, so the camera can be
        # placed before the sequence runs.
        self._playing = self._step = False
        self._fps_cap = 0.0                 # 0 = unthrottled
        self._last_frame_at = 0.0
        self._index = 0
        self._show_kp = self._show_scan = self._follow = True
        self._axis_drawable = None
        #: Scene anchor (the first pose), subtracted before anything is drawn: the buffers are
        #: float32, which cannot hold large world coordinates to the centimetre.
        self._origin = None
        self._viewer.register_ui_callback("gelifish", self._ui)
        self._est = est

        self._traj: list = []
        self._report = None
        self._stamp = 0.0
        #: Ellipsoid scale in standard deviations of the covariance `_cov_mode` picks.
        self._sigma = 3.0
        self._cov_mode = COV_MODES[0]
        self._show_buffer = True
        self._show_ground = True
        self._show_cov = True
        self._n_drawn = (0, 0)
        self._show_candidates = True
        self._ground_cell = 1.0
        self._buffer_stride = 2
        self._show_ground_labels = True
        self._show_moving = True            # needs mos.enabled
        self._n_labels = (0, 0)             # ground, moving points this scan
        self._kp_size, self._scan_size, self._buffer_size = KP_SIZE, CLOUD_SIZE, MAP_SIZE
        self._scan_color, self._buffer_color, self._kp_color = "grey", "flat", "shape"

        # What the last frame drew from, so a changed knob can redraw it while paused.
        self._dirty = False
        self._lab = self._T_ws = self._span = None

        self._load_settings()
        if sigma is not None:                # the command line wins over the saved panel
            self._sigma = float(sigma)
        atexit.register(self.save_settings)

    # -- settings ----------------------------------------------------------

    def _load_settings(self) -> None:
        try:
            saved = json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            return
        for k in _SAVED:
            v = saved.get(k)
            if type(v) is type(getattr(self, k)) and v in _CHOICES.get(k, (v,)):
                setattr(self, k, v)

    def save_settings(self) -> None:
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({k: getattr(self, k) for k in _SAVED}, indent=1))
        except OSError:
            pass

    # -- window ------------------------------------------------------------

    def _anchor(self, pose_or_point) -> None:
        """Fix the scene anchor, once, on the first thing that has a position."""
        if self._origin is None:
            p = np.asarray(pose_or_point, dtype=np.float64)
            self._origin = (p[:3, 3] if p.shape == (4, 4) else p[:3]).copy()

    def _local(self, points: np.ndarray) -> np.ndarray:
        """World points, moved next to the anchor so float32 can hold them."""
        return np.ascontiguousarray(np.asarray(points, dtype=np.float64) - self._origin,
                                    dtype=np.float32)

    def closed(self) -> bool:
        return not self._viewer.ok()

    def _axis(self):
        """A pose triad with a real thickness, in the pose's own frame."""
        if self._axis_drawable is None:
            L = AXIS_LENGTH
            verts = np.array([[0, 0, 0], [L, 0, 0], [0, 0, 0], [0, L, 0], [0, 0, 0], [0, 0, L]],
                             dtype=np.float32)
            cols = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1],
                             [0, 0.45, 1, 1], [0, 0.45, 1, 1]], dtype=np.float32)
            self._axis_drawable = self._glk.Lines(AXIS_THICKNESS, verts, cols)
        return self._axis_drawable

    def finish(self) -> None:
        """Hold the window open until it is closed, so the result stays up."""
        self._playing = False
        while self._viewer.spin_once():
            pass

    def _pump(self) -> None:
        """Render, and honour pause / step / the speed cap."""
        if self._fps_cap > 0.0:
            wait = 1.0 / self._fps_cap - (time.perf_counter() - self._last_frame_at)
            deadline = time.perf_counter() + max(0.0, wait)
            while time.perf_counter() < deadline and self._viewer.spin_once():
                pass
        self._last_frame_at = time.perf_counter()
        if not self._viewer.spin_once():
            return
        while not self._playing and not self._step:
            if not self._viewer.spin_once():
                return
        self._step = False

    # -- drawing -----------------------------------------------------------

    def _lines(self, name: str, segments: np.ndarray, rgba: np.ndarray,
               thickness: float) -> None:
        """One `glk.Lines` drawable from consecutive vertex pairs."""
        if not len(segments):
            self._viewer.remove_drawable(name)
            return
        self._viewer.update_drawable(
            name,
            self._glk.Lines(thickness,
                            np.ascontiguousarray(segments, dtype=np.float32),
                            np.ascontiguousarray(rgba, dtype=np.float32)),
            self._guik.VertexColor())

    def _draw_tracks(self) -> None:
        """Every track, coloured by shape class and state.

        Reads the estimator's arrays: one dataclass per track on a
        few-thousand-track map would cost more than the scan update itself.
        Base's `_draw_colored` cannot serve here either -- it codes height, and
        the point of this panel is that the estimator knows more about a
        keypoint than where it is.
        """
        t = self._est.keypoints.track_arrays()
        mu_local = t["mu"]
        if not len(mu_local):
            self._viewer.remove_drawable("kp/mu")
            self._viewer.remove_drawable("kp/cov")
            return

        persistent = t["state"] == int(KeypointState.PERSISTENT)
        keep = persistent if not self._show_candidates else np.ones(len(mu_local), bool)
        if not keep.any():
            self._viewer.remove_drawable("kp/mu")
            self._viewer.remove_drawable("kp/cov")
            return

        mu = self._local(self._est.to_world(mu_local[keep]))
        tau = max(float(self._est.cfg.keypoints.tau_logodds), 1e-9)
        evidence = t["logodds"][keep] / tau
        if self._kp_color == "height":
            rgba = _height_colors(mu, _TURBO, self._span)
        elif self._kp_color == "evidence":
            rgba = np.ones((len(mu), 4), dtype=np.float32)
            rgba[:, :3] = _ramp(evidence, _TURBO) / 255.0
        elif self._kp_color == "flat":
            rgba = np.tile(np.asarray(KP_FLAT, dtype=np.float32), (len(mu), 1))
        else:
            rgba = np.ones((len(mu), 4), dtype=np.float32)
            rgba[:, :3] = _shape_colors(t["Sigma_shape"][keep], t["shape_ok"][keep],
                                        t["n_shape"][keep])
            # Brightness carries the evidence: an almost-persistent track reads
            # brighter than a fresh spawn, so the test is visible as it happens.
            ramp = np.clip(evidence, LOGODDS_FLOOR, 1.0)
            rgba[:, :3] *= ramp.astype(np.float32)[:, None]
        rgba[~persistent[keep], 3] = CANDIDATE_ALPHA

        self._viewer.update_drawable(
            "kp/mu", self._glk.create_pointcloud_buffer(mu, rgba),
            self._guik.VertexColor().set_point_shape(self._kp_size, True, True))

        if not self._show_cov:
            self._viewer.remove_drawable("kp/cov")
            return
        # Ellipsoids only for the tracks still in the buffer.  A retired
        # track's covariance stopped changing when it left, so its
        # wireframe says nothing new -- and drawing every one of them, 96 line
        # vertices each re-uploaded per scan, is what made a long run crawl.
        # The keypoints themselves are all still drawn, as points.
        alive = t["alive"][keep]
        if not alive.any():
            self._viewer.remove_drawable("kp/cov")
            self._n_drawn = (int(keep.sum()), 0)
            return
        # No rotation: local = world.
        S = t["Sigma_pos" if self._cov_mode == "position" else "Sigma_support"][keep][alive]
        segs = ellipsoid_lines(mu[alive], S, self._sigma)
        self._lines("kp/cov", segs.reshape(-1, 3),
                    np.repeat(rgba[alive], segs.shape[1], axis=0), COV_THICKNESS)
        self._n_drawn = (int(keep.sum()), int(alive.sum()))

    def _draw_ground(self) -> None:
        """The fitted plane as a wireframe over the footprint it is supported on."""
        verts, faces = self._est.ground_patch_world(self._ground_cell)
        if not len(faces):
            self._viewer.remove_drawable("ground/wire")
            return
        edges = self._local(verts)[faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)]
        rgba = np.tile(np.asarray(GROUND_COLOR, dtype=np.float32),
                       (edges.reshape(-1, 3).shape[0], 1))
        self._lines("ground/wire", edges.reshape(-1, 3), rgba, GROUND_THICKNESS)

    # -- the stream hook ---------------------------------------------------

    def on_frame(self, report, stamp: float, T_ws: np.ndarray) -> bool:
        """Draw one pipeline update.  ``False`` once the window is closed."""
        if self.closed():
            return False
        T_ws = np.asarray(T_ws, dtype=np.float64)
        self._anchor(T_ws)
        self._report, self._stamp = report, stamp
        self._index += 1
        self._traj.append(T_ws[:3, 3].copy())
        self._T_ws = T_ws

        # Labelled at full resolution: region growing on CUR_VOXEL points
        # fragments and misses ~37 % of the moving voxels.
        self._lab = self._labels()
        self._draw()

        local_pose = T_ws.copy()
        local_pose[:3, 3] -= self._origin
        self._viewer.update_drawable("cur/pose", self._axis(),
                                     self._guik.VertexColor(local_pose.astype(np.float32)))

        path = self._local(np.asarray(self._traj))
        if len(path) > 1:
            self._viewer.update_thin_lines(
                "traj/line", path, line_strip=True,
                shader_setting=self._guik.FlatColor(*TRAJ_COLOR))

        if self._follow:
            self._viewer.lookat(path[-1])
        self._pump()
        return not self.closed()

    def _draw(self) -> None:
        """Buffer, scan, tracks and ground of the last frame, under the current knobs."""
        points, lab, T_ws = self._est.scan, self._lab, self._T_ws     # the scan every lane read

        # Replaced in place: the buffer is ROI-bounded and rolls, so this is a
        # fixed re-upload, not a growing map.
        buf = self._local(self._est.buffer_world(self._buffer_stride))
        if self._show_buffer and len(buf):
            rgba = _point_colors(buf, self._buffer_color, MAP_COLOR)
            self._viewer.update_drawable(
                "map/buffer", self._glk.create_pointcloud_buffer(np.ascontiguousarray(buf), rgba),
                self._guik.VertexColor().set_point_shape(self._buffer_size, True, False))
        else:
            self._viewer.remove_drawable("map/buffer")

        _, first, vox_lab = _vox_or(np.asarray(points, dtype=np.float32), lab, CUR_VOXEL)
        scan = self._local(_to_world(np.asarray(points)[first], T_ws))
        self._span = (float(scan[:, 2].min()), float(scan[:, 2].max())) if len(scan) else None
        if self._show_scan and len(scan):
            rgba = _point_colors(scan, self._scan_color, SCAN_FLAT, self._span)
            self._paint(rgba, vox_lab, GROUND_LABEL_COLOR, MOVING_COLOR)
            g = np.all(rgba == np.float32(GROUND_LABEL_COLOR), axis=1)
            for name, sel, size in (("cur/scan", ~g, self._scan_size),
                                    ("cur/ground", g, self._scan_size * GROUND_SCALE)):
                if sel.any():
                    self._viewer.update_drawable(
                        name, self._glk.create_pointcloud_buffer(
                            np.ascontiguousarray(scan[sel]), rgba[sel]),
                        self._guik.VertexColor().set_point_shape(size, True, True))
                else:
                    self._viewer.remove_drawable(name)
        else:
            self._viewer.remove_drawable("cur/scan")
            self._viewer.remove_drawable("cur/ground")

        if self._show_kp and self._est.keypoints is not None:
            self._draw_tracks()
        else:
            self._viewer.remove_drawable("kp/mu")
            self._viewer.remove_drawable("kp/cov")
        if self._show_ground:
            self._draw_ground()
        else:
            self._viewer.remove_drawable("ground/wire")

    def _labels(self) -> np.ndarray:
        """GROUND | MOVING bits of every scan point."""
        g = self._est.ground_labels()
        m = (self._est.moving_labels() if self._est.cfg.mos.enabled
             else np.zeros_like(g))
        self._n_labels = (int(g.sum()), int(m.sum()))
        return g.astype(np.uint8) | (m.astype(np.uint8) << 1)

    def _paint(self, rgba: np.ndarray, lab: np.ndarray, ground, moving) -> None:
        """Ground, then moving, over ``rgba``, per toggle."""
        if self._show_ground_labels:
            rgba[(lab & GROUND) > 0] = ground
        if self._show_moving:
            rgba[(lab & MOVING) > 0] = moving

    # -- ui ----------------------------------------------------------------

    #: The `KeypointReport` counters worth a row, in the order a scan visits them.
    COUNTERS = (("detections", "n_detections"), ("novel", "n_novel_detections"),
                ("matched", "n_matched"), ("spawned", "n_spawned"),
                ("missed", "n_missed"), ("active", "n_active"),
                ("dropped", "n_dropped"), ("tracks", "n_tracks"),
                ("persistent", "n_persistent"), ("buffer pts", "n_buffer_points"))

    def _checkbox(self, label: str, attr: str) -> None:
        changed, v = self._imgui.checkbox(label, getattr(self, attr))
        setattr(self, attr, v)
        self._dirty |= changed

    def _slider(self, label: str, attr: str, lo: float, hi: float, fmt: str) -> None:
        changed, v = self._imgui.slider_float(label, getattr(self, attr), lo, hi, fmt)
        setattr(self, attr, v)
        self._dirty |= changed

    def _combo(self, label: str, attr: str, modes: tuple) -> None:
        changed, i = self._imgui.combo(label, modes.index(getattr(self, attr)), list(modes))
        setattr(self, attr, modes[i])
        self._dirty |= changed

    def _ui(self) -> None:
        imgui = self._imgui
        r = self._report
        imgui.text(f"scan {self._index}   t {self._stamp:.3f}")
        imgui.text(f"tracks drawn {self._n_drawn[0]}   alive {self._n_drawn[1]}")
        imgui.text(f"update {getattr(r, 'dt_ms', 0.0):.1f} ms   "
                   f"ground z {getattr(r, 'ground_z', 0.0):+.2f} m")
        imgui.separator()

        if imgui.button("pause" if self._playing else "play"):
            self._playing = not self._playing
        imgui.same_line()
        if imgui.button("step"):
            self._step = True
        imgui.same_line()
        if imgui.button("close"):
            self._viewer.close()
        _, self._fps_cap = imgui.slider_float("fps (0 = free)", self._fps_cap,
                                              0.0, 60.0, "%.0f")
        imgui.separator()

        chk, sld, cmb = self._checkbox, self._slider, self._combo
        chk("buffer", "_show_buffer")
        imgui.same_line()
        chk("scan", "_show_scan")
        imgui.same_line()
        chk("ground", "_show_ground")
        chk("ground labels", "_show_ground_labels")
        imgui.same_line()
        chk("moving" if self._est.cfg.mos.enabled else "moving (mos off)", "_show_moving")
        imgui.text(f"labelled  ground {self._n_labels[0]}   moving {self._n_labels[1]}")
        chk("keypoints", "_show_kp")
        imgui.same_line()
        chk("candidates", "_show_candidates")
        imgui.same_line()
        chk("ellipsoids", "_show_cov")
        _, self._follow = imgui.checkbox("follow", self._follow)
        cmb("covariance", "_cov_mode", COV_MODES)
        sld("sigma", "_sigma", 1.0, 20.0, "%.0f")
        imgui.separator()

        sld("keypoint size", "_kp_size", 0.05, 1.0, "%.2f")
        sld("scan size", "_scan_size", 0.02, 0.3, "%.3f")
        sld("buffer size", "_buffer_size", 0.01, 0.2, "%.3f")
        cmb("keypoint color", "_kp_color", KP_MODES)
        cmb("scan color", "_scan_color", POINT_MODES)
        cmb("buffer color", "_buffer_color", POINT_MODES)
        # A knob moved while paused redraws the frame on screen; while playing the next frame does.
        if self._dirty and not self._playing and self._lab is not None:
            self._draw()
        self._dirty = False
        imgui.separator()

        kr = getattr(r, "keypoints", None)
        for label, attr in self.COUNTERS:
            imgui.text(f"{label:<11}{getattr(kr, attr, 0):>8}")


def main(argv=None) -> None:
    """A fresh pipeline over ``--frames A-B`` (B inclusive, open end allowed) of a
    SemanticKITTI-layout sequence (SemanticKITTI, HeLiMOS) or a raw HeLiPR
    ``<Seq>/Deskewed_LiDAR/<Sensor>``, drawn as it runs."""
    import argparse
    from pathlib import Path

    from gelifish import config
    from gelifish.io import Sequence
    from gelifish.pipeline import Gelifish, Scan
    from tqdm import tqdm

    ap = argparse.ArgumentParser(description="gelifish live viewer")
    ap.add_argument("--seq", type=Path, required=True,
                    help="sequence directory (velodyne/, poses.txt), or HeLiPR <Seq>/Deskewed_LiDAR/<Sensor>")
    ap.add_argument("--frames", default="0-", help="A-B, e.g. 3990-4500 or 3990-")
    ap.add_argument("--sigma", type=float, default=None,
                    help="covariance ellipsoids at this many standard deviations "
                         "(default: the panel's saved value, else 3)")
    ap.add_argument("--log-every", type=int, default=10,
                    help="print the pipeline's summary line every N scans (0 = never)")
    config.add_args(ap)
    a = ap.parse_args(argv)
    lo, _, hi = a.frames.partition("-")
    start, stop = int(lo or 0), int(hi) + 1 if hi else None
    est = Gelifish(config.from_args(a))
    seq = Sequence(a.seq)
    v = Viewer(est, sigma=a.sigma, title=f"gelifish -- {seq.dir.name} {a.frames}")
    bar = tqdm(total=max(0, min(stop or len(seq), len(seq)) - start), unit="scan")
    for _k, P, T, stamp, _lab in seq.frames(start, stop):
        bar.update()
        if len(P) < 3:
            continue
        report = est.update(Scan(points=P, T_ws=T, stamp=stamp))
        if a.log_every and report.scan_index % a.log_every == 0:
            bar.write(est.summary())
        if v.on_frame(report, stamp, T) is False:
            break
    bar.close()
    v.finish()


if __name__ == "__main__":
    main()
