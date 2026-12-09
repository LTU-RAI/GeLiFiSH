"""The live viewer: ``python -m gelifish.viz --seq <dir> --frames A-B`` (``gelifish.run --viz``).

The rolling map as it accumulates, the ground plane fitted under it, every
keypoint track with its state -- candidate or persistent, how much evidence it
has, how repeatably the detector places it, what shape its neighbourhood has --
and the scan coloured by the GS ground and MOS moving labels.

A fixed layout around the 3D view, in phi-SLAM's theme (InLiERpp's viewer, which subclasses this
one, keeps the same):

* the menu bar: every setting in its menus -- "Playback" (the fps cap, close), "Layers" (the map,
  scan, ground, labels, keypoints, camera follow), "Display" (covariance, sizes, colours) and
  "Layout" (the panels' sizes, the font size) -- with play / pause and step at its centre, and the
  scan, time, distance and scan rate (Hz, and against the data's own clock) at its right end;
* left, "GeLiFiSH": the last scan's update time, ground height and labels, the scan's and rolling
  map's sizes and the keypoint counters; under them, the active tracks, candidates and detections
  of each of the last HISTORY scans;
* the bottom row, "Runtime and memory": per lane, its calls, its time in the last scan that ran it,
  and its mean and slowest; the update's total per scan and the time outside it; beside them, its
  mean per scan split by lane against the scan period, and its time in each of the last HISTORY
  scans; the process's resident memory, now, at its peak and over the run.

:class:`Viewer` is a pyridescence window (the `viz` extra): an orbit camera, a
scene anchored at the first pose (float32 buffers), a play / pause / step pump,
and the panels.  A driver feeds it one :meth:`Gelifish.update` at a time
(:meth:`Viewer.on_scan`).
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import json
import os
import resource
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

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

#: The layout's defaults ("Layout" changes them): the left column's width and the bottom row's
#: height, px; the gap to the window edge and between panels, px.
PANEL_WIDTH = 420
BOTTOM_HEIGHT = 300
GAP = 6
#: Scans the per-scan plots show; how often memory is measured, s, and how many samples it keeps.
HISTORY = 300
MEMORY_EVERY = 1.0
MEMORY_HISTORY = 3600
#: Smoothing of the scan rate the menu bar shows (an exponential mean's weight on the newest scan),
#: and the longest gap between two scans it counts, s: a longer one is a pause or a step.
RATE_ALPHA = 0.1
RATE_GAP = 1.0
#: The runtime table's row for the whole update, after its lanes.
TOTAL = "total per scan"
#: phi-SLAM's fonts (columns aligned by spaces take the mono one); the default size, and every size
#: "font size" offers, px: all are loaded at the start, as the atlas uploads once.
FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
MONO_FONT = "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf"
FONT_PX = 16
FONT_SIZES = range(12, 26, 2)

#: The panel's settings, kept between runs.  Written on exit, read on start.
SETTINGS = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "gelifish" / "viz.json"
_SAVED = ("_show_buffer", "_show_scan", "_show_ground", "_show_ground_labels", "_show_moving",
          "_show_kp", "_show_candidates", "_show_cov", "_cov_mode", "_follow", "_fps_cap", "_sigma",
          "_kp_size", "_scan_size", "_buffer_size", "_scan_color", "_buffer_color", "_kp_color",
          "_left_w", "_bottom_h", "_font_px")
_CHOICES = {"_scan_color": POINT_MODES, "_buffer_color": POINT_MODES, "_kp_color": KP_MODES,
            "_cov_mode": COV_MODES, "_font_px": tuple(FONT_SIZES)}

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
#: Retired tracks per drawable: they are drawn once, in chunks of this many, so a scan
#: re-uploads at most one chunk however large the map has grown.
RETIRED_CHUNK = 20000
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


# -- theme -------------------------------------------------------------------

_V2 = ctypes.c_float * 2


class _Style(ctypes.Structure):
    """Dear ImGui's ImGuiStyle as pyridescence 1.1.2 and 1.1.3 build it (1.89.3, docking)."""
    _fields_ = [("alpha", ctypes.c_float), ("disabled_alpha", ctypes.c_float), ("window_padding", _V2),
                ("window_rounding", ctypes.c_float), ("window_border_size", ctypes.c_float),
                ("window_min_size", _V2), ("window_title_align", _V2),
                ("window_menu_button_position", ctypes.c_int), ("child_rounding", ctypes.c_float),
                ("child_border_size", ctypes.c_float), ("popup_rounding", ctypes.c_float),
                ("popup_border_size", ctypes.c_float), ("frame_padding", _V2),
                ("frame_rounding", ctypes.c_float), ("frame_border_size", ctypes.c_float),
                ("item_spacing", _V2), ("item_inner_spacing", _V2), ("cell_padding", _V2),
                ("touch_extra_padding", _V2), ("indent_spacing", ctypes.c_float),
                ("columns_min_spacing", ctypes.c_float), ("scrollbar_size", ctypes.c_float),
                ("scrollbar_rounding", ctypes.c_float), ("grab_min_size", ctypes.c_float),
                ("grab_rounding", ctypes.c_float), ("log_slider_deadzone", ctypes.c_float),
                ("tab_rounding", ctypes.c_float), ("tab_border_size", ctypes.c_float),
                ("tab_min_width_for_close_button", ctypes.c_float),
                ("color_button_position", ctypes.c_int), ("button_text_align", _V2),
                ("selectable_text_align", _V2), ("display_window_padding", _V2),
                ("display_safe_area_padding", _V2), ("mouse_cursor_scale", ctypes.c_float),
                ("anti_aliased_lines", ctypes.c_bool), ("anti_aliased_lines_use_tex", ctypes.c_bool),
                ("anti_aliased_fill", ctypes.c_bool), ("curve_tessellation_tol", ctypes.c_float),
                ("circle_tessellation_max_error", ctypes.c_float), ("colors", (ctypes.c_float * 4) * 55)]


#: phi-SLAM's spacing and rounding (its viewer's ui_layout.hpp).
_STYLE = dict(window_padding=(12, 10), frame_padding=(8, 4), item_spacing=(8, 6),
              item_inner_spacing=(6, 4), cell_padding=(6, 3), indent_spacing=16, scrollbar_size=11,
              grab_min_size=10, window_border_size=0, child_border_size=0, popup_border_size=1,
              frame_border_size=0, tab_border_size=0, window_rounding=8, child_rounding=6,
              frame_rounding=5, popup_rounding=6, scrollbar_rounding=6, grab_rounding=4,
              tab_rounding=5, window_title_align=(0, 0.5), window_menu_button_position=-1)
#: ImGuiCol, in Dear ImGui 1.89.3's (docking) order.
_COL = ("Text TextDisabled WindowBg ChildBg PopupBg Border BorderShadow FrameBg FrameBgHovered "
        "FrameBgActive TitleBg TitleBgActive TitleBgCollapsed MenuBarBg ScrollbarBg ScrollbarGrab "
        "ScrollbarGrabHovered ScrollbarGrabActive CheckMark SliderGrab SliderGrabActive Button "
        "ButtonHovered ButtonActive Header HeaderHovered HeaderActive Separator SeparatorHovered "
        "SeparatorActive ResizeGrip ResizeGripHovered ResizeGripActive Tab TabHovered TabActive "
        "TabUnfocused TabUnfocusedActive DockingPreview DockingEmptyBg PlotLines PlotLinesHovered "
        "PlotHistogram PlotHistogramHovered TableHeaderBg TableBorderStrong TableBorderLight "
        "TableRowBg TableRowBgAlt TextSelectedBg DragDropTarget NavHighlight NavWindowingHighlight "
        "NavWindowingDimBg ModalWindowDimBg").split()
_BAR_BG, _FRAME, _FRAME_HOVERED, _FRAME_ACTIVE = 0x101216, 0x242833, 0x2D3240, 0x363C4C
_LINE, _ACCENT, _ACCENT_HOVERED = 0x2A2E38, 0x4C9AFF, 0x6FAEFF
_SURFACE, _INK, _MUTED, _AXIS = 0x15171C, 0xE4E7EC, 0x878E9A, 0x434956   # WindowBg, Text, TextDisabled
#: The figures' colours: the dataviz reference palette's dark steps (validated on _SURFACE: every
#: adjacent pair >= 11 CVD delta E, >= 3:1 contrast), slots in a fixed order; what is left over in
#: _MUTED.
_SERIES = (0x338CED, 0xE76624, 0x00A888, 0xD28E05, 0xE24D8B)
_GROUPS = dict(zip(("preprocess", "ground", "mos", "keypoints"), _SERIES))   # the lanes; the rest _MUTED
#: The keypoint plot's lines: label, colour.
_TRACKS = (("active", _SERIES[0]), ("candidates", _SERIES[1]), ("detections", _SERIES[2]))
#: phi-SLAM's colours: name -> (0xRRGGBB, alpha); the rest keep Dear ImGui's dark theme.
_COLORS = dict(
    Text=(_INK, 1), TextDisabled=(_MUTED, 1), WindowBg=(_SURFACE, 0.96), ChildBg=(0, 0),
    PopupBg=(0x1B1E25, 0.98), Border=(_LINE, 1), BorderShadow=(0, 0), FrameBg=(_FRAME, 1),
    FrameBgHovered=(_FRAME_HOVERED, 1), FrameBgActive=(_FRAME_ACTIVE, 1), TitleBg=(_BAR_BG, 1),
    TitleBgActive=(_BAR_BG, 1), TitleBgCollapsed=(_BAR_BG, 1), MenuBarBg=(_BAR_BG, 1),
    ScrollbarBg=(0, 0), ScrollbarGrab=(_FRAME_HOVERED, 1), ScrollbarGrabHovered=(_FRAME_ACTIVE, 1),
    ScrollbarGrabActive=(_ACCENT, 1), CheckMark=(_ACCENT, 1), SliderGrab=(_ACCENT, 1),
    SliderGrabActive=(_ACCENT_HOVERED, 1), Button=(_FRAME, 1), ButtonHovered=(_FRAME_HOVERED, 1),
    ButtonActive=(_ACCENT, 0.6), Header=(_FRAME, 1), HeaderHovered=(_FRAME_HOVERED, 1),
    HeaderActive=(_FRAME_ACTIVE, 1), Separator=(_LINE, 1), SeparatorHovered=(_ACCENT, 1),
    SeparatorActive=(_ACCENT_HOVERED, 1), ResizeGrip=(0, 0), ResizeGripHovered=(_ACCENT, 0.5),
    ResizeGripActive=(_ACCENT, 1), Tab=(_BAR_BG, 1), TabHovered=(_FRAME_HOVERED, 1),
    TabActive=(_FRAME, 1), TabUnfocused=(_BAR_BG, 1), TabUnfocusedActive=(0x1D2028, 1),
    DockingPreview=(_ACCENT, 0.4), DockingEmptyBg=(0, 0), TableHeaderBg=(0x1D2028, 1),
    TableBorderStrong=(_LINE, 1), TableBorderLight=(0x22252D, 1), TableRowBg=(0, 0),
    TableRowBgAlt=(0xFFFFFF, 0.03), TextSelectedBg=(_ACCENT, 0.35), NavHighlight=(_ACCENT, 1),
    ModalWindowDimBg=(0, 0.5))
#: ImGuiWindowFlags (pyridescence binds no NoCollapse): panels NoTitleBar | NoResize | NoMove |
#: NoCollapse, plus HorizontalScrollbar for the runtime tables.
_PANEL = 1 | 2 | 4 | 32
_WIDE = _PANEL | 2048
_THEME: Optional[SimpleNamespace] = None


def _theme(imgui) -> Optional[SimpleNamespace]:
    """phi-SLAM's look -- its colours, spacing, rounding and Noto Sans -- and no imgui.ini (the
    layout is fixed); the handle :func:`_font` and :func:`_monospace` take (``fonts`` empty if
    the fonts could not load), or ``None`` if the default look stays.  Call it once the viewer is
    made, before its first frame: the font atlas uploads then.

    pyridescence's Python binding hands out copies of Dear ImGui's style and IO, so this writes
    the live structs through the extension's exported C++ symbols -- after checking their layout
    field by field against those copies and Dear ImGui's defaults.  Any mismatch (another
    pyridescence build) leaves both untouched."""
    global _THEME
    if _THEME is not None:
        return _THEME
    from pyridescence import _pyridescence
    if not imgui.get_version().startswith("1.89.3"):
        return None
    lib = ctypes.CDLL(_pyridescence.__file__)
    for sym in ("_ZN5ImGui8GetStyleEv", "_ZN5ImGui5GetIOEv",
                "_ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt"):
        getattr(lib, sym).restype = ctypes.c_void_p
    lib._ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    lib._ZN5ImGui8PushFontEP6ImFont.argtypes = [ctypes.c_void_p]

    live, copy = _Style.from_address(lib._ZN5ImGui8GetStyleEv()), imgui.get_style()
    for name, _ in _Style._fields_:
        if name == "log_slider_deadzone":           # unbound: Dear ImGui's default
            ok = live.log_slider_deadzone == 4.0
        else:
            ok = np.allclose(np.ravel(getattr(live, name)), np.ravel(getattr(copy, name)))
        if not ok:
            return None
    io = lib._ZN5ImGui5GetIOEv()

    def f32(off: int) -> float:
        return ctypes.c_float.from_address(io + off).value
    # IniSavingRate, MouseDoubleClickTime, KeyRepeatRate, HoverDelayNormal, FontGlobalScale and
    # DisplayFramebufferScale at their defaults: the offsets below are the 1.89.3 layout's.
    if [f32(o) for o in (20, 40, 56, 60, 88, 104, 108)] != np.float32([5, 0.3, 0.05, 0.3, 1, 1, 1]).tolist():
        return None

    for name, v in _STYLE.items():
        setattr(live, name, _V2(*v) if isinstance(v, tuple) else v)
    for name, (rgb, a) in _COLORS.items():
        live.colors[_COL.index(name)][:] = [(rgb >> 16 & 255) / 255, (rgb >> 8 & 255) / 255, (rgb & 255) / 255, a]
    ctypes.c_void_p.from_address(io + 24).value = None                     # IniFilename
    fonts = {}
    atlas = ctypes.c_void_p.from_address(io + 80).value                    # Fonts
    uploaded = atlas is None or ctypes.c_void_p.from_address(atlas + 8).value   # its TexID
    if not uploaded and os.path.exists(FONT) and os.path.exists(MONO_FONT):
        add = lib._ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt
        fonts = {px: (add(atlas, FONT.encode(), px, None, None), add(atlas, MONO_FONT.encode(), px - 1, None, None))
                 for px in FONT_SIZES}
    _THEME = SimpleNamespace(lib=lib, io=io, fonts=fonts, mono=None)
    _font(_THEME, FONT_PX)
    return _THEME


def _font(theme: Optional[SimpleNamespace], px: int) -> None:
    """Draw with the ``px`` fonts from the next frame on, if the theme loaded them."""
    if theme is not None and px in theme.fonts:
        sans, theme.mono = theme.fonts[px]
        ctypes.c_void_p.from_address(theme.io + 96).value = sans            # FontDefault


def _col32(rgb: int, a: float = 1.0) -> int:
    """0xRRGGBB at opacity ``a`` as Dear ImGui's packed colour (ABGR)."""
    return round(255 * a) << 24 | (rgb & 255) << 16 | (rgb & 0xFF00) | rgb >> 16 & 255


@contextlib.contextmanager
def _monospace(theme: Optional[SimpleNamespace]):
    """Text aligned by spaces, in the theme's fixed-width font (Dear ImGui's own one is already)."""
    if theme is None or theme.mono is None:
        yield
        return
    theme.lib._ZN5ImGui8PushFontEP6ImFont(theme.mono)
    try:
        yield
    finally:
        theme.lib._ZN5ImGui7PopFontEv()


def _xy(x: float, y: float) -> np.ndarray:
    return np.array([x, y])


def _nice(v: float) -> float:
    """1, 2 or 5 times a power of ten, the least at least ``v`` (> 0): a figure's top."""
    e = 10.0 ** np.floor(np.log10(v))
    return next(m * e for m in (1, 2, 5, 10) if m * e >= v * (1 - 1e-9))


def _resident() -> Tuple[Optional[int], int]:
    """The process's resident memory now (``None`` off Linux) and at its peak, bytes: Linux's
    VmRSS and VmHWM, one counter's two readings."""
    try:
        kb = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        return int(kb["VmRSS"].split()[0]) * 1024, int(kb["VmHWM"].split()[0]) * 1024
    except (OSError, ValueError, KeyError):
        # shortcut: ru_maxrss is in kB on Linux only (bytes on macOS); fix if the viewer runs on a Mac
        return None, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


class Viewer:
    """A window that shows the pipeline's map, tracks and labels as they are built."""

    def __init__(self, est, *, sigma: float | None = None, title: str = "gelifish") -> None:
        self._glk, self._guik, self._imgui = _import_pyridescence()
        self._viewer = self._guik.LightViewer.instance(title=title)
        self._viewer.use_orbit_camera_control(200.0)
        self._viewer.set_clear_color(np.array(BG_COLOR, dtype=np.float32))
        self._viewer.disable_xy_grid()      # the default grid sits at the anchor, under the first scan
        self._theme = _theme(self._imgui)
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
        # InLiERpp's viewer registers its own panels under these names, over these.
        self._viewer.register_ui_callback("viz", self._ui)
        self._viewer.register_ui_callback("gelifish", self._gf_ui)
        self._viewer.register_ui_callback("runtime", self._runtime_ui)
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
        # Retired tracks drawn so far (_retire): how many retired tracks are taken, how many of them
        # drawn, the full chunks, the open chunk's (points, colours) parts, and the knobs they were drawn under.
        self._ret_n = self._ret_drawn = self._ret_chunks = 0
        self._ret_open: list = []
        self._ret_key = None
        self._show_candidates = True
        self._ground_cell = 1.0
        self._buffer_stride = 2
        self._show_ground_labels = True
        self._show_moving = True            # needs mos.enabled
        self._n_labels = (0, 0)             # ground, moving points this scan
        self._kp_size, self._scan_size, self._buffer_size = KP_SIZE, CLOUD_SIZE, MAP_SIZE
        self._scan_color, self._buffer_color, self._kp_color = "grey", "flat", "shape"
        self._left_w, self._bottom_h, self._font_px = PANEL_WIDTH, BOTTOM_HEIGHT, FONT_PX

        # What the last frame drew from, so a changed knob can redraw it while paused.
        self._dirty = False
        self._lab = self._T_ws = self._span = None

        # The panels' figures, which on_scan fills.
        self._dist = 0.0                          # m along the trajectory
        self._rate: Optional[np.ndarray] = None   # mean wall and data seconds per scan
        self._last_at: Optional[Tuple[float, float]] = None   # the last scan's wall clock and stamp
        self._wall_last: Optional[float] = None   # wall seconds from the scan before to the last
        self._lanes: dict = {}                    # per lane, then TOTAL: calls, total, peak, last (s)
        self._scans: deque = deque(maxlen=HISTORY)  # per scan: index, ms, active, candidates, detections
        self._mem: list = []                      # (what, bytes), measured every MEMORY_EVERY
        self._mem_at = -MEMORY_EVERY
        self._rss: deque = deque(maxlen=MEMORY_HISTORY)   # (scan, resident bytes) per memory sample
        self._mem_w = 200                         # the memory table's width last frame, px

        self._load_settings()
        _font(self._theme, self._font_px)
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

        Only the live tracks are redrawn each scan.  A retired track never
        changes, so it is coloured once, when it retires, into chunks of
        RETIRED_CHUNK points that are never touched again (:meth:`_retire`):
        redrawing the whole map each scan is what made a long run crawl.
        """
        # The retired chunks are drawn under these knobs; another look redraws them.
        key = (self._kp_color, self._kp_size, tuple(KP_FLAT))
        if key != self._ret_key:
            self._drop_retired()
            self._ret_key = key
        t = self._est.keypoints.track_arrays(retired_from=self._ret_n)
        n_live = int(t["alive"].sum())               # live first, then the newly retired
        self._retire(t, n_live)

        persistent = t["state"][:n_live] == int(KeypointState.PERSISTENT)
        keep = persistent if not self._show_candidates else np.ones(n_live, bool)
        self._n_drawn = (int(keep.sum()) + self._ret_drawn, int(keep.sum()))
        if not keep.any():
            self._viewer.remove_drawable("kp/mu")
            self._viewer.remove_drawable("kp/cov")
            return

        idx = np.flatnonzero(keep)
        mu = self._local(self._est.to_world(t["mu"][idx]))
        rgba = self._kp_rgba(mu, t, idx)
        rgba[~persistent[idx], 3] = CANDIDATE_ALPHA
        self._viewer.update_drawable(
            "kp/mu", self._glk.create_pointcloud_buffer(mu, rgba),
            self._guik.VertexColor().set_point_shape(self._kp_size, True, True))

        if not self._show_cov:
            self._viewer.remove_drawable("kp/cov")
            return
        # Ellipsoids only for the live tracks.  A retired track's covariance
        # stopped changing when it left, so its wireframe says nothing new --
        # and drawing every one of them, 96 line vertices each re-uploaded per
        # scan, is what made a long run crawl.  No rotation: local = world.
        S = t["Sigma_pos" if self._cov_mode == "position" else "Sigma_support"][idx]
        segs = ellipsoid_lines(mu, S, self._sigma)
        self._lines("kp/cov", segs.reshape(-1, 3), np.repeat(rgba, segs.shape[1], axis=0), COV_THICKNESS)

    def _kp_rgba(self, mu: np.ndarray, t: dict, idx: np.ndarray) -> np.ndarray:
        """(m, 4) RGBA of tracks ``idx`` of ``t`` (a track_arrays snapshot), drawn at ``mu``, under
        the keypoint colour mode."""
        tau = max(float(self._est.cfg.keypoints.tau_logodds), 1e-9)
        evidence = t["logodds"][idx] / tau
        if self._kp_color == "height":
            return _height_colors(mu, _TURBO, self._span)
        if self._kp_color == "evidence":
            rgba = np.ones((len(mu), 4), dtype=np.float32)
            rgba[:, :3] = _ramp(evidence, _TURBO) / 255.0
            return rgba
        if self._kp_color == "flat":
            return np.tile(np.asarray(KP_FLAT, dtype=np.float32), (len(mu), 1))
        rgba = np.ones((len(mu), 4), dtype=np.float32)
        rgba[:, :3] = _shape_colors(t["Sigma_shape"][idx], t["shape_ok"][idx], t["n_shape"][idx])
        # Brightness carries the evidence: an almost-persistent track reads
        # brighter than a fresh spawn, so the test is visible as it happens.
        rgba[:, :3] *= np.clip(evidence, LOGODDS_FLOOR, 1.0).astype(np.float32)[:, None]
        return rgba

    def _retire(self, t: dict, n_live: int) -> None:
        """Add the tracks retired since the last call (``t``'s rows from ``n_live`` on) to the open
        retired chunk, re-uploading only that chunk; a full one is left as it is and a new one
        opened.  Height colours are those of the scan they retired at."""
        n_new = len(t["mu"]) - n_live
        if n_new <= 0:
            return
        self._ret_n += n_new
        idx = n_live + np.flatnonzero(t["state"][n_live:] == int(KeypointState.PERSISTENT))
        if not len(idx):
            return
        mu = self._local(self._est.to_world(t["mu"][idx]))
        self._ret_open.append((mu, self._kp_rgba(mu, t, idx)))
        self._ret_drawn += len(idx)
        P = np.concatenate([m for m, _ in self._ret_open])
        C = np.concatenate([c for _, c in self._ret_open])
        self._viewer.update_drawable(
            f"kp/retired/{self._ret_chunks}", self._glk.create_pointcloud_buffer(P, C),
            self._guik.VertexColor().set_point_shape(self._kp_size, True, True))
        if len(P) >= RETIRED_CHUNK:
            self._ret_chunks += 1
            self._ret_open = []

    def _drop_retired(self) -> None:
        """Remove the retired chunks; the next draw rebuilds them from the first retired track."""
        for i in range(self._ret_chunks + 1):
            self._viewer.remove_drawable(f"kp/retired/{i}")
        self._ret_n = self._ret_drawn = self._ret_chunks = 0
        self._ret_open = []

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

    # -- the stream hooks --------------------------------------------------

    def on_scan(self, report, stamp: float, T_ws: np.ndarray) -> bool:
        """Draw one :meth:`Gelifish.update` (``report`` is what it returned) and count it into the
        panels' figures.  ``False`` once the window is closed.  (InLiERpp's viewer keeps its own
        figures and calls :meth:`on_frame`.)"""
        if self.closed():
            return False
        self._record(report, stamp, np.asarray(T_ws, dtype=np.float64))
        return self.on_frame(report, stamp, T_ws)

    def _record(self, report, stamp: float, T_ws: np.ndarray) -> None:
        """Count one update into the panels' figures: the distance, the scan rate (wall and data
        seconds since the last one), each lane's time, the per-scan history and, at most every
        MEMORY_EVERY s, the resident memory."""
        now, p = time.perf_counter(), T_ws[:3, 3]
        if self._traj:
            self._dist += float(np.linalg.norm(p - self._traj[-1]))
        self._wall_last = None
        if self._last_at is not None and 0 < now - self._last_at[0] < RATE_GAP:
            self._wall_last = now - self._last_at[0]
            dt = np.array([self._wall_last, stamp - self._last_at[1]])
            self._rate = dt if self._rate is None else RATE_ALPHA * dt + (1 - RATE_ALPHA) * self._rate
        self._last_at = (now, stamp)
        for c, t in [*report.lanes.items(), (TOTAL, report.dt_ms / 1000)]:
            s = self._lanes.setdefault(c, [0, 0.0, 0.0, 0.0])
            if t > 0:                                      # a lane switched off never runs
                s[:] = s[0] + 1, s[1] + t, max(s[2], t), t
        kr, n = report.keypoints, self._index + 1          # on_frame counts this scan next
        kp = (0, 0, 0) if kr is None else (kr.n_active, kr.n_tracks - kr.n_persistent, kr.n_detections)
        self._scans.append((n, report.dt_ms, *kp))
        if now - self._mem_at >= MEMORY_EVERY:
            self._mem_at = now
            rss, peak = _resident()
            if rss is not None:
                self._rss.append((n, rss))
            self._mem = [("process resident", rss), ("process peak", peak)]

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
            self._drop_retired()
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

    def _begin(self, name: str, flags: int) -> None:
        """Begin a panel pinned to its slot, headed by its name: "GeLiFiSH" down the left column,
        under the menu bar; "Runtime and memory" along the bottom, right of it; the 3D view in the
        rest.  No title bar: pyridescence always passes Dear ImGui a ``p_open``, whose close button
        would do nothing."""
        imgui = self._imgui
        W, H = (int(v) for v in self._viewer.window_size())
        top = int(imgui.get_frame_height()) + GAP             # the main menu bar is a frame high
        L, B = self._left_w, self._bottom_h
        x, y, w, h = {"GeLiFiSH": (GAP, top, L, H - top - GAP),
                      "Runtime and memory": (L + 2 * GAP, H - GAP - B, W - L - 3 * GAP, B)}[name]
        imgui.set_next_window_pos(np.array([x, y]), imgui.Cond_Always)
        imgui.set_next_window_size(np.array([w, h]), imgui.Cond_Always)
        imgui.begin(name, True, flags)
        imgui.text_disabled(name)
        imgui.separator()

    def _canvas(self, name: str, w: int, h: int):
        """Room ``w`` x ``h`` at the cursor to draw a figure in, as an invisible button: the draw
        list, its top-left corner, and the mouse's x in it while hovered (else None)."""
        imgui = self._imgui
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        imgui.invisible_button(name, _xy(max(w, 1), max(h, 1)))
        mx = int(imgui.get_mouse_pos()[0]) - x if imgui.is_item_hovered() else None
        return imgui.get_window_draw_list(), x, y, mx

    def _swatch(self, rgb: int) -> None:
        """A legend key at the cursor, centred on the text line: the text after it leaves it room."""
        imgui = self._imgui
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        h, s = int(imgui.get_text_line_height()), 8
        imgui.get_window_draw_list().add_rect_filled(_xy(x, y + (h - s) // 2), _xy(x + s, y + (h + s) // 2),
                                                     _col32(rgb), 2.0)

    def _icon(self, name: str, shape: str) -> bool:
        """A square button, a frame high, with ``shape`` drawn on it: "play", "pause" or "step"
        (Noto Sans has no such glyphs, and pyridescence binds no triangle: a 3-segment circle is
        one, its first corner pointing right)."""
        imgui = self._imgui
        h = int(imgui.get_frame_height())
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        clicked = imgui.invisible_button(name, np.array([h, h]))
        bg = _ACCENT if imgui.is_item_active() else _FRAME_HOVERED if imgui.is_item_hovered() else _FRAME
        dl, ink = imgui.get_window_draw_list(), _col32(_INK)
        dl.add_rect_filled(np.array([x, y]), np.array([x + h, y + h]), _col32(bg), 5.0)
        c, r = np.array([x + h // 2, y + h // 2]), h * 0.3
        if shape == "pause":
            for dx in (-r * 0.6, r * 0.25):
                dl.add_rect_filled(np.array([c[0] + dx, c[1] - r]), np.array([c[0] + dx + r * 0.35, c[1] + r]), ink)
        elif shape == "play":
            dl.add_circle_filled(c, r, ink, 3)
        else:                                                 # step: a smaller triangle and a bar
            dl.add_circle_filled(np.array([c[0] - r * 0.3, c[1]]), r * 0.8, ink, 3)
            dl.add_rect_filled(np.array([c[0] + r * 0.5, c[1] - r * 0.8]), np.array([c[0] + r * 0.8, c[1] + r * 0.8]), ink)
        return clicked

    def _plot(self, name: str, w: int, h: int, k, series, lo: float, hi: float, ticks,
              ref: Optional[float] = None, tip=None) -> None:
        """A line per ``(values, rgb)`` of ``series`` over the scans ``k``, ``w`` x ``h``: y from
        ``lo`` to ``hi``, a gridline and label at each of ``ticks``, ``ref`` a muted line across,
        the first and last scan under it; hovered, a cursor and ``tip(i)`` for the sample under
        it.  Nothing if fewer than two samples or no room."""
        imgui = self._imgui
        lh = int(imgui.get_text_line_height())
        if len(k) < 2 or h < 2 * lh + 30:
            return
        dl, x, y, mx = self._canvas(name, w, h)
        x0 = x + max(int(imgui.calc_text_size(f"{v:.0f}")[0]) for v in ticks) + GAP   # right of the y labels
        y0, y1 = y + h - lh - 3, y + lh // 2              # the baseline (the scans under it); the top
        n = max(2, min(len(k), x + w - x0))               # more samples than pixels: every so many
        pick = np.linspace(0, len(k) - 1, n).round().astype(int)
        step = (x + w - 1 - x0) / (n - 1)

        def Y(v) -> int:
            return y0 - round((y0 - y1) * (min(max(float(v), lo), hi) - lo) / ((hi - lo) or 1.0))
        for v in ticks:
            dl.add_line(_xy(x0, Y(v)), _xy(x + w, Y(v)), _col32(_LINE))
            text = f"{v:.0f}"
            dl.add_text(_xy(x0 - GAP - int(imgui.calc_text_size(text)[0]), Y(v) - lh // 2), _col32(_MUTED), text)
        dl.add_line(_xy(x0, y0), _xy(x + w, y0), _col32(_AXIS))
        if ref is not None:
            dl.add_line(_xy(x0, Y(ref)), _xy(x + w, Y(ref)), _col32(_MUTED))
        for values, rgb in series:
            pts = [_xy(round(x0 + i * step), Y(values[j])) for i, j in enumerate(pick)]
            for a, b in zip(pts, pts[1:]):
                dl.add_line(a, b, _col32(rgb), 2.0)
        last = str(k[-1])
        dl.add_text(_xy(x0, y0 + 2), _col32(_MUTED), f"scan {k[0]}")
        dl.add_text(_xy(x + w - int(imgui.calc_text_size(last)[0]), y0 + 2), _col32(_MUTED), last)
        if mx is not None and x + mx >= x0 and tip is not None:
            i = min(round((x + mx - x0) / step), n - 1)
            cx = round(x0 + i * step)
            dl.add_line(_xy(cx, y1), _xy(cx, y0), _col32(_MUTED))
            imgui.set_tooltip(tip(pick[i]))

    def _ui(self) -> None:
        """The main menu bar: every setting, in its menus -- playback, the layers, their sizes and
        colours, the panels' sizes -- then play / step at its centre and the run's position at its
        right end."""
        imgui = self._imgui
        chk, sld, cmb = self._checkbox, self._slider, self._combo
        if imgui.begin_main_menu_bar():
            if imgui.begin_menu("Playback"):
                _, self._fps_cap = imgui.slider_float("fps (0 = free)", self._fps_cap, 0.0, 60.0, "%.0f")
                if imgui.menu_item("Close"):
                    self._viewer.close()
                imgui.end_menu()
            if imgui.begin_menu("Layers"):
                for label, attr in (("buffer", "_show_buffer"), ("scan", "_show_scan"),
                                    ("ground", "_show_ground"), ("ground labels", "_show_ground_labels"),
                                    ("moving" if self._est.cfg.mos.enabled else "moving (mos off)", "_show_moving"),
                                    ("keypoints", "_show_kp"), ("candidates", "_show_candidates"),
                                    ("ellipsoids", "_show_cov")):
                    chk(label, attr)
                imgui.separator()
                _, self._follow = imgui.checkbox("follow", self._follow)
                imgui.end_menu()
            if imgui.begin_menu("Display"):
                cmb("covariance", "_cov_mode", COV_MODES)
                sld("sigma", "_sigma", 1.0, 20.0, "%.0f")
                imgui.separator()
                sld("keypoint size", "_kp_size", 0.05, 1.0, "%.2f")
                sld("scan size", "_scan_size", 0.02, 0.3, "%.3f")
                sld("buffer size", "_buffer_size", 0.01, 0.2, "%.3f")
                imgui.separator()
                cmb("keypoint color", "_kp_color", KP_MODES)
                cmb("scan color", "_scan_color", POINT_MODES)
                cmb("buffer color", "_buffer_color", POINT_MODES)
                imgui.end_menu()
            if imgui.begin_menu("Layout"):
                _, self._left_w = imgui.slider_int("left column width", self._left_w, 250, 900)
                _, self._bottom_h = imgui.slider_int("bottom row height", self._bottom_h, 120, 700)
                if self._theme is not None and self._theme.fonts:
                    sizes = list(FONT_SIZES)
                    moved, i = imgui.combo("font size", sizes.index(self._font_px), [f"{px} px" for px in sizes])
                    if moved:
                        self._font_px = sizes[i]
                        _font(self._theme, self._font_px)
                imgui.end_menu()
            W = int(self._viewer.window_size()[0])
            imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x(), W / 2 - imgui.get_frame_height()))
            if self._icon("##play", "pause" if self._playing else "play"):
                self._playing = not self._playing
            if self._icon("##step", "step"):
                self._step = True
            rate = "paused" if not self._playing else "" if self._rate is None else \
                f"{1 / self._rate[0]:4.1f} Hz  {self._rate[1] / self._rate[0]:.2f}× real time"
            with _monospace(self._theme):                     # fixed width: it does not jitter
                status = f"scan {self._index}   t {self._stamp:.3f}   s {self._dist:.1f} m   {rate:<24}"
                imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x(), W - imgui.calc_text_size(status)[0] - 2 * GAP))
                imgui.text(status)
            imgui.end_main_menu_bar()
        # A knob moved while paused redraws the frame on screen; while playing the next frame does.
        if self._dirty and not self._playing and self._lab is not None:
            self._draw()
        self._dirty = False

    def _gf_ui(self) -> None:
        """The "GeLiFiSH" panel: the last scan's update time, ground, labels and keypoint counters;
        under them, the keypoint tracks of the last HISTORY scans."""
        imgui, r = self._imgui, self._report
        self._begin("GeLiFiSH", _PANEL)
        imgui.text(f"update {getattr(r, 'dt_ms', 0.0):.1f} ms   "
                   f"ground z {getattr(r, 'ground_z', 0.0):+.2f} m")
        imgui.text(f"labelled  ground {self._n_labels[0]}   moving {self._n_labels[1]}")
        imgui.text(f"tracks drawn {self._n_drawn[0]}   alive {self._n_drawn[1]}")
        imgui.separator()
        kr = getattr(r, "keypoints", None)

        def n(obj, attr: str) -> int:
            return getattr(obj, attr, 0)
        # Candidates are dropped, never retired, so the live ones are every track not persistent.
        with _monospace(self._theme):
            for label, v in (("scan pts", n(r, "n_points_in")), ("voxelized", n(r, "n_points_voxelized")),
                             *((label, n(kr, attr)) for label, attr in self.COUNTERS),
                             ("candidates", n(kr, "n_tracks") - n(kr, "n_persistent"))):
                imgui.text(f"{label:<11}{v:>8}")
        imgui.separator()
        if len(self._scans) >= 2:
            k, _, *ys = (np.array(v) for v in zip(*self._scans))
            imgui.text_disabled("keypoints per scan")
            for j, (label, rgb) in enumerate(_TRACKS):
                if j:
                    imgui.same_line(0, 3 * GAP)
                self._swatch(rgb)
                imgui.text_disabled("    " + label)
            w, h = (int(v) for v in imgui.get_content_region_avail())
            top = _nice(max(max(int(y.max()) for y in ys), 1))
            self._plot("tracks", w, h, k, [(y, rgb) for (_, rgb), y in zip(_TRACKS, ys)], 0.0, top, (0.0, top),
                       tip=lambda i: f"scan {k[i]}\n" + "\n".join(f"{label}  {y[i]}" for (label, _), y in zip(_TRACKS, ys)))
        imgui.end()

    def _runtime_ui(self) -> None:
        """The "Runtime and memory" panel: per lane, the scans it ran in, its time in the last one,
        and its mean and slowest; the update's total per scan, and the wall time between scans
        outside it (reading the scan, and this viewer drawing).  Beside them the time plots, then
        the process's resident memory and its plot, in what width is left, halved."""
        imgui = self._imgui
        self._begin("Runtime and memory", _WIDE)
        if TOTAL not in self._lanes:
            imgui.text("no scan yet")
            imgui.end()
            return
        tight = (imgui.TableFlags_Borders | imgui.TableFlags_RowBg | imgui.TableFlags_SizingFixedFit
                 | imgui.TableFlags_NoHostExtendX)

        def ms(v) -> str:
            return "" if v is None else f"{1000 * v:6.2f}"         # 3 digits always: columns hold still
        with _monospace(self._theme):
            imgui.begin_group()
            if imgui.begin_table("runtime", 5, tight):
                for h in ("lane (ms)", "calls", "last", "mean", "peak"):
                    imgui.table_setup_column(h)
                imgui.table_headers_row()
                rows = [(c, str(n), last, total / max(n, 1), peak)
                        for c, (n, total, peak, last) in self._lanes.items()]
                if self._wall_last is not None:
                    rows.append(("outside it", "", max(self._wall_last - self._lanes[TOTAL][3], 0.0), None, None))
                for row in rows:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    if row[0] in _GROUPS:                        # the key to the budget bar
                        self._swatch(_GROUPS[row[0]])
                    imgui.text("  " + row[0])
                    for cell in (row[1], *map(ms, row[2:])):
                        imgui.table_next_column()
                        imgui.text(cell)
                imgui.end_table()
            imgui.end_group()
        imgui.same_line(0, 4 * GAP)
        # what is left beside the two tables, halved: the time plots, then the memory plot
        w = (int(imgui.get_content_region_avail()[0]) - self._mem_w - 8 * GAP) // 2
        if w >= 120:
            imgui.begin_group()
            self._budget(w)
            imgui.end_group()
            imgui.same_line(0, 4 * GAP)
        with _monospace(self._theme):
            imgui.begin_group()
            if imgui.begin_table("memory", 2, tight):
                for h in ("memory", "MB"):
                    imgui.table_setup_column(h)
                imgui.table_headers_row()
                for label, b in self._mem:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text(label)
                    imgui.table_next_column()
                    imgui.text("" if b is None else f"{b / 1e6:.1f}")
                imgui.end_table()
            if w < 120:
                imgui.text_disabled("wider (Layout): the plots")
            imgui.end_group()
        self._mem_w = int(imgui.get_item_rect_size()[0])
        if w >= 120:
            imgui.same_line(0, 4 * GAP)
            imgui.begin_group()
            self._memory_plot(w)
            imgui.end_group()
        imgui.end()

    def _budget(self, w: int) -> None:
        """Beside the runtime table: the mean update per scan, split by lane (the table's keys), on
        a track as long as the scan period (the data's own); under it, the update time of each of
        the last HISTORY scans, the period a line across."""
        imgui = self._imgui
        scans, total = self._lanes[TOTAL][:2]
        mean = 1000 * total / scans
        parts = {c: 1000 * s[1] / scans for c, s in self._lanes.items() if c in _GROUPS}   # ms per scan
        parts["other"] = max(mean - sum(parts.values()), 0.0)   # the update's own, outside its lanes
        period = 1000 * self._rate[1] if self._rate is not None and self._rate[1] > 0 else None
        imgui.text(f"{mean:.1f}" + (f" of {period:.0f}" if period else "") + " ms per scan")
        dl, x, y, mx = self._canvas("budget", w, 16)
        scale = max(mean, period or 0.0) or 1.0
        dl.add_rect_filled(_xy(x, y + 4), _xy(x + w, y + 12), _col32(_FRAME), 4.0)   # the track
        shown = [(g, v, w * v / scale) for g, v in parts.items() if w * v / scale >= 1]
        x0, hit = float(x), None
        for j, (g, v, dx) in enumerate(shown):
            ends = (16 | 64 if j == 0 else 0) | (32 | 128 if j == len(shown) - 1 else 0)   # the bar's ends round
            dl.add_rect_filled(_xy(x0, y + 4), _xy(x0 + dx - 2 * (j < len(shown) - 1), y + 12),
                               _col32(_GROUPS.get(g, _MUTED)), 4.0, ends or 256)      # 256: no corner
            if mx is not None and x0 <= x + mx < x0 + dx:
                hit = f"{g}   {v:.2f} ms per scan, {100 * v / max(mean, 1e-9):.0f} %"
            x0 += dx
        if period:
            px = x + round(w * period / scale) - 1
            dl.add_line(_xy(px, y), _xy(px, y + 16), _col32(_INK))
            if hit is None and mx is not None:
                hit = f"scan period {period:.0f} ms   {period - mean:+.0f} ms to spare"
        if hit:
            imgui.set_tooltip(hit)
        imgui.spacing()
        imgui.text_disabled("update time per scan (ms)")
        lh = int(imgui.get_text_line_height())
        if period:                                         # the period line's key, out of the data's way
            x, y = (int(v) for v in imgui.get_cursor_screen_pos())
            imgui.dummy(_xy(14, lh))
            imgui.get_window_draw_list().add_line(_xy(x, y + lh // 2), _xy(x + 14, y + lh // 2), _col32(_MUTED))
            imgui.same_line(0, 4)
            imgui.text_disabled("the scan period")
        k, dt = (np.array(v) for v in list(zip(*self._scans))[:2])
        top = _nice(max(float(dt.max()), period or 0.0, 1.0))
        self._plot("history", w, int(imgui.get_content_region_avail()[1]), k, [(dt, _INK)], 0.0, top, (0.0, top),
                   period, lambda i: f"scan {k[i]}   {dt[i]:.1f} ms"
                   + (f"\n{100 * dt[i] / period:.0f} % of the scan period" if period else ""))

    def _memory_plot(self, w: int) -> None:
        """Right of the memory table: the process's resident memory at each sample (every
        MEMORY_EVERY s), the y axis from its lowest to its highest -- the point is whether it
        grows."""
        imgui = self._imgui
        imgui.text_disabled("resident memory (MB)")
        if len(self._rss) < 2:
            return
        k, mb = (np.array(v) for v in zip(*self._rss))
        mb = mb / 1e6
        lo, hi = float(mb.min()), float(mb.max())
        pad = max(0.1 * (hi - lo), 1.0)                   # MB: the extremes clear of the edges
        self._plot("memory", w, int(imgui.get_content_region_avail()[1]), k, [(mb, _INK)], lo - pad, hi + pad,
                   (lo, hi) if hi - lo >= 2 else (hi,),     # one label if they would touch
                   tip=lambda i: f"scan {k[i]}   {mb[i]:.1f} MB\n{mb[i] - mb[0]:+.1f} MB since scan {k[0]}")


def main(argv=None) -> None:
    """``python -m gelifish.run --viz``: the pipeline over a sequence, drawn as it runs."""
    from gelifish.run import main as run
    run(argv, viz=True)


if __name__ == "__main__":
    main()
