"""YAML loading for the pipeline's :class:`~gelifish.pipeline.Config`.

``config/gelifish.yaml`` has one section per lane -- ``preprocess``, ``ground``, ``mos``,
``keypoints`` -- each key a field of that lane's config dataclass.  Precedence: dataclass defaults
< YAML file < overrides (``--set SECTION.KEY=VALUE`` on the command line).  Unknown sections and
keys raise, so a mistyped knob fails at load instead of silently keeping a default.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, Optional

from gelifish.ground import GroundConfig
from gelifish.keypoints import KeypointConfig
from gelifish.mos import MosConfig
from gelifish.pipeline import Config
from gelifish.preprocess import PreprocessConfig

__all__ = ["DEFAULT_CONFIG_PATH", "load", "add_args", "from_args"]

#: repo-root ``config/gelifish.yaml``
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "gelifish.yaml"

_SECTIONS = {"preprocess": PreprocessConfig, "ground": GroundConfig, "mos": MosConfig,
             "keypoints": KeypointConfig}


def load(path: Optional[Path | str] = None, overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """The YAML at ``path`` plus ``overrides`` (``{"mos.delay": 10}``), validated.

    ``None`` selects :data:`DEFAULT_CONFIG_PATH` when it exists, and otherwise plain dataclass
    defaults.
    """
    import yaml
    if path is None and DEFAULT_CONFIG_PATH.is_file():
        path = DEFAULT_CONFIG_PATH
    data: dict = {}
    if path is not None:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {p}")
        data = yaml.safe_load(p.read_text()) or {}
        if not isinstance(data, dict) or set(data) - set(_SECTIONS):
            raise ValueError(f"{p}: top level must hold only {sorted(_SECTIONS)} sections, got "
                             f"{sorted(data) if isinstance(data, dict) else data!r}")
    sections = {name: dict(data.get(name) or {}) for name in _SECTIONS}
    for key, value in (overrides or {}).items():
        name, dot, field_name = key.partition(".")
        if not dot or name not in _SECTIONS:
            raise ValueError(f"override {key!r}: expected SECTION.KEY with SECTION in {sorted(_SECTIONS)}")
        sections[name][field_name] = value
    built = {}
    for name, cls in _SECTIONS.items():
        known = {f.name for f in fields(cls)}
        if set(sections[name]) - known:
            raise ValueError(f"{name}: unknown key(s) {sorted(set(sections[name]) - known)}. "
                             f"Valid keys: {sorted(known)}")
        built[name] = cls(**sections[name])
    cfg = Config(**built)
    cfg.validate()
    return cfg


def add_args(ap) -> None:
    """``--config`` and ``--set`` on an ``ArgumentParser``; read with :func:`from_args`."""
    ap.add_argument("--config", default=None, help=f"YAML (default: {DEFAULT_CONFIG_PATH})")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override one field over the YAML, values as YAML, "
                         "e.g. --set mos.votes=3; repeatable")


def from_args(args) -> Config:
    """:func:`load` with the ``--config`` / ``--set`` of :func:`add_args`."""
    import yaml
    over = {}
    for s in args.set:
        key, sep, val = s.partition("=")
        if not sep:
            raise ValueError(f"--set expects SECTION.KEY=VALUE, got {s!r}")
        over[key] = yaml.safe_load(val)
    return load(args.config, over)
