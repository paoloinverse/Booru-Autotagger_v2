"""Configuration persistence — one versioned JSON document (DESIGN §8, D-021).

:class:`AppConfig` mirrors the DESIGN §8 schema field for field::

    config_version · dataset · engine · hardware · exports · mcp

* :func:`load` reads a document and returns ``(AppConfig, list[ValidationIssue])``;
  :meth:`AppConfig.save` writes the current schema only (deterministic JSON,
  created parent directories, atomic replace).  The default path is
  :func:`paths.config_file` (``<config dir>/config.json``).
* **Errors are explicit, fields are forgiving.**  An unknown ``config_version``
  raises :class:`ConfigVersionError`; an unreadable file or invalid JSON raises
  :class:`ConfigReadError` (both :class:`ConfigError`).  A missing file returns
  the defaults with no issues.  Missing fields take their defaults; an invalid
  value is reported as a :class:`ValidationIssue` and replaced by its default;
  an unknown key is reported (never silently dropped, never copied into a saved
  document — D-021 "saving writes the current schema only").  A missing
  ``config_version`` is assumed to be :data:`CONFIG_VERSION` and reported.
* **Devices (D-021).**  ``hardware.devices`` is the ``DeviceList.to_config()``
  shape ``[{"id", "enabled", "priority"}]``.  With a probe (a
  :class:`~core.devices.DeviceProbe` or a :class:`~core.devices.ProbeResult`),
  :func:`load` and :func:`device_list` rebuild the list through
  ``DeviceList.from_config``: a configured device the machine does not have
  (e.g. ``cuda:1`` on a CPU-only box) is **kept** in the config and in the
  list, marked ``available=False`` and reported as a ``stale_device`` issue —
  never dropped.  Without a probe no hardware validation runs (the module
  never calls ``probe_system()``; that would import torch / onnxruntime /
  psutil).
* **Immunity (D-001).**  ``engine.immunity`` is
  ``{"relative_path": {"immune_negatives": bool, "immune_positives": bool}}``,
  relative to the dataset root.  Resolution is
  :func:`core.pipeline.effective_flags` (nearest ancestor-or-self; not
  reimplemented here).  :func:`compact_immunity` drops every flag that equals
  the inherited value and every empty entry, so only differing nodes are
  written; compaction is a fixed point and leaves ``effective_flags``
  unchanged.
* **Negatives.**  The negative list is a separate ``.txt`` (one substring per
  line), its path in ``engine.negatives_file`` (default
  ``<config dir>/negatives.txt``; ``null`` means no file).
  :func:`load_negatives` / :func:`save_negatives` read and write it.
* **Last-used path.**  :func:`last_config_path` / :func:`set_last_config_path`
  remember the last-opened file in ``QSettings`` under the organisation and
  application names :data:`SETTINGS_ORGANIZATION` /
  :data:`SETTINGS_APPLICATION` (both ``paths.APP_NAME``; ``app.py`` sets no
  organisation name).  ``PySide6`` is imported **inside** these helpers, so
  importing this module imports no Qt (DESIGN §1: only ``core/worker.py``
  imports PySide6 at module level).
* **No HF token (D-022).**  The schema has no token field; a document that
  carries one is reported as an unknown key and the value is never copied
  into a saved document.

The module is pure Python + stdlib ``json`` + the pure device/pipeline layers.
"""

from __future__ import annotations

import json
import math
import os
import posixpath
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import paths
from .categories import CANONICAL_CATEGORIES, CATEGORY_ORDER
from .devices import DeviceList, DeviceProbe, ProbeResult
from .pipeline import (
    DEFAULT_MAX_TAGS,
    MAX_MAX_TAGS,
    MIN_MAX_TAGS,
    ImmunityFlags,
    effective_flags,
)

__all__ = [
    "CONFIG_VERSION",
    "DEFAULT_EMBEDDING_NAME_TEMPLATE",
    "DEFAULT_MAX_TAGS",
    "DEFAULT_MCP_ADDRESS",
    "DEFAULT_MCP_PORT",
    "DEFAULT_MCP_RETURN",
    "DEFAULT_RAW_CONTAINER",
    "ISSUE_INVALID",
    "ISSUE_STALE_DEVICE",
    "ISSUE_UNKNOWN_KEY",
    "MAX_MAX_TAGS",
    "MCP_RETURN_FIELDS",
    "MIN_MAX_TAGS",
    "NEGATIVES_FILENAME",
    "RAW_CONTAINERS",
    "SETTINGS_APPLICATION",
    "SETTINGS_ORGANIZATION",
    "AppConfig",
    "CaptionExport",
    "ConfigError",
    "ConfigReadError",
    "ConfigVersionError",
    "DatasetConfig",
    "EmbeddingExport",
    "EngineConfig",
    "ExportsConfig",
    "HardwareConfig",
    "McpBind",
    "McpConfig",
    "RawExport",
    "ValidationIssue",
    "compact_immunity",
    "default_negatives_file",
    "device_list",
    "last_config_path",
    "load",
    "load_negatives",
    "save_negatives",
    "set_last_config_path",
]

#: The one schema version this build reads and writes (D-021).
CONFIG_VERSION = 1

#: File name of the default negative list, next to the default config.
NEGATIVES_FILENAME = "negatives.txt"

#: MCP return fields (SPEC §1.2 *MCP HTTP server*: ``return`` is a subset).
MCP_RETURN_FIELDS: tuple[str, ...] = ("tags_csv", "tags", "embeddings", "raw")
#: Default ``mcp.default_return`` (SPEC: ``tags_csv`` + ``tags``).
DEFAULT_MCP_RETURN: tuple[str, ...] = ("tags_csv", "tags")
#: Default loopback bind (D-009).
DEFAULT_MCP_ADDRESS = "127.0.0.1"
DEFAULT_MCP_PORT = 8765

#: Raw export containers (D-006): ``.npz`` by default, JSON optional.
RAW_CONTAINERS: tuple[str, ...] = ("npz", "json")
DEFAULT_RAW_CONTAINER = "npz"

#: Default embedding file name template (``{stem}`` is the image stem).
DEFAULT_EMBEDDING_NAME_TEMPLATE = "{stem}.embeddings.json"

#: QSettings organisation / application (``app.py`` sets no organisation name).
SETTINGS_ORGANIZATION = paths.APP_NAME
SETTINGS_APPLICATION = paths.APP_NAME
_SETTINGS_LAST_CONFIG_KEY = "config/last_path"

#: ValidationIssue kinds.
ISSUE_INVALID = "invalid"
ISSUE_UNKNOWN_KEY = "unknown_key"
ISSUE_STALE_DEVICE = "stale_device"

_IMMUNITY_FLAGS: tuple[str, ...] = ("immune_negatives", "immune_positives")
_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
_MISSING = object()


# ---------------------------------------------------------------------------
# errors and the validation report
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """Base class for configuration errors (bad version, unreadable file)."""


class ConfigReadError(ConfigError):
    """The configuration file could not be read or is not a JSON object."""


class ConfigVersionError(ConfigError):
    """The document carries a ``config_version`` this build does not know."""

    def __init__(self, version: Any, message: str | None = None) -> None:
        self.version = version
        super().__init__(
            message
            or (
                f"unsupported config_version: {version!r} "
                f"(this build reads version {CONFIG_VERSION})"
            )
        )


@dataclass(frozen=True)
class ValidationIssue:
    """One problem found while loading a configuration document.

    ``path`` is the dotted field path (``engine.max_tags``,
    ``hardware.devices[1].id``, ``mcp.binds[0].port``, ``engine.thresholds.
    wd-vit-v3.general``); ``kind`` is one of :data:`ISSUE_INVALID`,
    :data:`ISSUE_UNKNOWN_KEY`, :data:`ISSUE_STALE_DEVICE`.  The message is
    written for a dialog (DESIGN §12: the GUI shows the reason and starts
    from defaults).
    """

    path: str
    message: str
    kind: str = ISSUE_INVALID

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" if self.path else self.message


def _describe(value: Any) -> str:
    """A short, safe repr for an issue message."""
    text = repr(value)
    if len(text) > 80:
        text = text[:77] + "..."
    return text


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _finite_number(value: Any) -> float | None:
    """Return *value* as a finite float, or ``None`` when it is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


class _Validation:
    """Collects :class:`ValidationIssue` objects while a document is parsed."""

    def __init__(self) -> None:
        self.issues: list[ValidationIssue] = []

    def invalid(self, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(path=path, message=message, kind=ISSUE_INVALID))

    def unknown(self, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(path=path, message=message, kind=ISSUE_UNKNOWN_KEY))

    def mapping(self, value: Any, path: str) -> Mapping[str, Any] | None:
        if isinstance(value, Mapping):
            return value
        self.invalid(path, f"expected an object, got {type(value).__name__}; using defaults")
        return None

    def boolean(self, value: Any, path: str, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        self.invalid(path, f"expected a boolean, got {_describe(value)}; using default {default!r}")
        return default

    def check_keys(self, data: Mapping[str, Any], allowed: Iterable[str], prefix: str) -> None:
        allowed_set = set(allowed)
        for key in data:
            if key not in allowed_set:
                self.unknown(
                    _join(prefix, str(key)),
                    f"unknown key {key!r} ignored (a saved config keeps the current schema only)",
                )


# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------


def default_negatives_file() -> Path:
    """The default negative-list file: ``<config dir>/negatives.txt``."""
    return paths.config_dir() / NEGATIVES_FILENAME


def _default_categories() -> dict[str, bool]:
    return {category: True for category in CANONICAL_CATEGORIES}


def _default_devices() -> list[dict[str, Any]]:
    return [{"id": "cpu", "enabled": True, "priority": 0}]


def _default_binds() -> list[McpBind]:
    return [McpBind()]


def _default_return() -> list[str]:
    return list(DEFAULT_MCP_RETURN)


# ---------------------------------------------------------------------------
# schema dataclasses (DESIGN §8 — the field names are the contract)
# ---------------------------------------------------------------------------


@dataclass
class DatasetConfig:
    """``dataset``: the dataset directory, the recursive toggle and the filter."""

    root: str | None = None
    recursive: bool = True
    filter: str = ""


@dataclass
class EngineConfig:
    """``engine``: models, thresholds, decisions, positives, immunity, preprocessing."""

    model_storage_dir: str = field(default_factory=lambda: str(paths.default_model_dir()))
    active_models: list[str] = field(default_factory=list)
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    per_tag_layer: dict[str, bool] = field(default_factory=dict)
    mcut: bool = False
    categories: dict[str, bool] = field(default_factory=_default_categories)
    max_tags: int = DEFAULT_MAX_TAGS
    negatives_file: str | None = field(default_factory=lambda: str(default_negatives_file()))
    positives: list[dict[str, Any]] = field(default_factory=list)
    immunity: dict[str, dict[str, bool]] = field(default_factory=dict)
    preprocessing: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class HardwareConfig:
    """``hardware``: device list, CPU threads, RAM budget, placement, batching, AMD flag."""

    devices: list[dict[str, Any]] = field(default_factory=_default_devices)
    cpu_threads: int | None = None
    ram_budget_mb: float | int | None = None
    placement: dict[str, list[str]] = field(default_factory=dict)
    batch_size: dict[str, int] = field(default_factory=dict)
    experimental_amd: bool = False


@dataclass
class CaptionExport:
    """``exports.captions``: ``<stem>.txt`` captions on/off and their folder."""

    enabled: bool = True
    folder: str | None = None


@dataclass
class EmbeddingExport:
    """``exports.embeddings``: one JSON file per image (SPEC §1.2 *Exports*)."""

    enabled: bool = False
    folder: str | None = None
    name_template: str = DEFAULT_EMBEDDING_NAME_TEMPLATE
    float16_b64: bool = False


@dataclass
class RawExport:
    """``exports.raw``: the opt-in dense-score export (``.npz`` by default)."""

    enabled: bool = False
    container: str = DEFAULT_RAW_CONTAINER
    folder: str | None = None


@dataclass
class ExportsConfig:
    """``exports``: captions, embeddings and raw scores."""

    captions: CaptionExport = field(default_factory=CaptionExport)
    embeddings: EmbeddingExport = field(default_factory=EmbeddingExport)
    raw: RawExport = field(default_factory=RawExport)


@dataclass
class McpBind:
    """One ``mcp.binds`` entry (D-009): address, port, enabled."""

    address: str = DEFAULT_MCP_ADDRESS
    port: int = DEFAULT_MCP_PORT
    enabled: bool = True


@dataclass
class McpConfig:
    """``mcp``: the bind list and the default ``return`` set."""

    binds: list[McpBind] = field(default_factory=_default_binds)
    default_return: list[str] = field(default_factory=_default_return)


# ---------------------------------------------------------------------------
# section parsers — missing fields take defaults, invalid values are reported
# ---------------------------------------------------------------------------


def _parse_str_list(
    value: Any, path: str, v: _Validation, *, dedupe: bool = False
) -> list[str]:
    if not isinstance(value, list):
        v.invalid(path, f"expected a list of strings, got {type(value).__name__}; using []")
        return []
    out: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if not isinstance(item, str) or not item.strip():
            v.invalid(item_path, f"expected a non-empty string, got {_describe(item)}; dropped")
            continue
        if dedupe and item in seen:
            v.invalid(item_path, f"duplicate entry {item!r}; dropped")
            continue
        seen.add(item)
        out.append(item)
    return out


def _parse_dataset(section: Any, v: _Validation) -> DatasetConfig:
    config = DatasetConfig()
    if section is _MISSING:
        return config
    data = v.mapping(section, "dataset")
    if data is None:
        return config
    v.check_keys(data, ("root", "recursive", "filter"), "dataset")
    if "root" in data:
        root = data["root"]
        if root is None or root == "":
            config.root = None
        elif isinstance(root, str):
            config.root = root
        else:
            v.invalid(
                "dataset.root",
                f"expected a path string or null, got {_describe(root)}; using null",
            )
    if "recursive" in data:
        config.recursive = v.boolean(data["recursive"], "dataset.recursive", True)
    if "filter" in data:
        value = data["filter"]
        if isinstance(value, str):
            config.filter = value
        else:
            v.invalid(
                "dataset.filter", f"expected a string, got {_describe(value)}; using ''"
            )
    return config


def _parse_thresholds(value: Any, path: str, v: _Validation) -> dict[str, dict[str, float]]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of model -> {{category: threshold}}, got "
            f"{type(value).__name__}; using {{}}",
        )
        return {}
    valid_categories = set(CATEGORY_ORDER)
    out: dict[str, dict[str, float]] = {}
    for slug, per_category in value.items():
        slug_path = _join(path, str(slug))
        if not isinstance(slug, str) or not slug.strip():
            v.invalid(slug_path, "model slug must be a non-empty string; dropped")
            continue
        if not isinstance(per_category, Mapping):
            v.invalid(
                slug_path,
                f"expected an object of category -> threshold, got "
                f"{type(per_category).__name__}; dropped",
            )
            continue
        values: dict[str, float] = {}
        for category, threshold in per_category.items():
            entry_path = _join(slug_path, str(category))
            if category not in valid_categories:
                v.invalid(
                    entry_path,
                    f"unknown category id {category!r}; dropped "
                    f"(valid: {', '.join(CATEGORY_ORDER)})",
                )
                continue
            number = _finite_number(threshold)
            if number is None or not 0.0 <= number <= 1.0:
                v.invalid(
                    entry_path,
                    f"threshold must be a number in [0.0, 1.0], got "
                    f"{_describe(threshold)}; dropped",
                )
                continue
            values[str(category)] = number
        out[str(slug)] = values
    return out


def _parse_bool_map(value: Any, path: str, v: _Validation) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of model -> boolean, got {type(value).__name__}; using {{}}",
        )
        return {}
    out: dict[str, bool] = {}
    for slug, flag in value.items():
        entry_path = _join(path, str(slug))
        if not isinstance(slug, str) or not slug.strip():
            v.invalid(entry_path, "model slug must be a non-empty string; dropped")
            continue
        if not isinstance(flag, bool):
            v.invalid(entry_path, f"expected a boolean, got {_describe(flag)}; dropped")
            continue
        out[str(slug)] = flag
    return out


def _parse_categories(value: Any, path: str, v: _Validation) -> dict[str, bool]:
    out = _default_categories()
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of category -> boolean, got {type(value).__name__}; "
            "using the 7 canonical categories enabled",
        )
        return out
    known = set(CATEGORY_ORDER)
    for key, flag in value.items():
        entry_path = _join(path, str(key))
        if key not in known:
            v.unknown(
                entry_path,
                f"unknown category id {key!r} ignored (valid: {', '.join(CATEGORY_ORDER)})",
            )
            continue
        if not isinstance(flag, bool):
            v.invalid(
                entry_path, f"expected a boolean, got {_describe(flag)}; using default True"
            )
            continue
        out[str(key)] = flag
    return out


def _parse_positives(value: Any, path: str, v: _Validation) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        v.invalid(
            path,
            f'expected a list of {{"tag", "coefficient"}} objects, got '
            f"{type(value).__name__}; using []",
        )
        return []
    out: list[dict[str, Any]] = []
    for index, entry in enumerate(value):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            v.invalid(
                entry_path,
                f"expected an object with 'tag' and 'coefficient', got "
                f"{_describe(entry)}; dropped",
            )
            continue
        for key in entry:
            if key not in ("tag", "coefficient"):
                v.unknown(_join(entry_path, str(key)), f"unknown key {key!r} ignored")
        tag = entry.get("tag")
        if not isinstance(tag, str) or not tag.strip():
            v.invalid(
                entry_path,
                f"positive entry needs a non-empty string 'tag', got "
                f"{_describe(tag)}; dropped",
            )
            continue
        coefficient = entry.get("coefficient")
        number = _finite_number(coefficient)
        if number is None or number < 0.0:
            v.invalid(
                entry_path,
                f"positive entry {tag!r}: coefficient must be a finite number >= 0, "
                f"got {_describe(coefficient)}; dropped",
            )
            continue
        out.append({"tag": tag, "coefficient": number})
    return out


def _relative_key(key: str, root: str | Path | None) -> str:
    """Normalise a dataset-relative POSIX path key; raise on absolute/escaping paths."""
    text = str(key).replace("\\", "/")
    if text.startswith("/") or _DRIVE_RE.match(text):
        if root is None:
            raise ValueError(
                f"path {key!r} must be relative to the dataset root (got an absolute path)"
            )
        root_text = posixpath.normpath(os.fspath(root).replace("\\", "/"))
        node_text = posixpath.normpath(text)
        if node_text == root_text:
            relative = ""
        else:
            prefix = root_text if root_text.endswith("/") else root_text + "/"
            if not node_text.startswith(prefix):
                raise ValueError(
                    f"path {key!r} is not inside the dataset root {os.fspath(root)!r}"
                )
            relative = node_text[len(prefix):]
    else:
        relative = posixpath.normpath(text)
    if relative == ".":
        relative = ""
    if relative == ".." or relative.startswith("../"):
        raise ValueError(f"path {key!r} escapes the dataset root")
    return relative


def _parse_immunity(value: Any, path: str, v: _Validation) -> dict[str, dict[str, bool]]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of relative path -> {{immune_negatives, immune_positives}}, "
            f"got {type(value).__name__}; using {{}}",
        )
        return {}
    out: dict[str, dict[str, bool]] = {}
    for raw_key, flags in value.items():
        key_path = _join(path, str(raw_key))
        try:
            key = _relative_key(str(raw_key), None)
        except ValueError as exc:
            v.invalid(key_path, f"{exc}; entry dropped")
            continue
        if not isinstance(flags, Mapping):
            v.invalid(
                key_path,
                "expected an object with 'immune_negatives'/'immune_positives', got "
                f"{_describe(flags)}; entry dropped",
            )
            continue
        entry: dict[str, bool] = {}
        for flag_key, flag_value in flags.items():
            flag_path = _join(key_path, str(flag_key))
            if flag_key not in _IMMUNITY_FLAGS:
                v.unknown(
                    flag_path,
                    f"unknown immunity flag {flag_key!r} ignored "
                    f"(valid: {', '.join(_IMMUNITY_FLAGS)})",
                )
                continue
            if not isinstance(flag_value, bool):
                v.invalid(
                    flag_path,
                    f"expected a boolean, got {_describe(flag_value)}; "
                    "flag dropped (inherits)",
                )
                continue
            entry[str(flag_key)] = flag_value
        if key in out:
            v.invalid(
                key_path,
                f"duplicate immunity entry for {key!r} after path normalisation; "
                "later entry ignored",
            )
            continue
        out[key] = entry
    return out


def _parse_preprocessing(value: Any, path: str, v: _Validation) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of model -> settings, got {type(value).__name__}; using {{}}",
        )
        return {}
    out: dict[str, dict[str, Any]] = {}
    for slug, settings in value.items():
        entry_path = _join(path, str(slug))
        if not isinstance(slug, str) or not slug.strip():
            v.invalid(entry_path, "model slug must be a non-empty string; dropped")
            continue
        if not isinstance(settings, Mapping):
            v.invalid(
                entry_path,
                f"expected an object of per-model settings, got "
                f"{_describe(settings)}; dropped",
            )
            continue
        out[str(slug)] = dict(settings)
    return out


def _parse_engine(section: Any, v: _Validation) -> EngineConfig:
    config = EngineConfig()
    if section is _MISSING:
        return config
    data = v.mapping(section, "engine")
    if data is None:
        return config
    v.check_keys(
        data,
        (
            "model_storage_dir",
            "active_models",
            "thresholds",
            "per_tag_layer",
            "mcut",
            "categories",
            "max_tags",
            "negatives_file",
            "positives",
            "immunity",
            "preprocessing",
        ),
        "engine",
    )

    if "model_storage_dir" in data:
        value = data["model_storage_dir"]
        if isinstance(value, str) and value.strip():
            config.model_storage_dir = value
        else:
            v.invalid(
                "engine.model_storage_dir",
                f"expected a directory path string, got {_describe(value)}; "
                f"using default {config.model_storage_dir!r}",
            )

    if "active_models" in data:
        config.active_models = _parse_str_list(
            data["active_models"], "engine.active_models", v, dedupe=True
        )

    if "thresholds" in data:
        config.thresholds = _parse_thresholds(data["thresholds"], "engine.thresholds", v)

    if "per_tag_layer" in data:
        config.per_tag_layer = _parse_bool_map(
            data["per_tag_layer"], "engine.per_tag_layer", v
        )

    if "mcut" in data:
        config.mcut = v.boolean(data["mcut"], "engine.mcut", False)

    if "categories" in data:
        config.categories = _parse_categories(data["categories"], "engine.categories", v)

    if "max_tags" in data:
        value = data["max_tags"]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not MIN_MAX_TAGS <= value <= MAX_MAX_TAGS
        ):
            v.invalid(
                "engine.max_tags",
                f"max_tags must be an integer in [{MIN_MAX_TAGS}, {MAX_MAX_TAGS}], got "
                f"{_describe(value)}; using {DEFAULT_MAX_TAGS}",
            )
        else:
            config.max_tags = value

    if "negatives_file" in data:
        value = data["negatives_file"]
        if value is None:
            config.negatives_file = None
        elif isinstance(value, str) and value.strip():
            config.negatives_file = value
        else:
            v.invalid(
                "engine.negatives_file",
                f"expected a file path string or null, got {_describe(value)}; "
                f"using default {config.negatives_file!r}",
            )

    if "positives" in data:
        config.positives = _parse_positives(data["positives"], "engine.positives", v)

    if "immunity" in data:
        config.immunity = _parse_immunity(data["immunity"], "engine.immunity", v)

    if "preprocessing" in data:
        config.preprocessing = _parse_preprocessing(
            data["preprocessing"], "engine.preprocessing", v
        )

    return config


_DEVICE_KEYS: tuple[str, ...] = ("id", "enabled", "priority")


def _parse_devices(value: Any, path: str, v: _Validation) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        v.invalid(
            path,
            f"expected a list of device entries, got {type(value).__name__}; "
            "using the default CPU entry",
        )
        return _default_devices()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(value):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, Mapping):
            v.invalid(
                entry_path, f"expected an object with 'id', got {_describe(entry)}; dropped"
            )
            continue
        for key in entry:
            if key not in _DEVICE_KEYS:
                v.unknown(_join(entry_path, str(key)), f"unknown key {key!r} ignored")
        device_id = entry.get("id")
        if not isinstance(device_id, str) or not device_id.strip():
            v.invalid(
                entry_path,
                f"device entry needs a non-empty string 'id', got "
                f"{_describe(device_id)}; dropped",
            )
            continue
        device_id = device_id.strip()
        if device_id in seen:
            v.invalid(entry_path, f"duplicate device id {device_id!r}; dropped")
            continue
        enabled = entry.get("enabled", True)
        if not isinstance(enabled, bool):
            v.invalid(
                _join(entry_path, "enabled"),
                f"expected a boolean, got {_describe(enabled)}; using True",
            )
            enabled = True
        priority = entry.get("priority", index)
        if isinstance(priority, bool) or not isinstance(priority, int):
            v.invalid(
                _join(entry_path, "priority"),
                f"expected an integer, got {_describe(priority)}; using {index}",
            )
            priority = index
        seen.add(device_id)
        out.append({"id": device_id, "enabled": enabled, "priority": priority})
    if not out:
        v.invalid(path, "hardware.devices has no valid device entry; using the default CPU entry")
        return _default_devices()
    return out


def _parse_placement(value: Any, path: str, v: _Validation) -> dict[str, list[str]]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of model -> device ids, got {type(value).__name__}; using {{}}",
        )
        return {}
    out: dict[str, list[str]] = {}
    for slug, devices in value.items():
        entry_path = _join(path, str(slug))
        if not isinstance(slug, str) or not slug.strip():
            v.invalid(entry_path, "model slug must be a non-empty string; dropped")
            continue
        if not isinstance(devices, list):
            v.invalid(
                entry_path,
                f"expected a list of device ids, got {type(devices).__name__}; dropped",
            )
            continue
        ids: list[str] = []
        seen: set[str] = set()
        for index, device_id in enumerate(devices):
            item_path = f"{entry_path}[{index}]"
            if not isinstance(device_id, str) or not device_id.strip():
                v.invalid(
                    item_path,
                    f"expected a non-empty device id string, got "
                    f"{_describe(device_id)}; dropped",
                )
                continue
            device_id = device_id.strip()
            if device_id in seen:
                v.invalid(item_path, f"duplicate device id {device_id!r}; dropped")
                continue
            seen.add(device_id)
            ids.append(device_id)
        if ids:
            out[str(slug)] = ids
        else:
            v.invalid(
                entry_path,
                "placement list has no valid device id; dropped (the placement "
                "suggestion applies)",
            )
    return out


def _parse_batch_size(value: Any, path: str, v: _Validation) -> dict[str, int]:
    if not isinstance(value, Mapping):
        v.invalid(
            path,
            f"expected an object of model -> batch size, got {type(value).__name__}; using {{}}",
        )
        return {}
    out: dict[str, int] = {}
    for slug, size in value.items():
        entry_path = _join(path, str(slug))
        if not isinstance(slug, str) or not slug.strip():
            v.invalid(entry_path, "model slug must be a non-empty string; dropped")
            continue
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            v.invalid(
                entry_path,
                f"batch size must be an integer >= 1, got {_describe(size)}; "
                "dropped (default 1)",
            )
            continue
        out[str(slug)] = size
    return out


def _parse_hardware(section: Any, v: _Validation) -> HardwareConfig:
    config = HardwareConfig()
    if section is _MISSING:
        return config
    data = v.mapping(section, "hardware")
    if data is None:
        return config
    v.check_keys(
        data,
        ("devices", "cpu_threads", "ram_budget_mb", "placement", "batch_size", "experimental_amd"),
        "hardware",
    )

    if "devices" in data:
        config.devices = _parse_devices(data["devices"], "hardware.devices", v)

    if "cpu_threads" in data:
        value = data["cpu_threads"]
        if value is None:
            config.cpu_threads = None
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            v.invalid(
                "hardware.cpu_threads",
                "cpu_threads must be null (auto = physical cores) or an integer >= 1, "
                f"got {_describe(value)}; using null",
            )
        else:
            config.cpu_threads = value

    if "ram_budget_mb" in data:
        value = data["ram_budget_mb"]
        if value is None:
            config.ram_budget_mb = None
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            v.invalid(
                "hardware.ram_budget_mb",
                f"ram_budget_mb must be null or a number >= 0, got "
                f"{_describe(value)}; using null",
            )
        elif isinstance(value, float) and not math.isfinite(value):
            v.invalid(
                "hardware.ram_budget_mb",
                f"ram_budget_mb must be a finite number, got {value!r}; using null",
            )
        elif value < 0:
            v.invalid(
                "hardware.ram_budget_mb",
                f"ram_budget_mb must be >= 0, got {value!r}; using null",
            )
        else:
            config.ram_budget_mb = value

    if "placement" in data:
        config.placement = _parse_placement(data["placement"], "hardware.placement", v)

    if "batch_size" in data:
        config.batch_size = _parse_batch_size(data["batch_size"], "hardware.batch_size", v)

    if "experimental_amd" in data:
        config.experimental_amd = v.boolean(
            data["experimental_amd"], "hardware.experimental_amd", False
        )

    return config


def _parse_folder(value: Any, path: str, v: _Validation) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip():
        return value
    v.invalid(
        path, f"expected a folder path string or null, got {_describe(value)}; using null"
    )
    return None


def _parse_exports(section: Any, v: _Validation) -> ExportsConfig:
    config = ExportsConfig()
    if section is _MISSING:
        return config
    data = v.mapping(section, "exports")
    if data is None:
        return config
    v.check_keys(data, ("captions", "embeddings", "raw"), "exports")

    if "captions" in data:
        captions = v.mapping(data["captions"], "exports.captions")
        if captions is not None:
            v.check_keys(captions, ("enabled", "folder"), "exports.captions")
            if "enabled" in captions:
                config.captions.enabled = v.boolean(
                    captions["enabled"], "exports.captions.enabled", True
                )
            if "folder" in captions:
                config.captions.folder = _parse_folder(
                    captions["folder"], "exports.captions.folder", v
                )

    if "embeddings" in data:
        embeddings = v.mapping(data["embeddings"], "exports.embeddings")
        if embeddings is not None:
            v.check_keys(
                embeddings,
                ("enabled", "folder", "name_template", "float16_b64"),
                "exports.embeddings",
            )
            if "enabled" in embeddings:
                config.embeddings.enabled = v.boolean(
                    embeddings["enabled"], "exports.embeddings.enabled", False
                )
            if "folder" in embeddings:
                config.embeddings.folder = _parse_folder(
                    embeddings["folder"], "exports.embeddings.folder", v
                )
            if "name_template" in embeddings:
                template = embeddings["name_template"]
                if isinstance(template, str) and template.strip():
                    config.embeddings.name_template = template
                else:
                    v.invalid(
                        "exports.embeddings.name_template",
                        "expected a non-empty name template string, got "
                        f"{_describe(template)}; using {DEFAULT_EMBEDDING_NAME_TEMPLATE!r}",
                    )
            if "float16_b64" in embeddings:
                config.embeddings.float16_b64 = v.boolean(
                    embeddings["float16_b64"], "exports.embeddings.float16_b64", False
                )

    if "raw" in data:
        raw = v.mapping(data["raw"], "exports.raw")
        if raw is not None:
            v.check_keys(raw, ("enabled", "container", "folder"), "exports.raw")
            if "enabled" in raw:
                config.raw.enabled = v.boolean(raw["enabled"], "exports.raw.enabled", False)
            if "container" in raw:
                container = raw["container"]
                if isinstance(container, str) and container in RAW_CONTAINERS:
                    config.raw.container = container
                else:
                    v.invalid(
                        "exports.raw.container",
                        f"container must be one of {', '.join(RAW_CONTAINERS)}, got "
                        f"{_describe(container)}; using {DEFAULT_RAW_CONTAINER!r}",
                    )
            if "folder" in raw:
                config.raw.folder = _parse_folder(raw["folder"], "exports.raw.folder", v)

    return config


def _parse_bind(entry: Mapping[str, Any], index: int, path: str, v: _Validation) -> McpBind:
    entry_path = f"{path}[{index}]"
    for key in entry:
        if key not in ("address", "port", "enabled"):
            v.unknown(_join(entry_path, str(key)), f"unknown key {key!r} ignored")
    address = entry.get("address", DEFAULT_MCP_ADDRESS)
    if not isinstance(address, str) or not address.strip():
        v.invalid(
            _join(entry_path, "address"),
            f"expected a non-empty address string, got {_describe(address)}; "
            f"using {DEFAULT_MCP_ADDRESS!r}",
        )
        address = DEFAULT_MCP_ADDRESS
    address = address.strip()
    port = entry.get("port", DEFAULT_MCP_PORT)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        v.invalid(
            _join(entry_path, "port"),
            f"port must be an integer in [1, 65535], got {_describe(port)}; "
            f"using {DEFAULT_MCP_PORT}",
        )
        port = DEFAULT_MCP_PORT
    enabled = entry.get("enabled", True)
    if not isinstance(enabled, bool):
        v.invalid(
            _join(entry_path, "enabled"),
            f"expected a boolean, got {_describe(enabled)}; using True",
        )
        enabled = True
    return McpBind(address=address, port=port, enabled=enabled)


def _parse_mcp(section: Any, v: _Validation) -> McpConfig:
    config = McpConfig()
    if section is _MISSING:
        return config
    data = v.mapping(section, "mcp")
    if data is None:
        return config
    v.check_keys(data, ("binds", "default_return"), "mcp")

    if "binds" in data:
        binds = data["binds"]
        if not isinstance(binds, list):
            v.invalid(
                "mcp.binds",
                f"expected a list of bind entries, got {type(binds).__name__}; "
                "using the default loopback bind",
            )
        else:
            parsed: list[McpBind] = []
            for index, entry in enumerate(binds):
                entry_path = f"mcp.binds[{index}]"
                if not isinstance(entry, Mapping):
                    v.invalid(
                        entry_path,
                        "expected an object with 'address', 'port', 'enabled', got "
                        f"{_describe(entry)}; dropped",
                    )
                    continue
                parsed.append(_parse_bind(entry, index, "mcp.binds", v))
            if binds and not parsed:
                v.invalid(
                    "mcp.binds",
                    "no valid bind entry; using the default loopback bind",
                )
                parsed = _default_binds()
            config.binds = parsed

    if "default_return" in data:
        value = data["default_return"]
        if not isinstance(value, list):
            v.invalid(
                "mcp.default_return",
                f"expected a list of return fields, got {type(value).__name__}; "
                f"using the default {list(DEFAULT_MCP_RETURN)!r}",
            )
        else:
            out: list[str] = []
            for index, item in enumerate(value):
                item_path = f"mcp.default_return[{index}]"
                if not isinstance(item, str) or item not in MCP_RETURN_FIELDS:
                    v.invalid(
                        item_path,
                        f"return field must be one of {', '.join(MCP_RETURN_FIELDS)}, "
                        f"got {_describe(item)}; dropped",
                    )
                    continue
                if item in out:
                    v.invalid(item_path, f"duplicate return field {item!r}; dropped")
                    continue
                out.append(item)
            if out:
                config.default_return = out
            else:
                v.invalid(
                    "mcp.default_return",
                    f"no valid return field; using the default {list(DEFAULT_MCP_RETURN)!r}",
                )
    return config


# ---------------------------------------------------------------------------
# the document
# ---------------------------------------------------------------------------


@dataclass
class AppConfig:
    """The whole configuration document (DESIGN §8).

    ``config_version`` is the schema version; ``dataset``, ``engine``,
    ``hardware``, ``exports`` and ``mcp`` are the five sections, field for
    field as DESIGN §8 names them.
    """

    config_version: int = CONFIG_VERSION
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    exports: ExportsConfig = field(default_factory=ExportsConfig)
    mcp: McpConfig = field(default_factory=McpConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return the document as a plain dict in the DESIGN §8 key order."""
        return {
            "config_version": int(self.config_version),
            "dataset": {
                "root": None if self.dataset.root is None else str(self.dataset.root),
                "recursive": bool(self.dataset.recursive),
                "filter": str(self.dataset.filter),
            },
            "engine": {
                "model_storage_dir": str(self.engine.model_storage_dir),
                "active_models": list(self.engine.active_models),
                "thresholds": {
                    str(slug): {str(category): float(value) for category, value in values.items()}
                    for slug, values in self.engine.thresholds.items()
                },
                "per_tag_layer": {
                    str(slug): bool(flag) for slug, flag in self.engine.per_tag_layer.items()
                },
                "mcut": bool(self.engine.mcut),
                "categories": {
                    str(category): bool(flag)
                    for category, flag in self.engine.categories.items()
                },
                "max_tags": int(self.engine.max_tags),
                "negatives_file": (
                    None if self.engine.negatives_file is None else str(self.engine.negatives_file)
                ),
                "positives": [
                    {"tag": entry["tag"], "coefficient": float(entry["coefficient"])}
                    for entry in self.engine.positives
                ],
                "immunity": {
                    str(key): {
                        str(flag): bool(value) for flag, value in flags.items()
                    }
                    for key, flags in self.engine.immunity.items()
                },
                "preprocessing": {
                    str(slug): dict(settings)
                    for slug, settings in self.engine.preprocessing.items()
                },
            },
            "hardware": {
                "devices": [
                    {
                        "id": str(entry["id"]),
                        "enabled": bool(entry["enabled"]),
                        "priority": int(entry["priority"]),
                    }
                    for entry in self.hardware.devices
                ],
                "cpu_threads": (
                    None if self.hardware.cpu_threads is None else int(self.hardware.cpu_threads)
                ),
                "ram_budget_mb": self.hardware.ram_budget_mb,
                "placement": {
                    str(slug): [str(device) for device in devices]
                    for slug, devices in self.hardware.placement.items()
                },
                "batch_size": {
                    str(slug): int(size) for slug, size in self.hardware.batch_size.items()
                },
                "experimental_amd": bool(self.hardware.experimental_amd),
            },
            "exports": {
                "captions": {
                    "enabled": bool(self.exports.captions.enabled),
                    "folder": (
                        None
                        if self.exports.captions.folder is None
                        else str(self.exports.captions.folder)
                    ),
                },
                "embeddings": {
                    "enabled": bool(self.exports.embeddings.enabled),
                    "folder": (
                        None
                        if self.exports.embeddings.folder is None
                        else str(self.exports.embeddings.folder)
                    ),
                    "name_template": str(self.exports.embeddings.name_template),
                    "float16_b64": bool(self.exports.embeddings.float16_b64),
                },
                "raw": {
                    "enabled": bool(self.exports.raw.enabled),
                    "container": str(self.exports.raw.container),
                    "folder": (
                        None if self.exports.raw.folder is None else str(self.exports.raw.folder)
                    ),
                },
            },
            "mcp": {
                "binds": [
                    {
                        "address": str(bind.address),
                        "port": int(bind.port),
                        "enabled": bool(bind.enabled),
                    }
                    for bind in self.mcp.binds
                ],
                "default_return": [str(field) for field in self.mcp.default_return],
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        probe: DeviceProbe | ProbeResult | None = None,
    ) -> tuple[AppConfig, list[ValidationIssue]]:
        """Parse a document, returning the config plus every validation issue.

        Raises :class:`ConfigVersionError` for an unknown ``config_version``.
        Missing fields take their defaults; invalid values are reported and
        replaced by their default; unknown keys are reported and not kept.
        With *probe*, ``hardware.devices`` is validated against it (a stale
        device is reported, kept and marked unavailable).
        """
        if not isinstance(data, Mapping):
            raise ConfigReadError(
                f"configuration document must be a JSON object, got {type(data).__name__}"
            )
        validation = _Validation()
        version = data.get("config_version", _MISSING)
        if version is _MISSING:
            validation.invalid(
                "config_version",
                f"missing config_version; assuming {CONFIG_VERSION}",
            )
        elif (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != CONFIG_VERSION
        ):
            raise ConfigVersionError(version)
        validation.check_keys(
            data,
            ("config_version", "dataset", "engine", "hardware", "exports", "mcp"),
            "",
        )
        config = cls(
            config_version=CONFIG_VERSION,
            dataset=_parse_dataset(data.get("dataset", _MISSING), validation),
            engine=_parse_engine(data.get("engine", _MISSING), validation),
            hardware=_parse_hardware(data.get("hardware", _MISSING), validation),
            exports=_parse_exports(data.get("exports", _MISSING), validation),
            mcp=_parse_mcp(data.get("mcp", _MISSING), validation),
        )
        issues = list(validation.issues)
        if probe is not None:
            _, device_issues = device_list(config, probe)
            issues.extend(device_issues)
        return config, issues

    def save(self, path: str | Path | None = None) -> Path:
        """Write the current schema to *path* (default ``paths.config_file()``).

        Deterministic JSON (2-space indent, insertion order, UTF-8, trailing
        newline); parent directories are created; the file is replaced
        atomically.  Returns the written path.
        """
        target = Path(path) if path is not None else paths.config_file()
        try:
            text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"configuration is not JSON-serialisable: {exc}") from exc
        return _atomic_write(target, text + "\n")


def _atomic_write(target: Path, text: str) -> Path:
    """Write *text* to *target* atomically (temp file in the same folder + replace)."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def load(
    path: str | Path | None = None,
    *,
    probe: DeviceProbe | ProbeResult | None = None,
) -> tuple[AppConfig, list[ValidationIssue]]:
    """Read a configuration document (default: ``paths.config_file()``).

    Returns ``(config, issues)``.  A missing file returns the defaults with no
    issues.  An unreadable file or invalid JSON raises :class:`ConfigReadError`;
    an unknown ``config_version`` raises :class:`ConfigVersionError`.  With
    *probe*, ``hardware.devices`` is validated against it (stale devices are
    reported, kept and marked unavailable).
    """
    target = Path(path) if path is not None else paths.config_file()
    try:
        text = target.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        config = AppConfig()
        issues: list[ValidationIssue] = []
        if probe is not None:
            _, device_issues = device_list(config, probe)
            issues.extend(device_issues)
        return config, issues
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigReadError(f"cannot read configuration file {target}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigReadError(
            f"configuration file {target} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(data, Mapping):
        raise ConfigReadError(
            f"configuration file {target} must contain a JSON object, got "
            f"{type(data).__name__}"
        )
    return AppConfig.from_dict(data, probe=probe)


# ---------------------------------------------------------------------------
# devices (D-021) — built on core.devices, never re-validated here
# ---------------------------------------------------------------------------


def device_list(
    config: AppConfig, probe: DeviceProbe | ProbeResult
) -> tuple[DeviceList, list[ValidationIssue]]:
    """Rebuild the device list from ``config.hardware.devices`` and *probe*.

    Delegates to :meth:`core.devices.DeviceList.from_config` with
    ``experimental_amd=config.hardware.experimental_amd``: a configured device
    the probe does not see is kept in the list with ``available=False``
    (never dropped) and reported here as a ``stale_device`` issue.  A
    hand-built config with a structurally invalid device list falls back to
    the probed devices with an ``invalid`` issue.
    """
    issues: list[ValidationIssue] = []
    hardware = config.hardware
    try:
        devices = DeviceList.from_config(
            hardware.devices, probe, experimental_amd=hardware.experimental_amd
        )
    except ValueError as exc:
        issues.append(
            ValidationIssue(
                path="hardware.devices",
                message=f"{exc}; using the devices detected by the probe",
                kind=ISSUE_INVALID,
            )
        )
        devices = DeviceList.from_probe(probe, experimental_amd=hardware.experimental_amd)
    for index, entry in enumerate(hardware.devices):
        device_id = str(entry.get("id", ""))
        resolved = devices.get(device_id)
        if resolved is not None and not resolved.available:
            issues.append(
                ValidationIssue(
                    path=f"hardware.devices[{index}].id",
                    message=(
                        f"device {device_id!r} is not available on this machine; "
                        "kept in the config and marked unavailable"
                    ),
                    kind=ISSUE_STALE_DEVICE,
                )
            )
    return devices, issues


# ---------------------------------------------------------------------------
# immunity (D-001) — resolution is core.pipeline.effective_flags
# ---------------------------------------------------------------------------


def compact_immunity(
    immunity: Mapping[str, Any] | None,
    *,
    root: str | Path | None = None,
) -> dict[str, dict[str, bool]]:
    """Return the D-001 immunity map with only the differing nodes written.

    ``immunity`` is the config map (or a mapping of node -> ``ImmunityFlags``);
    keys are relative to the dataset root, or absolute paths inside *root*
    when *root* is given.  Each flag of each node is compared with the value
    it would inherit from its nearest strict ancestor (the default is
    ``False``): a flag equal to the inherited value is dropped, an entry left
    with no flag is dropped, and the keys are written in sorted order.

    Compaction is a fixed point (``compact_immunity(compact_immunity(m)) ==
    compact_immunity(m)``) and leaves :func:`core.pipeline.effective_flags`
    unchanged for every path: removing a flag that equals the inherited value
    cannot change what a node or its descendants resolve to.
    """
    if not immunity:
        return {}
    normalised: dict[str, dict[str, bool]] = {}
    for key, value in immunity.items():
        relative = _relative_key(str(key), root)
        entry: dict[str, bool] = {}
        if isinstance(value, ImmunityFlags):
            for flag in _IMMUNITY_FLAGS:
                entry[flag] = bool(getattr(value, flag))
        elif isinstance(value, Mapping):
            for flag_key, flag_value in value.items():
                if flag_key not in _IMMUNITY_FLAGS:
                    raise ValueError(
                        f"unknown immunity flag {flag_key!r} in entry {key!r}"
                    )
                if flag_value is None:
                    continue
                entry[str(flag_key)] = bool(flag_value)
        else:
            raise TypeError(
                f"immunity entry for {key!r} must be a mapping or ImmunityFlags, "
                f"got {type(value).__name__}"
            )
        if relative in normalised:
            raise ValueError(f"duplicate immunity node {relative!r} after path normalisation")
        normalised[relative] = entry

    compacted: dict[str, dict[str, bool]] = {}
    for node in sorted(normalised):
        entry = normalised[node]
        if node == "":
            inherited = {"immune_negatives": False, "immune_positives": False}
        else:
            parent_flags = effective_flags(posixpath.dirname(node), normalised)
            inherited = {
                "immune_negatives": bool(parent_flags.immune_negatives),
                "immune_positives": bool(parent_flags.immune_positives),
            }
        kept = {
            flag: entry[flag]
            for flag in _IMMUNITY_FLAGS
            if flag in entry and entry[flag] != inherited[flag]
        }
        if kept:
            compacted[node] = kept
    return compacted


# ---------------------------------------------------------------------------
# the negative list (.txt) — one substring per line
# ---------------------------------------------------------------------------


def load_negatives(path: str | Path | None = None) -> list[str]:
    """Read the negative-substring list (default: :func:`default_negatives_file`).

    One substring per line, UTF-8; surrounding whitespace is stripped, blank
    lines are ignored, order is preserved (duplicates are kept).  A missing
    file returns an empty list — a fresh install has no negatives file yet.
    An unreadable file raises :class:`ConfigError`.
    """
    target = Path(path) if path is not None else default_negatives_file()
    try:
        text = target.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read negatives file {target}: {exc}") from exc
    negatives: list[str] = []
    for line in text.splitlines():
        entry = line.strip()
        if entry:
            negatives.append(entry)
    return negatives


def save_negatives(path: str | Path | None, negatives: Iterable[str]) -> Path:
    """Write the negative-substring list: one substring per line, UTF-8, trailing newline.

    Blank/whitespace-only entries are skipped; an empty list writes an empty
    file.  Parent directories are created and the file is replaced atomically.
    """
    target = Path(path) if path is not None else default_negatives_file()
    lines: list[str] = []
    for item in negatives:
        if not isinstance(item, str):
            raise TypeError(
                f"negative substring must be a string, got {type(item).__name__}"
            )
        entry = item.strip()
        if entry:
            lines.append(entry)
    text = "".join(f"{line}\n" for line in lines)
    return _atomic_write(target, text)


# ---------------------------------------------------------------------------
# QSettings — the last-used configuration path (D-021)
# ---------------------------------------------------------------------------


def _default_settings() -> Any:
    """The application ``QSettings`` store (PySide6 imported lazily, DESIGN §1)."""
    from PySide6.QtCore import QSettings

    return QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)


def last_config_path(*, settings: Any | None = None) -> Path | None:
    """Return the last-opened configuration path remembered in ``QSettings``.

    ``settings`` injects an isolated store (tests pass a ``QSettings`` bound
    to a temporary file); by default the application store is used.
    """
    store = settings if settings is not None else _default_settings()
    value = store.value(_SETTINGS_LAST_CONFIG_KEY)
    if value is None:
        return None
    text = str(value).strip()
    return Path(text) if text else None


def set_last_config_path(path: str | Path | None, *, settings: Any | None = None) -> None:
    """Remember *path* as the last-opened configuration file (``None`` clears it)."""
    store = settings if settings is not None else _default_settings()
    if path is None:
        store.remove(_SETTINGS_LAST_CONFIG_KEY)
    else:
        absolute = os.path.abspath(os.fspath(Path(path).expanduser()))
        store.setValue(_SETTINGS_LAST_CONFIG_KEY, absolute)
    store.sync()
