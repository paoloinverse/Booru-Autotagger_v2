"""Threshold artifacts and the D-030 resolution chain.

Five kinds of threshold artifact ship with the 17 models (D-005):

* ``per_category+per_tag`` — animetimm: ``thresholds.csv`` (category-level)
  plus the ``best_threshold`` column of ``selected_tags.csv`` (an optional
  per-tag layer, off by default);
* ``per_category`` — pixai: ``config.json`` ``category_best_threshold``;
* ``operating_point`` — danbooru (0.38 macro-F1 / 0.73 micro-F1, from the
  card) and camie (``full_validation_results.json``: ``MACRO OPT`` 0.4918,
  ``MICRO OPT`` / ``BALANCED`` 0.6143);
* ``per_tag`` — cl-tagger-v2: ``v2_01a/model_tag_metrics.npz`` ``best_thr``
  (the layer is on by default: the model has no per-category artifact).  The
  ``calibration_table`` is parsed and exposed on the artifacts but never
  applied (D-029);
* ``none`` — WD v3 x5, ashen, cl-tagger: plain 0.5.

``resolve(model, tag_index, user_values, per_tag_layer)`` is the single place
that encodes the D-030 precedence (first match wins):

1. the per-tag layer value, when the layer is enabled for the model and the
   tag has a value;
2. the user value for (model, category);
3. the artifact's per-category value;
4. the artifact's operating point;
5. 0.5.

All parsing is read-only and uses the stdlib (``csv``/``json``) plus numpy
(D-014 — no pandas).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .categories import map_category

DEFAULT_THRESHOLD = 0.5

KIND_PER_CATEGORY = "per_category"
KIND_PER_CATEGORY_AND_PER_TAG = "per_category+per_tag"
KIND_OPERATING_POINT = "operating_point"
KIND_PER_TAG = "per_tag"
KIND_NONE = "none"

KINDS: tuple[str, ...] = (
    KIND_PER_CATEGORY,
    KIND_PER_CATEGORY_AND_PER_TAG,
    KIND_OPERATING_POINT,
    KIND_PER_TAG,
    KIND_NONE,
)


class ThresholdArtifactError(ValueError):
    """A threshold artifact is missing, malformed or disagrees with the card."""


@dataclass(frozen=True)
class ThresholdArtifacts:
    """The parsed threshold information of one model.

    ``per_tag`` is a ``float32`` array indexed like the tag vocabulary, with
    ``NaN`` where a tag has no per-tag value.  ``calibration_table`` is the
    cl-tagger-v2 ``[n_tags, 100]`` float16 table: parsed and exposed, never
    applied (D-029).
    """

    slug: str
    kind: str = KIND_NONE
    source: str | None = None
    per_category: Mapping[str, float] = field(default_factory=dict)
    operating_point: float | None = None
    profiles: Mapping[str, float] = field(default_factory=dict)
    per_tag: np.ndarray | None = field(default=None, repr=False, compare=False)
    per_tag_column: str | None = None
    per_tag_enabled_by_default: bool = False
    calibration_table: np.ndarray | None = field(default=None, repr=False, compare=False)
    calibration_method: str | None = None
    tag_names_verified: bool | None = None

    @property
    def has_per_tag(self) -> bool:
        """Whether the model ships a per-tag threshold layer."""
        return self.per_tag is not None

    @property
    def has_artifact(self) -> bool:
        """Whether any calibrated threshold information is present."""
        return self.kind != KIND_NONE

    def per_tag_value(self, tag_index: int) -> float | None:
        """Return the per-tag value for *tag_index*, or ``None`` when absent."""
        if self.per_tag is None:
            return None
        value = float(self.per_tag[tag_index])
        return None if math.isnan(value) else value


def empty_artifacts(slug: str) -> ThresholdArtifacts:
    """The artifact-free state (WD v3 x5, ashen, cl-tagger -> 0.5)."""
    return ThresholdArtifacts(slug=slug, kind=KIND_NONE)


# ---------------------------------------------------------------------------
# resolve — the D-030 precedence chain
# ---------------------------------------------------------------------------


def _lookup_user_value(
    user_values: Mapping[Any, float] | None, slug: str | None, category: str
) -> float | None:
    if not user_values:
        return None
    if slug is not None and (slug, category) in user_values:
        value = user_values[(slug, category)]
        if value is not None:
            return float(value)
    if category in user_values:
        value = user_values[category]
        if value is not None:
            return float(value)
    return None


def resolve(
    model: Any,
    tag_index: int,
    user_values: Mapping[Any, float] | None = None,
    per_tag_layer: bool | None = None,
) -> float:
    """Resolve the effective threshold for one tag of *model* (D-030).

    *model* is anything with ``categories`` (canonical id per tag index),
    ``threshold_artifacts()`` and optionally ``slug`` — a ``TagDecoder``.
    *user_values* maps canonical category ids (or ``(slug, category)`` pairs)
    to the user's value for this model; missing/``None`` entries are unset.
    *per_tag_layer* overrides the model default (``None`` = use the artifact's
    default: on only for cl-tagger-v2).

    Returns the first match of: per-tag layer -> user value -> per-category
    artifact -> operating point -> 0.5.
    """
    artifacts = model.threshold_artifacts()
    categories = model.categories
    n_tags = len(categories)
    if not 0 <= tag_index < n_tags:
        raise IndexError(
            f"{getattr(model, 'slug', '<model>')}: tag index {tag_index} outside [0, {n_tags})"
        )
    category = str(categories[tag_index])

    layer_enabled = (
        artifacts.per_tag_enabled_by_default if per_tag_layer is None else bool(per_tag_layer)
    )
    if layer_enabled:
        value = artifacts.per_tag_value(tag_index)
        if value is not None:
            return value

    user_value = _lookup_user_value(user_values, getattr(model, "slug", None), category)
    if user_value is not None:
        return user_value

    if category in artifacts.per_category:
        return float(artifacts.per_category[category])

    if artifacts.operating_point is not None:
        return float(artifacts.operating_point)

    return DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# parsers
# ---------------------------------------------------------------------------


def _read_json(path: Path, slug: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ThresholdArtifactError(f"{slug}: cannot read {Path(path).name}: {exc}") from exc


def parse_animetimm_thresholds(
    path: str | Path,
    code_to_category: Mapping[str, str],
    *,
    slug: str,
    per_tag: np.ndarray | None = None,
    per_tag_column: str | None = None,
) -> ThresholdArtifacts:
    """Parse animetimm's ``thresholds.csv`` (category code -> threshold).

    *code_to_category* maps the CSV's integer category codes (0/4/9) to the
    canonical ids (built from ``categories.json`` / the card by the decoder).
    *per_tag* is the ``best_threshold`` column read by the decoder.
    """
    path = Path(path)
    per_category: dict[str, float] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = [name.strip() for name in (reader.fieldnames or [])]
            for required in ("category", "threshold"):
                if required not in fields:
                    raise ThresholdArtifactError(
                        f"{slug}: {path.name}: missing column {required!r} (have {fields})"
                    )
            for row in reader:
                if not any(str(cell).strip() for cell in row.values() if cell is not None):
                    continue
                row = {
                    (key.strip() if isinstance(key, str) else key): value
                    for key, value in row.items()
                }
                code = str(row["category"]).strip()
                if code not in code_to_category:
                    raise ThresholdArtifactError(
                        f"{slug}: {path.name}: unknown category code {code!r}"
                    )
                category = code_to_category[code]
                try:
                    value = float(row["threshold"])
                except (TypeError, ValueError) as exc:
                    raise ThresholdArtifactError(
                        f"{slug}: {path.name}: bad threshold {row.get('threshold')!r}"
                    ) from exc
                per_category[category] = value
    except OSError as exc:
        raise ThresholdArtifactError(f"{slug}: cannot read {path.name}: {exc}") from exc

    if not per_category:
        raise ThresholdArtifactError(f"{slug}: {path.name}: no threshold rows")

    has_per_tag = per_tag is not None
    return ThresholdArtifacts(
        slug=slug,
        kind=KIND_PER_CATEGORY_AND_PER_TAG if has_per_tag else KIND_PER_CATEGORY,
        source=path.name,
        per_category=per_category,
        per_tag=per_tag,
        per_tag_column=per_tag_column,
        per_tag_enabled_by_default=False,
    )


def parse_pixai_thresholds(
    category_best_threshold: Mapping[str, Any], *, slug: str
) -> ThresholdArtifacts:
    """Parse pixai's ``config.json`` ``category_best_threshold``."""
    if not isinstance(category_best_threshold, Mapping) or not category_best_threshold:
        raise ThresholdArtifactError(f"{slug}: config.json: category_best_threshold is missing")
    per_category: dict[str, float] = {}
    for label, value in category_best_threshold.items():
        try:
            category = map_category(str(label))
        except ValueError as exc:
            raise ThresholdArtifactError(f"{slug}: category_best_threshold: {exc}") from exc
        per_category[category] = float(value)
    return ThresholdArtifacts(
        slug=slug,
        kind=KIND_PER_CATEGORY,
        source="config.json:category_best_threshold",
        per_category=per_category,
    )


def operating_point_artifacts(
    slug: str,
    *,
    operating_point: float | None,
    profiles: Mapping[str, float] | None = None,
    source: str | None = None,
) -> ThresholdArtifacts:
    """An artifact with one operating point (danbooru, camie)."""
    if operating_point is None:
        raise ThresholdArtifactError(f"{slug}: operating point is missing")
    return ThresholdArtifacts(
        slug=slug,
        kind=KIND_OPERATING_POINT,
        source=source,
        operating_point=float(operating_point),
        profiles={str(k): float(v) for k, v in (profiles or {}).items()},
    )


def parse_camie_thresholds(path: str | Path, *, slug: str) -> ThresholdArtifacts:
    """Parse camie's ``full_validation_results.json`` OVERALL rows.

    Each row is ``{CATEGORY, PROFILE, THRESHOLD, MICRO-F1, MACRO-F1}``; the
    OVERALL rows give one threshold per profile (``MACRO OPT`` 0.4918,
    ``MICRO OPT`` / ``BALANCED`` 0.6143).  ``MACRO OPT`` is the default
    operating point (the README-recommended one).
    """
    path = Path(path)
    data = _read_json(path, slug)
    results = data.get("results") if isinstance(data, Mapping) else None
    if not isinstance(results, list):
        raise ThresholdArtifactError(f"{slug}: {path.name}: missing results list")

    profiles: dict[str, float] = {}
    for row in results:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("CATEGORY", "")).strip().upper() != "OVERALL":
            continue
        profile = str(row.get("PROFILE", "")).strip()
        if not profile:
            continue
        try:
            threshold = float(row["THRESHOLD"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ThresholdArtifactError(
                f"{slug}: {path.name}: bad THRESHOLD in profile {profile!r}"
            ) from exc
        if profile in profiles and not math.isclose(profiles[profile], threshold, abs_tol=1e-12):
            raise ThresholdArtifactError(
                f"{slug}: {path.name}: conflicting thresholds for profile {profile!r}"
            )
        profiles[profile] = threshold

    if not profiles:
        raise ThresholdArtifactError(f"{slug}: {path.name}: no OVERALL profile rows")
    default_profile = "MACRO OPT" if "MACRO OPT" in profiles else None
    if default_profile is None:
        raise ThresholdArtifactError(
            f"{slug}: {path.name}: no 'MACRO OPT' profile (have {sorted(profiles)})"
        )
    return ThresholdArtifacts(
        slug=slug,
        kind=KIND_OPERATING_POINT,
        source=path.name,
        operating_point=profiles[default_profile],
        profiles=profiles,
    )


def parse_cl_tagger_v2_metrics(
    path: str | Path, *, slug: str, tag_names: Sequence[str]
) -> ThresholdArtifacts:
    """Parse cl-tagger-v2's ``model_tag_metrics.npz``.

    ``best_thr`` (float32, ``[n_tags]``) is the per-tag layer (on by default —
    the model has no per-category artifact).  ``tag_names`` is an object array
    (``allow_pickle=True``) and must equal the vocabulary order.  The
    ``calibration_table`` (float16, ``[n_tags, 100]``) is parsed and exposed
    but never applied (D-029).
    """
    path = Path(path)
    try:
        with np.load(path, allow_pickle=True) as data:
            keys = set(data.files)
            if "best_thr" not in keys:
                raise ThresholdArtifactError(f"{slug}: {path.name}: missing best_thr")
            best_thr = np.asarray(data["best_thr"], dtype=np.float32)
            if "tag_names" not in keys:
                raise ThresholdArtifactError(f"{slug}: {path.name}: missing tag_names")
            names_array = data["tag_names"]
            names = [str(item) for item in names_array.tolist()]
            calibration_table = None
            calibration_method = None
            if "calibration_table" in keys:
                calibration_table = np.asarray(data["calibration_table"])
            if "calib_method" in keys:
                raw_method = data["calib_method"]
                calibration_method = str(raw_method.reshape(-1)[0]) if raw_method.size else None
    except ThresholdArtifactError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise ThresholdArtifactError(f"{slug}: cannot read {path.name}: {exc}") from exc

    expected = list(tag_names)
    if best_thr.shape != (len(expected),):
        raise ThresholdArtifactError(
            f"{slug}: {path.name}: best_thr shape {best_thr.shape} != ({len(expected)},)"
        )
    if len(names) != len(expected):
        raise ThresholdArtifactError(
            f"{slug}: {path.name}: tag_names has {len(names)} entries, expected {len(expected)}"
        )
    for index, (got, want) in enumerate(zip(names, expected)):
        if got != want:
            raise ThresholdArtifactError(
                f"{slug}: {path.name}: tag_names[{index}] is {got!r} but the vocabulary has {want!r}"
            )
    if calibration_table is not None and calibration_table.shape[0] != len(expected):
        raise ThresholdArtifactError(
            f"{slug}: {path.name}: calibration_table shape {calibration_table.shape} "
            f"does not match {len(expected)} tags"
        )

    return ThresholdArtifacts(
        slug=slug,
        kind=KIND_PER_TAG,
        source=path.name,
        per_tag=best_thr,
        per_tag_column="best_thr",
        per_tag_enabled_by_default=True,
        calibration_table=calibration_table,
        calibration_method=calibration_method,
        tag_names_verified=True,
    )


def verify_against_card(
    artifacts: ThresholdArtifacts, spec: Any, code_to_category: Mapping[str, str] | None = None
) -> None:
    """Raise when a parsed artifact disagrees with the measured spec card."""
    thresholds = spec.tags.thresholds
    if artifacts.kind in (KIND_PER_CATEGORY, KIND_PER_CATEGORY_AND_PER_TAG):
        for item in thresholds.category_thresholds:
            if code_to_category is not None and item.category is not None:
                code = str(item.category)
                if code not in code_to_category:
                    raise ThresholdArtifactError(
                        f"{spec.slug}: card category code {code!r} not in the metadata map"
                    )
                category = code_to_category[code]
            else:
                category = map_category(item.name)
            if category in artifacts.per_category:
                got = artifacts.per_category[category]
                if not math.isclose(got, item.threshold, abs_tol=1e-6):
                    raise ThresholdArtifactError(
                        f"{spec.slug}: per-category threshold for {category!r} is {got} "
                        f"but the card says {item.threshold}"
                    )
        for label, value in thresholds.per_category.items():
            category = map_category(label)
            if category in artifacts.per_category:
                got = artifacts.per_category[category]
                if not math.isclose(got, float(value), abs_tol=1e-6):
                    raise ThresholdArtifactError(
                        f"{spec.slug}: per-category threshold for {category!r} is {got} "
                        f"but the card says {value}"
                    )
    if artifacts.kind == KIND_OPERATING_POINT:
        if thresholds.macro_f1_optimal is not None and artifacts.operating_point is not None:
            if not math.isclose(
                artifacts.operating_point, thresholds.macro_f1_optimal, abs_tol=1e-6
            ):
                raise ThresholdArtifactError(
                    f"{spec.slug}: operating point {artifacts.operating_point} != card "
                    f"macro_f1_optimal {thresholds.macro_f1_optimal}"
                )
        for profile, value in thresholds.profiles.items():
            if profile in artifacts.profiles and not math.isclose(
                artifacts.profiles[profile], float(value), abs_tol=1e-6
            ):
                raise ThresholdArtifactError(
                    f"{spec.slug}: profile {profile!r} is {artifacts.profiles[profile]} "
                    f"but the card says {value}"
                )
    if artifacts.per_tag is not None and thresholds.per_tag_threshold_range is not None:
        low, high = thresholds.per_tag_threshold_range
        if artifacts.per_tag is not None:
            finite = artifacts.per_tag[~np.isnan(artifacts.per_tag)]
            if finite.size:
                got_low, got_high = float(finite.min()), float(finite.max())
                if not (math.isclose(got_low, low, abs_tol=1e-4) and math.isclose(got_high, high, abs_tol=1e-4)):
                    raise ThresholdArtifactError(
                        f"{spec.slug}: per-tag range {got_low:g}..{got_high:g} != card {low:g}..{high:g}"
                    )


__all__ = [
    "DEFAULT_THRESHOLD",
    "KINDS",
    "KIND_NONE",
    "KIND_OPERATING_POINT",
    "KIND_PER_CATEGORY",
    "KIND_PER_CATEGORY_AND_PER_TAG",
    "KIND_PER_TAG",
    "ThresholdArtifactError",
    "ThresholdArtifacts",
    "empty_artifacts",
    "operating_point_artifacts",
    "parse_animetimm_thresholds",
    "parse_camie_thresholds",
    "parse_cl_tagger_v2_metrics",
    "parse_pixai_thresholds",
    "resolve",
    "verify_against_card",
]
