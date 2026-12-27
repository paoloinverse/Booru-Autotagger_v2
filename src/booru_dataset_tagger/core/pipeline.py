"""The pure decision pipeline: dense probabilities in, ordered tags out (DESIGN §4).

Every rule of ``SPEC.md`` §1.2 *Decoding, thresholds and MCut*, *Positive tag
promotion* and *List immunity* and §1.1 *Category Filtering & Tag Topology*:

* :func:`resolve_thresholds` — the D-030 precedence chain per model and tag
  (delegates to :func:`core.thresholds.resolve`);
* :func:`mcut` — the dynamic cutoff (filter >= 0.05, sort descending, midpoint
  of the largest adjacent gap, 0.5 fallback);
* :func:`ensemble_average` — the arithmetic mean per tag over the active
  models whose vocabulary contains it (D-017), order-independent;
* :func:`promote` — the D-003 promotion curve (knee 0.9, asymptote 1.0);
* :func:`filter_negatives` — case-insensitive substring drop;
* :func:`apply_categories` — the category toggles;
* :func:`order_and_cap` — the D-016 bin order and the max-tag cap;
* :func:`effective_flags` — the D-001 nearest ancestor-or-self immunity
  resolution;
* :func:`validate_positives` — the positive-entry vocabulary check;
* :func:`run_pipeline` / :func:`evaluate_pipeline` — the whole decision.

This module is pure numpy + stdlib: no Qt, no backend, no model objects and
no I/O.  Result and request types live here so subplan 09's ``InferenceEngine``
can build an :class:`ImageResult` from an :class:`~core.pipeline.PipelineOutcome`.

**D-017 — never average thresholds.**  Each active model compares its own
probability with its own resolved threshold; a tag is emitted when at least
one model clears its own threshold; the reported score is the arithmetic mean
over the active models whose vocabulary contains the tag.  MCut, when on,
replaces that comparison for the image (computed on the *un-promoted* ensemble
scores); the per-model values are left untouched and come back when MCut is
off.

**Merged tag category (D-033, proposed).**  A tag can exist in several
vocabularies with different categories (4,470 shared tags across the 17
models, e.g. ``asian`` is ``general`` in animetimm/WD v3 and ``meta`` in
cl-tagger).  The pipeline takes the category (and the vocabulary spelling)
from the first active model in **ascending slug order** whose vocabulary
contains the tag, and reports ``sources`` in the same order — deterministic
and independent of the order of the ``per_model`` mapping, so concurrent and
serial schedules produce the same row.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .categories import CATEGORY_ORDER
from .thresholds import ThresholdArtifacts, empty_artifacts
from .thresholds import resolve as _resolve_threshold

#: MCut ignores scores below this probability (SPEC §1.2).
MCUT_MIN_PROBABILITY = 0.05
#: MCut falls back to this when fewer than two scores reach the floor.
MCUT_FALLBACK = 0.5
#: Promotion knee: scores above it enter the exponential tail (D-003).
PROMOTION_KNEE = 0.9
#: Width of the promotion tail: ``0.9 + 0.1 * (1 - exp(-(s - 0.9) / 0.1))``.
PROMOTION_TAIL = 0.1
#: Default and user-configurable range of the maximum tag count (SPEC §1.1).
DEFAULT_MAX_TAGS = 75
MIN_MAX_TAGS = 10
MAX_MAX_TAGS = 300

__all__ = [
    "DEFAULT_MAX_TAGS",
    "MAX_MAX_TAGS",
    "MCUT_FALLBACK",
    "MCUT_MIN_PROBABILITY",
    "MIN_MAX_TAGS",
    "PROMOTION_KNEE",
    "PROMOTION_TAIL",
    "EnsembleEntry",
    "ImageResult",
    "ImmunityFlags",
    "ModelOutput",
    "PipelineOutcome",
    "PositiveValidation",
    "PredictOptions",
    "RejectedPositive",
    "TagResult",
    "apply_categories",
    "clamp_max_tags",
    "effective_flags",
    "ensemble_average",
    "evaluate_pipeline",
    "filter_negatives",
    "mcut",
    "normalize_positives",
    "order_and_cap",
    "promote",
    "resolve_threshold",
    "resolve_thresholds",
    "run_pipeline",
    "validate_positives",
]


# ---------------------------------------------------------------------------
# result and request objects (DESIGN §4.8 and §5)
# ---------------------------------------------------------------------------


@dataclass
class ModelOutput:
    """One model's dense probability vector for one image (DESIGN §4.8).

    ``probs`` is a 1-D ``[n_tags]`` float32 vector (a ``[1, n_tags]`` row is
    squeezed); ``names`` and ``categories`` follow the vocabulary order and
    ``categories`` is an object array of canonical category ids (D-016).

    ``artifacts`` carries the model's parsed threshold artifacts (from its
    decoder) so a threshold change can re-filter an :class:`ImageResult`
    without a second inference run; ``None`` means the artifact-free default
    (0.5) and is the right value for hand-made test vectors.
    """

    slug: str
    probs: np.ndarray
    names: list[str]
    categories: np.ndarray
    embedding: np.ndarray | None = None
    artifacts: ThresholdArtifacts | None = None

    def __post_init__(self) -> None:
        probs = np.asarray(self.probs, dtype=np.float32)
        if probs.ndim == 2 and probs.shape[0] == 1:
            probs = probs[0]
        if probs.ndim != 1:
            raise ValueError(
                f"{self.slug}: probs must be a 1-D [n_tags] vector, got shape {probs.shape}"
            )
        names = [str(name) for name in self.names]
        categories = np.asarray(self.categories, dtype=object)
        if categories.ndim != 1:
            raise ValueError(
                f"{self.slug}: categories must be a 1-D array, got shape {categories.shape}"
            )
        if probs.shape[0] != len(names):
            raise ValueError(
                f"{self.slug}: {probs.shape[0]} probabilities for {len(names)} tag names"
            )
        if categories.shape[0] != len(names):
            raise ValueError(
                f"{self.slug}: {categories.shape[0]} categories for {len(names)} tag names"
            )
        self.probs = np.ascontiguousarray(probs, dtype=np.float32)
        self.names = names
        self.categories = categories


@dataclass
class TagResult:
    """One emitted tag (DESIGN §4.8).

    ``score`` is the ensemble mean (or the promoted score when ``promoted``);
    ``category`` is a canonical category id (D-016); ``sources`` are the
    contributing model slugs in ascending order (D-017).
    """

    tag: str
    score: float
    category: str
    promoted: bool
    sources: tuple[str, ...]

    def __post_init__(self) -> None:
        self.tag = str(self.tag)
        self.score = float(self.score)
        self.category = str(self.category)
        self.promoted = bool(self.promoted)
        if isinstance(self.sources, str):
            self.sources = (self.sources,)
        else:
            self.sources = tuple(str(source) for source in self.sources)


@dataclass
class ImageResult:
    """The decision result of one image (DESIGN §4.8).

    ``per_model`` keeps the dense vectors so the raw export and a threshold
    change never need a second inference run; ``mcut_threshold`` is the
    dynamic cutoff when MCut was on and ``None`` when it was off; ``errors``
    carries per-image problems reported by the engine.
    """

    path: Path
    tags: list[TagResult]
    per_model: dict[str, ModelOutput]
    mcut_threshold: float | None = None
    errors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.tags = list(self.tags)
        self.per_model = dict(self.per_model)
        if self.errors is None:
            self.errors = []
        else:
            self.errors = [str(error) for error in self.errors]


@dataclass
class PredictOptions:
    """The per-request decision options (DESIGN §5 ``PredictOptions``).

    * ``user_thresholds`` — per-model user values keyed by canonical category
      id or ``(slug, category)`` (the pair wins); ``None``/absent = unset, so
      clearing a value restores the model's artifact default (D-030);
    * ``per_tag_layers`` — ``slug -> bool``; ``None`` (or an absent slug)
      uses the artifact default (on only for cl-tagger-v2);
    * ``mcut`` — dynamic cutoff on/off; when on it replaces the per-model
      comparison for the image;
    * ``enabled_categories`` — canonical category ids to keep (a collection or
      the config's ``{category: bool}`` mapping); ``None`` = all;
    * ``max_tags`` — cap applied after category and negative filtering
      (10–300, default 75); ``None`` means no cap (used by the recorded-output
      check, never by the GUI/config);
    * ``positives`` — ``(tag, coefficient)`` pairs (the config's
      ``{"tag": ..., "coefficient": ...}`` objects are accepted too);
    * ``negatives`` — negative substrings;
    * ``immune_negatives`` / ``immune_positives`` — the D-001 per-image
      immunity flags (from :func:`effective_flags`);
    * ``static_threshold`` — an optional request-level threshold (MCP
      ``{"mode": "static", "value": ...}``) applied to every model's own
      probability instead of its resolved threshold; MCut wins when both are
      set (SPEC: MCut overrides all of the above for the image).
    """

    user_thresholds: Mapping[Any, float] | None = None
    per_tag_layers: Mapping[str, bool | None] | None = None
    mcut: bool = False
    enabled_categories: Collection[str] | Mapping[str, bool] | None = None
    max_tags: int | None = DEFAULT_MAX_TAGS
    positives: Sequence[tuple[str, float] | Mapping[str, Any]] = ()
    negatives: Sequence[str] = ()
    immune_negatives: bool = False
    immune_positives: bool = False
    static_threshold: float | None = None

    def __post_init__(self) -> None:
        self.positives = tuple(normalize_positives(self.positives))
        negatives = self.negatives
        if isinstance(negatives, str):
            negatives = (negatives,)
        self.negatives = tuple(str(item) for item in (negatives or ()))
        if self.max_tags is not None:
            if isinstance(self.max_tags, bool) or not isinstance(self.max_tags, int):
                raise ValueError(f"max_tags must be an int or None, got {self.max_tags!r}")
            if not MIN_MAX_TAGS <= self.max_tags <= MAX_MAX_TAGS:
                raise ValueError(
                    f"max_tags must be in [{MIN_MAX_TAGS}, {MAX_MAX_TAGS}] or None, "
                    f"got {self.max_tags}"
                )
        if self.static_threshold is not None:
            value = float(self.static_threshold)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"static_threshold must be in [0.0, 1.0], got {self.static_threshold!r}"
                )
            self.static_threshold = value
        self.mcut = bool(self.mcut)
        self.immune_negatives = bool(self.immune_negatives)
        self.immune_positives = bool(self.immune_positives)


@dataclass(frozen=True)
class EnsembleEntry:
    """One tag of the ensemble merge (before thresholds/promotion)."""

    tag: str
    score: float
    category: str
    sources: tuple[str, ...]


@dataclass
class PipelineOutcome:
    """The result of :func:`evaluate_pipeline`: tags plus the recorded MCut cutoff."""

    tags: list[TagResult]
    mcut_threshold: float | None = None


@dataclass(frozen=True)
class ImmunityFlags:
    """The effective D-001 immunity flags of one node."""

    immune_negatives: bool = False
    immune_positives: bool = False


@dataclass(frozen=True)
class RejectedPositive:
    """A positive entry rejected by :func:`validate_positives`."""

    tag: str
    coefficient: float | None
    message: str


@dataclass
class PositiveValidation:
    """The outcome of :func:`validate_positives`.

    ``valid`` holds ``(vocabulary_spelling, coefficient)`` pairs ready for
    :class:`PredictOptions.positives`; ``rejected`` holds the entries that did
    not pass, each with a human-readable message (also listed in
    ``warnings``).
    """

    valid: list[tuple[str, float]]
    rejected: list[RejectedPositive]
    warnings: list[str]


# ---------------------------------------------------------------------------
# threshold resolution — the D-030 chain through core.thresholds.resolve
# ---------------------------------------------------------------------------


class _ThresholdView:
    """Adapter that gives a :class:`ModelOutput` the decoder threshold API."""

    __slots__ = ("_artifacts", "categories", "slug")

    def __init__(self, slug: str, categories: np.ndarray, artifacts: ThresholdArtifacts) -> None:
        self.slug = slug
        self.categories = categories
        self._artifacts = artifacts

    def threshold_artifacts(self) -> ThresholdArtifacts:
        return self._artifacts


def _as_threshold_view(model: Any) -> Any:
    """Return an object ``core.thresholds.resolve`` can read.

    Decoders (anything with a callable ``threshold_artifacts()``) are passed
    through unchanged; a :class:`ModelOutput` (or any object with
    ``categories`` and an optional ``artifacts``) is wrapped, using
    :func:`core.thresholds.empty_artifacts` when no artifact is attached.
    """
    if callable(getattr(model, "threshold_artifacts", None)):
        return model
    slug = str(getattr(model, "slug", "<model>"))
    categories = np.asarray(model.categories, dtype=object)
    artifacts = getattr(model, "artifacts", None)
    if artifacts is None:
        artifacts = empty_artifacts(slug)
    return _ThresholdView(slug, categories, artifacts)


def resolve_threshold(
    model: Any,
    tag_index: int,
    user_values: Mapping[Any, float] | None = None,
    per_tag_layer: bool | None = None,
) -> float:
    """Resolve the effective threshold of one tag (D-030, via ``thresholds.resolve``)."""
    return _resolve_threshold(
        _as_threshold_view(model), tag_index, user_values, per_tag_layer
    )


def resolve_thresholds(
    model: Any,
    user_values: Mapping[Any, float] | None = None,
    per_tag_layer: bool | None = None,
) -> np.ndarray:
    """Resolve the effective threshold of every tag of *model* as ``[n_tags]`` float64.

    *model* is a decoder (``categories``, ``threshold_artifacts()``, ``slug``)
    or a :class:`ModelOutput` carrying ``artifacts``.  Each element is
    :func:`core.thresholds.resolve` of its index, so the D-030 chain is the
    single source of truth: per-tag layer -> user value -> per-category
    artifact -> operating point -> 0.5.  ``user_values`` keyed by a
    ``(slug, category)`` pair wins over the bare category; ``None``/absent
    entries are unset and restore the artifact value.
    """
    view = _as_threshold_view(model)
    n_tags = len(view.categories)
    thresholds = np.empty(n_tags, dtype=np.float64)
    for index in range(n_tags):
        thresholds[index] = _resolve_threshold(view, index, user_values, per_tag_layer)
    return thresholds


# ---------------------------------------------------------------------------
# MCut — the dynamic cutoff (SPEC §1.2, DESIGN §4.4)
# ---------------------------------------------------------------------------


def mcut(scores: Iterable[float] | np.ndarray) -> float:
    """Return the MCut dynamic threshold of *scores*.

    ``p = [s for s in scores if s >= 0.05]`` sorted descending; with at least
    two values, the midpoint of the largest adjacent gap
    ``(p[k] + p[k + 1]) / 2`` where ``k = argmax(p[i] - p[i + 1])``.  The
    edge cases are defined as follows:

    * fewer than two values reach 0.05 (empty, single value, all below the
      floor) -> ``0.5`` (the documented fallback);
    * all values equal -> every gap is 0 and the common value is returned
      (``argmax`` picks index 0, so ``(v + v) / 2 == v``);
    * tied largest gaps -> ``argmax`` returns the first index, i.e. the gap
      at the highest scores (the first in descending order).
    """
    if isinstance(scores, np.ndarray):
        values = np.asarray(scores, dtype=np.float64).ravel()
    else:
        values = np.fromiter((float(score) for score in scores), dtype=np.float64)
    selected = values[values >= MCUT_MIN_PROBABILITY]
    if selected.size < 2:
        return MCUT_FALLBACK
    selected = np.sort(selected)[::-1]
    gaps = selected[:-1] - selected[1:]
    k = int(np.argmax(gaps))
    return float((selected[k] + selected[k + 1]) / 2.0)


# ---------------------------------------------------------------------------
# ensemble average (D-017)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ModelView:
    slug: str
    output: ModelOutput
    probs: np.ndarray
    names: tuple[str, ...]
    categories: np.ndarray


def _normalise_model_outputs(
    per_model: Mapping[str, ModelOutput] | Sequence[ModelOutput],
) -> list[_ModelView]:
    """Validate *per_model* and return the views in canonical (ascending slug) order."""
    if isinstance(per_model, Mapping):
        items: list[tuple[str, ModelOutput]] = []
        for key, output in per_model.items():
            if not isinstance(output, ModelOutput):
                raise TypeError(
                    f"per_model[{key!r}] must be a ModelOutput, got {type(output).__name__}"
                )
            if output.slug != key:
                raise ValueError(
                    f"per_model key {key!r} does not match ModelOutput.slug {output.slug!r}"
                )
            items.append((str(key), output))
    else:
        items = []
        seen_slugs: set[str] = set()
        for output in per_model:
            if not isinstance(output, ModelOutput):
                raise TypeError(
                    f"per_model entries must be ModelOutput, got {type(output).__name__}"
                )
            if output.slug in seen_slugs:
                raise ValueError(f"duplicate model slug in per_model: {output.slug!r}")
            seen_slugs.add(output.slug)
            items.append((output.slug, output))

    views: list[_ModelView] = []
    for slug, output in sorted(items, key=lambda item: item[0]):
        if not slug:
            raise ValueError("model slug must be non-empty")
        names = tuple(output.names)
        seen_names: set[str] = set()
        for name in names:
            if name in seen_names:
                raise ValueError(f"{slug}: duplicate tag name {name!r} in the vocabulary")
            seen_names.add(name)
        views.append(
            _ModelView(
                slug=slug,
                output=output,
                probs=np.asarray(output.probs, dtype=np.float32),
                names=names,
                categories=np.asarray(output.categories, dtype=object),
            )
        )
    return views


def _ensemble_from_views(views: Sequence[_ModelView]) -> dict[str, EnsembleEntry]:
    if not views:
        return {}
    if len(views) == 1:
        view = views[0]
        return {
            name: EnsembleEntry(
                tag=name,
                score=float(view.probs[index]),
                category=str(view.categories[index]),
                sources=(view.slug,),
            )
            for index, name in enumerate(view.names)
        }

    # Accumulate in ascending slug order in float64: the mean is then exactly
    # the same whatever order the caller's per_model mapping was built in.
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    categories: dict[str, str] = {}
    sources: dict[str, list[str]] = {}
    for view in views:
        probs = view.probs
        for index, name in enumerate(view.names):
            value = float(probs[index])
            if name in totals:
                totals[name] += value
                counts[name] += 1
                sources[name].append(view.slug)
            else:
                totals[name] = value
                counts[name] = 1
                categories[name] = str(view.categories[index])
                sources[name] = [view.slug]
    return {
        name: EnsembleEntry(
            tag=name,
            score=totals[name] / counts[name],
            category=categories[name],
            sources=tuple(sources[name]),
        )
        for name in totals
    }


def ensemble_average(
    per_model: Mapping[str, ModelOutput] | Sequence[ModelOutput],
) -> dict[str, EnsembleEntry]:
    """Merge the active models' dense vectors into one score per tag (D-017).

    For every tag name in the union of the active models' vocabularies the
    score is the arithmetic mean over the active models whose vocabulary
    contains it (a single model reduces to its own probability).  ``sources``
    lists the contributing slugs in ascending order; the category and the
    vocabulary spelling come from the first active model in that order
    (D-033, proposed).  The result is independent of the order of
    *per_model*.
    """
    return _ensemble_from_views(_normalise_model_outputs(per_model))


# ---------------------------------------------------------------------------
# positive promotion (D-003)
# ---------------------------------------------------------------------------


def promote(score: float, coefficient: float) -> float:
    """Promote *score* by *coefficient* with the D-003 curve.

    ``s = p * (1 + c)``; ``s <= 0.9`` -> ``s``; above the knee
    ``0.9 + 0.1 * (1 - exp(-(s - 0.9) / 0.1))`` — monotone, continuous with
    matching slope at 0.9 and never reaching 1.0.  ``c = 0`` is a no-op (the
    identity, including above the knee: the cap exists only to absorb a
    boost), and ``c = 1`` doubles the score below the knee.
    """
    p = float(score)
    c = float(coefficient)
    if not math.isfinite(c) or c < 0.0:
        raise ValueError(f"promotion coefficient must be a finite number >= 0, got {coefficient!r}")
    if c == 0.0:
        return p
    boosted = p * (1.0 + c)
    if boosted <= PROMOTION_KNEE:
        return boosted
    promoted = PROMOTION_KNEE + PROMOTION_TAIL * (
        1.0 - math.exp(-(boosted - PROMOTION_KNEE) / PROMOTION_TAIL)
    )
    # The exponential tail is evaluated in float64; for a huge boost the
    # formula can round to exactly 1.0, so clamp to the largest float below 1.
    if promoted >= 1.0:
        return math.nextafter(1.0, 0.0)
    return promoted


# ---------------------------------------------------------------------------
# negatives, categories, ordering and cap
# ---------------------------------------------------------------------------


def filter_negatives(
    tags: Sequence[TagResult],
    negatives: Iterable[str],
    *,
    immune: bool = False,
) -> list[TagResult]:
    """Drop every tag whose name contains a negative substring (case-insensitive).

    ``immune=True`` skips the filter for the image (``immune_negatives``,
    D-001).  The promoted-tag vs negative collision is resolved in the list
    editor (D-002), not per image: this filter is mechanical.
    """
    result = list(tags)
    if immune:
        return result
    if isinstance(negatives, str):
        negatives = [negatives]
    needles: list[str] = []
    for item in negatives or ():
        text = str(item).strip().lower()
        if text:
            needles.append(text)
    if not needles:
        return result
    return [
        tag
        for tag in result
        if not any(needle in tag.tag.lower() for needle in needles)
    ]


def apply_categories(
    tags: Sequence[TagResult],
    enabled: Collection[str] | Mapping[str, bool] | str | None,
) -> list[TagResult]:
    """Drop tags whose canonical category is not enabled.

    *enabled* is ``None`` (all categories), a collection of canonical ids, a
    single id, or the config's ``{category: bool}`` mapping.  Unknown ids
    raise ``ValueError`` (D-016: an unknown label is an error, never a silent
    drop).  The per-model extras (``artist``, ``style``, ``year``) are toggled
    like the seven canonical categories.
    """
    result = list(tags)
    if enabled is None:
        return result
    if isinstance(enabled, Mapping):
        allowed: set[str] = set()
        for category, is_on in enabled.items():
            if category not in CATEGORY_ORDER:
                raise ValueError(f"unknown category id: {category!r}")
            if is_on:
                allowed.add(category)
    elif isinstance(enabled, str):
        if enabled not in CATEGORY_ORDER:
            raise ValueError(f"unknown category id: {enabled!r}")
        allowed = {enabled}
    else:
        allowed = set(enabled)
        unknown = sorted(category for category in allowed if category not in CATEGORY_ORDER)
        if unknown:
            raise ValueError(f"unknown category id(s): {unknown}")
    return [tag for tag in result if tag.category in allowed]


_CATEGORY_RANK: dict[str, int] = {
    category: index for index, category in enumerate(CATEGORY_ORDER)
}


def order_and_cap(
    tags: Sequence[TagResult], max_tags: int | None = DEFAULT_MAX_TAGS
) -> list[TagResult]:
    """Order by the D-016 bins and truncate to *max_tags*.

    Bins: ``general -> quality -> character -> copyright -> rating -> meta ->
    model -> extras`` (``artist``, ``style``, ``year`` — alphabetical, the
    tail of :data:`core.categories.CATEGORY_ORDER`).  Within a bin, descending
    score, ties broken by tag name ascending.  ``max_tags=None`` means no
    cap; the user-configurable range is 10–300 (default 75) and is enforced
    by :func:`clamp_max_tags` / the config and GUI layers.
    """
    def sort_key(tag: TagResult) -> tuple[int, float, str]:
        try:
            rank = _CATEGORY_RANK[tag.category]
        except KeyError as exc:
            raise ValueError(
                f"unknown category id {tag.category!r} for tag {tag.tag!r}"
            ) from exc
        return (rank, -tag.score, tag.tag)

    ordered = sorted(tags, key=sort_key)
    if max_tags is None:
        return ordered
    limit = int(max_tags)
    if limit < 0:
        raise ValueError(f"max_tags must be >= 0 or None, got {max_tags!r}")
    return ordered[:limit]


def clamp_max_tags(value: int | None) -> int:
    """Clamp a max-tag value into the user-configurable 10–300 range (default 75)."""
    if value is None:
        return DEFAULT_MAX_TAGS
    return max(MIN_MAX_TAGS, min(MAX_MAX_TAGS, int(value)))


# ---------------------------------------------------------------------------
# positive entry validation
# ---------------------------------------------------------------------------


def normalize_positives(entries: Iterable[Any] | None) -> list[tuple[str, float]]:
    """Normalise positive entries to ``(tag, coefficient)`` pairs.

    Accepts ``(tag, coefficient)`` pairs, the config's ``{"tag": ...,
    "coefficient": ...}`` mappings and objects with those attributes.
    """
    out: list[tuple[str, float]] = []
    for entry in entries or ():
        if isinstance(entry, Mapping):
            if "tag" not in entry or "coefficient" not in entry:
                raise ValueError(
                    f"positive entry must have 'tag' and 'coefficient': {entry!r}"
                )
            tag = entry["tag"]
            coefficient = entry["coefficient"]
        elif isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ValueError(
                    f"positive entry must be a (tag, coefficient) pair, got {entry!r}"
                )
            tag, coefficient = entry
        elif hasattr(entry, "tag") and hasattr(entry, "coefficient"):
            tag, coefficient = entry.tag, entry.coefficient
        else:
            raise ValueError(f"unsupported positive entry: {entry!r}")
        if not isinstance(tag, str):
            raise ValueError(f"positive tag must be a string, got {tag!r}")
        try:
            value = float(coefficient)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"positive coefficient for {tag!r} must be a number, got {coefficient!r}"
            ) from exc
        out.append((tag, value))
    return out


def _vocabulary_lookup(vocabularies: Any) -> dict[str, str]:
    """Build ``lowercased name -> vocabulary spelling`` over loaded vocabularies."""
    lookup: dict[str, str] = {}

    def add(names: Iterable[str]) -> None:
        for name in names:
            text = str(name)
            lookup.setdefault(text.lower(), text)

    if isinstance(vocabularies, Mapping):
        for key in sorted(vocabularies):
            value = vocabularies[key]
            names = getattr(value, "names", None)
            add(names if names is not None else value)
    elif hasattr(vocabularies, "names"):
        add(vocabularies.names)
    else:
        for value in vocabularies:
            names = getattr(value, "names", None)
            add(names if names is not None else value)
    return lookup


def validate_positives(
    positives: Iterable[Any] | None, vocabularies: Any
) -> PositiveValidation:
    """Validate positive entries against the loaded vocabularies.

    Matching is on the exact tag name, case-insensitive; a valid entry is
    returned with the **vocabulary spelling** so the emitted tag uses it.  An
    entry that is not in any loaded vocabulary (or has an empty tag or an
    invalid coefficient) is rejected with a message and a warning.  Duplicate
    entries are kept in order; :func:`run_pipeline` uses the last one.
    """
    entries = normalize_positives(positives)
    lookup = _vocabulary_lookup(vocabularies)
    valid: list[tuple[str, float]] = []
    rejected: list[RejectedPositive] = []
    warnings: list[str] = []
    for tag, coefficient in entries:
        stripped = tag.strip()
        if not stripped:
            message = "positive entry rejected: empty tag name"
            rejected.append(RejectedPositive(tag=tag, coefficient=coefficient, message=message))
            warnings.append(message)
            continue
        if not math.isfinite(coefficient) or coefficient < 0.0:
            message = (
                f"positive tag {stripped!r} rejected: coefficient must be a finite "
                f"number >= 0, got {coefficient!r}"
            )
            rejected.append(
                RejectedPositive(tag=tag, coefficient=coefficient, message=message)
            )
            warnings.append(message)
            continue
        spelling = lookup.get(stripped.lower())
        if spelling is None:
            message = (
                f"positive tag {stripped!r} rejected: not in the vocabulary of any "
                "loaded model"
            )
            rejected.append(
                RejectedPositive(tag=tag, coefficient=coefficient, message=message)
            )
            warnings.append(message)
            continue
        valid.append((spelling, coefficient))
    return PositiveValidation(valid=valid, rejected=rejected, warnings=warnings)


# ---------------------------------------------------------------------------
# immunity — nearest ancestor-or-self (D-001)
# ---------------------------------------------------------------------------


_DRIVE_RE = re.compile(r"^[A-Za-z]:/")


def _is_absolute_posix(text: str) -> bool:
    return text.startswith("/") or bool(_DRIVE_RE.match(text))


def _normalise_posix(text: str) -> str:
    """Normalise a relative POSIX path: separators, `.`/`..`, trailing slash."""
    normalised = posixpath.normpath(str(text).replace("\\", "/"))
    if normalised == ".":
        return ""
    return normalised


def _normalise_node_path(path: str | Path, root: str | Path | None) -> str:
    text = os.fspath(path).replace("\\", "/")
    if _is_absolute_posix(text):
        if root is None:
            raise ValueError(
                "effective_flags: an absolute path needs root=... (the dataset root); "
                "pass the path relative to the dataset root instead"
            )
        root_norm = _normalise_posix(os.fspath(root))
        node_norm = posixpath.normpath(text)
        if root_norm in ("", "."):
            raise ValueError("effective_flags: root must be an absolute path")
        if root_norm != "/":
            root_norm = root_norm.rstrip("/")
        if node_norm == root_norm:
            rel = ""
        else:
            prefix = root_norm if root_norm.endswith("/") else root_norm + "/"
            if not node_norm.startswith(prefix):
                raise ValueError(
                    f"effective_flags: path {os.fspath(path)!r} is not inside root "
                    f"{os.fspath(root)!r}"
                )
            rel = node_norm[len(prefix):]
    else:
        rel = _normalise_posix(text)
    if rel == ".." or rel.startswith(("../", "/")):
        raise ValueError(f"effective_flags: path {os.fspath(path)!r} escapes the dataset root")
    return rel


def _ancestors(relative: str) -> list[str]:
    if not relative:
        return [""]
    parts = relative.split("/")
    return ["/".join(parts[:index]) for index in range(len(parts), 0, -1)] + [""]


def effective_flags(
    path: str | Path,
    immunity_map: Mapping[str, Mapping[str, Any]] | None,
    *,
    root: str | Path | None = None,
) -> ImmunityFlags:
    """Resolve the effective immunity flags of *path* (D-001).

    ``immunity_map`` is the config's ``{"relative_path": {"immune_negatives":
    bool, "immune_positives": bool}}``, relative to the dataset root.  Each
    flag resolves independently to the **nearest ancestor-or-self** entry
    that sets it (an entry may carry both keys or only one); when no entry
    sets a flag it stays ``False`` (the lists apply).  A child entry thus
    overrides its folder, and a folder can exempt everything below it.

    Path normalisation: ``path`` is interpreted relative to the dataset root
    (``Path`` or ``str``); backslashes become ``/``, ``.``/``..`` and repeated
    separators are collapsed, trailing slashes dropped, and the root is the
    empty key (``""`` or ``"."`` in the map).  An absolute ``path`` is made
    relative to *root* when *root* is given and rejected otherwise.  Map keys
    are normalised the same way to POSIX-style relative paths; an absolute
    key raises ``ValueError``.
    """
    relative = _normalise_node_path(path, root)
    if not immunity_map:
        return ImmunityFlags()
    entries: dict[str, Mapping[str, Any]] = {}
    for key, value in immunity_map.items():
        if not isinstance(value, Mapping):
            raise ValueError(f"immunity entry for {key!r} must be a mapping")
        key_text = str(key).replace("\\", "/")
        if _is_absolute_posix(key_text):
            raise ValueError(
                f"immunity map key {key!r} must be relative to the dataset root"
            )
        entries[_normalise_posix(key_text)] = value

    flags = {"immune_negatives": False, "immune_positives": False}
    remaining = {"immune_negatives", "immune_positives"}
    for candidate in _ancestors(relative):
        entry = entries.get(candidate)
        if entry is None:
            continue
        for flag in ("immune_negatives", "immune_positives"):
            if flag in remaining and entry.get(flag) is not None:
                flags[flag] = bool(entry[flag])
                remaining.discard(flag)
        if not remaining:
            break
    return ImmunityFlags(**flags)


# ---------------------------------------------------------------------------
# the whole decision
# ---------------------------------------------------------------------------


def evaluate_pipeline(
    per_model: Mapping[str, ModelOutput] | Sequence[ModelOutput],
    request: PredictOptions | None = None,
) -> PipelineOutcome:
    """Run the whole decision pipeline and return the tags plus the MCut cutoff.

    Order: ensemble average (D-017) -> MCut cutoff on the **un-promoted**
    ensemble scores when on -> promotion (D-003) -> threshold comparison
    (per-model D-017 rule, or the MCut cutoff, or the request-level static
    threshold) -> negative substrings -> category toggles -> D-016 ordering
    and max-tag cap.

    A promoted tag is kept even when it would miss the threshold; its reported
    score is the promoted score and it is flagged ``promoted``.  ``sources``
    and the merged category follow ascending slug order (D-033, proposed).
    The inputs (including ``request.user_thresholds`` and the models'
    artifacts) are never mutated.
    """
    options = request if request is not None else PredictOptions()
    views = _normalise_model_outputs(per_model)
    ensemble = _ensemble_from_views(views)

    cutoff: float | None = None
    if options.mcut:
        cutoff = mcut(entry.score for entry in ensemble.values())

    emitted: set[str] = set()
    if not options.mcut:
        for view in views:
            if options.static_threshold is not None:
                cleared = view.probs.astype(np.float64) >= options.static_threshold
            else:
                layer = None
                if options.per_tag_layers is not None:
                    layer = options.per_tag_layers.get(view.slug)
                thresholds = resolve_thresholds(
                    view.output, options.user_thresholds, layer
                )
                cleared = view.probs.astype(np.float64) >= thresholds
            for index in np.nonzero(cleared)[0]:
                emitted.add(view.names[int(index)])

    positive_map: dict[str, float] = {}
    if not options.immune_positives:
        for tag, coefficient in options.positives:
            positive_map[tag.lower()] = coefficient

    results: list[TagResult] = []
    for tag, entry in ensemble.items():
        score = entry.score
        promoted = False
        if not options.immune_positives:
            coefficient = positive_map.get(tag.lower())
            if coefficient is not None:
                score = promote(entry.score, coefficient)
                promoted = True
        if options.mcut:
            assert cutoff is not None
            keep = promoted or score >= cutoff
        else:
            keep = promoted or tag in emitted
        if not keep:
            continue
        results.append(
            TagResult(
                tag=tag,
                score=score,
                category=entry.category,
                promoted=promoted,
                sources=entry.sources,
            )
        )

    results = filter_negatives(
        results, options.negatives, immune=options.immune_negatives
    )
    results = apply_categories(results, options.enabled_categories)
    results = order_and_cap(results, options.max_tags)
    return PipelineOutcome(tags=results, mcut_threshold=cutoff)


def run_pipeline(
    per_model: Mapping[str, ModelOutput] | Sequence[ModelOutput],
    request: PredictOptions | None = None,
) -> list[TagResult]:
    """Run the whole decision pipeline and return the ordered :class:`TagResult` list.

    See :func:`evaluate_pipeline` for the rules and :func:`mcut` for the cutoff
    that :class:`ImageResult.mcut_threshold` records (use
    :func:`evaluate_pipeline` to get both in one call).
    """
    return evaluate_pipeline(per_model, request).tags
