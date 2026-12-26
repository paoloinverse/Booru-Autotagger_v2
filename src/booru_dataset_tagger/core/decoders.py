"""The five tag decoders: raw model output -> dense probabilities (SPEC §1.2).

Every decoder owns the model's tag vocabulary (``names``), the canonical
category id per tag (D-016 via :func:`core.categories.map_category`), the
rating tag indices read from the spec card *and verified against the
metadata*, and the parsed threshold artifacts (:mod:`core.thresholds`).

``decode(raw, apply_sigmoid=...)`` turns the backend's ``[B, n_classes]``
array into dense ``float32`` probabilities.  The sigmoid policy is per model
and never inferred from the values: ``apply_sigmoid = (spec.output_kind ==
"logits")`` — WD v3 ONNX x5 and danbooru ``model_prob.onnx`` are ``probs``
(sigmoid already included) and must not be sigmoided twice; the other 11
emit raw logits.

A tag-count mismatch between the metadata and ``spec.tags.n_tags`` raises
:class:`TagCountMismatchError` (the caller marks the model ``invalid``); it is
not a crash.  Unknown category labels raise :class:`DecoderError` — never a
silent drop.  All reads are stdlib ``csv``/``json`` + numpy (D-014, no
pandas).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from . import thresholds as _thresholds
from .categories import map_category
from .model_specs import ModelSpec
from .thresholds import ThresholdArtifactError, ThresholdArtifacts


class DecoderError(ValueError):
    """Tag metadata could not be decoded; the model is ``invalid``, not a crash."""


class TagCountMismatchError(DecoderError):
    """The metadata's tag count disagrees with ``spec.tags.n_tags``."""

    def __init__(
        self, slug: str, expected: int, found: int, source: str | None = None
    ) -> None:
        self.slug = slug
        self.expected = int(expected)
        self.found = int(found)
        self.source = source
        where = f" in {source}" if source else ""
        super().__init__(
            f"{slug}: tag metadata count mismatch: expected {self.expected} tags, "
            f"found {self.found}{where}"
        )


class RatingTagMismatchError(DecoderError):
    """The metadata's tag name at a card rating index is not the card's name."""

    def __init__(self, slug: str, index: int, expected: str, found: str) -> None:
        self.slug = slug
        self.index = index
        self.expected = expected
        self.found = found
        super().__init__(
            f"{slug}: rating tag at index {index} is {found!r} in the metadata, "
            f"but the spec card says {expected!r}"
        )


@runtime_checkable
class TagDecoder(Protocol):
    """Names, categories, rating indices, sigmoid policy and threshold artifacts."""

    slug: str
    names: list[str]
    categories: np.ndarray  # index -> canonical category id (D-016)
    rating_indices: dict[str, int]  # rating name -> index (may be empty)

    def decode(self, raw: np.ndarray, *, apply_sigmoid: bool) -> np.ndarray:
        """Return dense ``[B, n_tags]`` ``float32`` probabilities."""

    def threshold_artifacts(self) -> ThresholdArtifacts:
        """Return the model's parsed threshold artifacts."""


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid computed in float64, returned as float32.

    Matches the handoff's ``1 / (1 + exp(-x))`` in float64 followed by a
    float32 cast, without overflowing for large negative logits.
    """
    x = np.asarray(values, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp = np.exp(x[~positive])
    out[~positive] = exp / (1.0 + exp)
    return out.astype(np.float32)


def sigmoid_policy(spec: ModelSpec) -> bool:
    """Whether the decoder must apply the sigmoid for *spec* (never inferred)."""
    return spec.output_kind == "logits"


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _normalise_code(value: Any) -> str:
    """Normalise a CSV category code (``0``, ``0.0``, ``"4"``) to ``"0"``/``"4"``."""
    text = str(value).strip()
    try:
        return str(int(float(text)))
    except (TypeError, ValueError):
        return text


def _map_label(slug: str, label: Any) -> str:
    try:
        return map_category(str(label))
    except ValueError as exc:
        raise DecoderError(f"{slug}: {exc}") from exc


def _load_json(path: Path, slug: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DecoderError(f"{slug}: cannot read {Path(path).name}: {exc}") from exc


def _read_categories_file(path: Path, slug: str) -> dict[str, str]:
    """Parse animetimm's ``categories.json`` (``[{category, name}, ...]``)."""
    data = _load_json(path, slug)
    mapping: dict[str, str] = {}
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, Mapping) or "category" not in item or "name" not in item:
                raise DecoderError(f"{slug}: {path.name}: expected {{category, name}} entries")
            mapping[_normalise_code(item["category"])] = str(item["name"])
    elif isinstance(data, Mapping):
        for key, value in data.items():
            mapping[_normalise_code(key)] = str(value)
    else:
        raise DecoderError(f"{slug}: {path.name}: expected a list or an object")
    if not mapping:
        raise DecoderError(f"{slug}: {path.name}: no categories")
    return mapping


def _csv_code_to_category(spec: ModelSpec, local_dir: Path) -> dict[str, str]:
    """Build the CSV category-code -> canonical-id map (categories.json / card)."""
    slug = spec.slug
    from_card: dict[str, str] = {}
    for key, value in spec.tags.categories.items():
        if not isinstance(value, str):
            raise DecoderError(
                f"{slug}: tags.categories is not a code -> label map ({key!r}: {value!r})"
            )
        from_card[_normalise_code(key)] = value

    from_file: dict[str, str] = {}
    if spec.tags.categories_file:
        path = Path(local_dir) / spec.tags.categories_file
        if path.is_file():
            from_file = _read_categories_file(path, slug)

    merged = dict(from_card)
    for code, label in from_file.items():
        if code in merged and _map_label(slug, merged[code]) != _map_label(slug, label):
            raise DecoderError(
                f"{slug}: {spec.tags.categories_file} disagrees with the card for "
                f"category code {code!r}: {label!r} vs {merged[code]!r}"
            )
        merged[code] = label

    if not merged:
        raise DecoderError(f"{slug}: no category map (categories.json or the card)")
    return {code: _map_label(slug, label) for code, label in merged.items()}


def _rating_indices(spec: ModelSpec, names: Sequence[str]) -> dict[str, int]:
    """Read the rating indices from the card and verify the metadata names."""
    indices: dict[str, int] = {}
    for rating in spec.tags.rating_tags:
        if not 0 <= rating.index < len(names):
            raise RatingTagMismatchError(
                spec.slug, rating.index, rating.name, f"<out of range for {len(names)} tags>"
            )
        actual = names[rating.index]
        if actual != rating.name:
            raise RatingTagMismatchError(spec.slug, rating.index, rating.name, actual)
        indices[rating.name] = rating.index
    return indices


def _read_per_tag_column(
    spec: ModelSpec, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], source: str
) -> tuple[np.ndarray | None, str | None]:
    column = spec.tags.thresholds.per_tag_threshold_column
    if not column:
        return None, None
    if column not in fieldnames:
        raise DecoderError(f"{spec.slug}: {source}: per-tag threshold column {column!r} is missing")
    values = np.full(len(rows), np.nan, dtype=np.float32)
    for index, row in enumerate(rows):
        cell = row.get(column)
        text = "" if cell is None else str(cell).strip()
        if not text:
            continue
        try:
            values[index] = float(text)
        except ValueError as exc:
            raise DecoderError(
                f"{spec.slug}: {source}: row {index}: bad {column!r} value {cell!r}"
            ) from exc
    return values, column


class BaseTagDecoder:
    """Common state and the shared ``decode`` / ``threshold_artifacts`` logic."""

    def __init__(
        self,
        *,
        slug: str,
        names: Sequence[str],
        categories: Sequence[str],
        rating_indices: Mapping[str, int],
        artifacts: ThresholdArtifacts,
        source: str | None = None,
    ) -> None:
        self.slug = slug
        self.names = [str(name) for name in names]
        self.categories = np.asarray([str(category) for category in categories], dtype=object)
        self.rating_indices = {str(k): int(v) for k, v in rating_indices.items()}
        self._artifacts = artifacts
        self.source = source
        if len(self.categories) != len(self.names):
            raise ValueError(
                f"{slug}: {len(self.categories)} categories for {len(self.names)} tag names"
            )

    @property
    def n_tags(self) -> int:
        return len(self.names)

    def decode(self, raw: np.ndarray, *, apply_sigmoid: bool) -> np.ndarray:
        array = np.asarray(raw, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(
                f"{self.slug}: expected a [B, {len(self.names)}] array, got shape {array.shape}"
            )
        if array.shape[1] != len(self.names):
            raise ValueError(
                f"{self.slug}: expected {len(self.names)} classes, got {array.shape[1]}"
            )
        if apply_sigmoid:
            return sigmoid(array)
        return np.ascontiguousarray(array, dtype=np.float32)

    def threshold_artifacts(self) -> ThresholdArtifacts:
        return self._artifacts

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{type(self).__name__}(slug={self.slug!r}, n_tags={len(self.names)}, "
            f"thresholds={self._artifacts.kind!r})"
        )


# ---------------------------------------------------------------------------
# SelectedTagsCsvDecoder — animetimm x6, WD v3 x5, ashen, danbooru (13 models)
# ---------------------------------------------------------------------------


class SelectedTagsCsvDecoder(BaseTagDecoder):
    """``selected_tags.csv`` read with the stdlib ``csv`` module (D-014).

    The ``category`` column holds integer codes (0/4/9; danbooru 0 only) that
    are mapped to canonical ids through ``categories.json`` (animetimm) or the
    card's ``categories`` map.  animetimm's extra ``best_threshold`` column is
    the per-tag threshold layer.
    """

    @classmethod
    def from_model_dir(cls, spec: ModelSpec, local_dir: str | Path) -> "SelectedTagsCsvDecoder":
        directory = Path(local_dir)
        path = directory / spec.tags.file
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = [name.strip() for name in (reader.fieldnames or [])]
                rows = [
                    {key.strip() if isinstance(key, str) else key: value for key, value in row.items()}
                    for row in reader
                ]
        except OSError as exc:
            raise DecoderError(f"{spec.slug}: cannot read {path.name}: {exc}") from exc

        rows = [
            row for row in rows if any(str(v).strip() for v in row.values() if v is not None)
        ]
        if "name" not in fieldnames or "category" not in fieldnames:
            raise DecoderError(
                f"{spec.slug}: {path.name}: expected name and category columns, got {fieldnames}"
            )
        if len(rows) != spec.tags.n_tags:
            raise TagCountMismatchError(
                spec.slug, spec.tags.n_tags, len(rows), source=spec.tags.file
            )

        names = [str(row["name"]) for row in rows]
        code_map = _csv_code_to_category(spec, directory)
        categories: list[str] = []
        for index, row in enumerate(rows):
            code = _normalise_code(row["category"])
            if code not in code_map:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: row {index}: unknown category code {code!r}"
                )
            categories.append(code_map[code])

        rating_indices = _rating_indices(spec, names)
        per_tag, per_tag_column = _read_per_tag_column(spec, rows, fieldnames, path.name)
        artifacts = _csv_artifacts(spec, directory, code_map, per_tag, per_tag_column)
        return cls(
            slug=spec.slug,
            names=names,
            categories=categories,
            rating_indices=rating_indices,
            artifacts=artifacts,
            source=spec.tags.file,
        )


def _csv_artifacts(
    spec: ModelSpec,
    directory: Path,
    code_map: Mapping[str, str],
    per_tag: np.ndarray | None,
    per_tag_column: str | None,
) -> ThresholdArtifacts:
    thresholds = spec.tags.thresholds
    if thresholds.file:
        path = directory / thresholds.file
        if not path.is_file():
            raise ThresholdArtifactError(f"{spec.slug}: threshold artifact not found: {path}")
        if thresholds.file == "thresholds.csv":
            artifacts = _thresholds.parse_animetimm_thresholds(
                path,
                code_map,
                slug=spec.slug,
                per_tag=per_tag,
                per_tag_column=per_tag_column,
            )
            _thresholds.verify_against_card(artifacts, spec, code_to_category=code_map)
            return artifacts
        raise DecoderError(
            f"{spec.slug}: unsupported CSV-family threshold artifact {thresholds.file!r}"
        )
    if thresholds.macro_f1_optimal is not None:
        profiles = {"macro_f1": float(thresholds.macro_f1_optimal)}
        if thresholds.micro_f1_optimal is not None:
            profiles["micro_f1"] = float(thresholds.micro_f1_optimal)
        artifacts = _thresholds.operating_point_artifacts(
            spec.slug,
            operating_point=float(thresholds.macro_f1_optimal),
            profiles=profiles,
            source="spec card (README / predict.py --thr)",
        )
        _thresholds.verify_against_card(artifacts, spec)
        return artifacts
    return _thresholds.empty_artifacts(spec.slug)


# ---------------------------------------------------------------------------
# TagMappingJsonDecoder — cl-tagger
# ---------------------------------------------------------------------------


class TagMappingJsonDecoder(BaseTagDecoder):
    """``cl_tagger_1_02/tag_mapping.json``: ``{"<idx>": {"tag", "category"}}``.

    Category labels are ``Rating``/``General``/``Meta``/``Character``/
    ``Copyright``/``Artist``/``Model``/``Quality``.  No threshold artifact.
    """

    @classmethod
    def from_model_dir(cls, spec: ModelSpec, local_dir: str | Path) -> "TagMappingJsonDecoder":
        directory = Path(local_dir)
        path = directory / spec.tags.file
        data = _load_json(path, spec.slug)
        if not isinstance(data, Mapping):
            raise DecoderError(f"{spec.slug}: {path.name}: expected an object")
        expected = spec.tags.n_tags
        if len(data) != expected:
            raise TagCountMismatchError(spec.slug, expected, len(data), source=spec.tags.file)

        names: list[str] = []
        categories: list[str] = []
        for index in range(expected):
            item = data.get(str(index))
            if not isinstance(item, Mapping) or "tag" not in item or "category" not in item:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: entry {index} is missing tag/category"
                )
            names.append(str(item["tag"]))
            categories.append(_map_label(spec.slug, item["category"]))

        rating_indices = _rating_indices(spec, names)
        return cls(
            slug=spec.slug,
            names=names,
            categories=categories,
            rating_indices=rating_indices,
            artifacts=_thresholds.empty_artifacts(spec.slug),
            source=spec.tags.file,
        )


# ---------------------------------------------------------------------------
# CamieMetadataDecoder — camie-tagger-v2
# ---------------------------------------------------------------------------


class CamieMetadataDecoder(BaseTagDecoder):
    """``camie-tagger-v2-metadata.json``: ``dataset_info.tag_mapping``.

    ``idx_to_tag`` + ``tag_to_category``; 7 lowercase categories
    (artist/character/copyright/general/meta/rating/year); ratings 20–23
    (``rating_general`` … ``rating_explicit``).  Thresholds come from
    ``full_validation_results.json`` (one operating point per profile).
    """

    @classmethod
    def from_model_dir(cls, spec: ModelSpec, local_dir: str | Path) -> "CamieMetadataDecoder":
        directory = Path(local_dir)
        path = directory / spec.tags.file
        data = _load_json(path, spec.slug)
        try:
            dataset_info = data["dataset_info"]
            tag_mapping = dataset_info["tag_mapping"]
            idx_to_tag = tag_mapping["idx_to_tag"]
            tag_to_category = tag_mapping["tag_to_category"]
        except (KeyError, TypeError) as exc:
            raise DecoderError(
                f"{spec.slug}: {path.name}: expected dataset_info.tag_mapping."
                "idx_to_tag / tag_to_category"
            ) from exc
        if not isinstance(idx_to_tag, Mapping) or not isinstance(tag_to_category, Mapping):
            raise DecoderError(f"{spec.slug}: {path.name}: tag mapping entries must be objects")

        declared = dataset_info.get("total_tags")
        if declared is not None and int(declared) != len(idx_to_tag):
            raise DecoderError(
                f"{spec.slug}: {path.name}: total_tags {declared} != {len(idx_to_tag)} idx_to_tag entries"
            )
        expected = spec.tags.n_tags
        if len(idx_to_tag) != expected:
            raise TagCountMismatchError(
                spec.slug, expected, len(idx_to_tag), source=spec.tags.file
            )

        names: list[str] = []
        categories: list[str] = []
        for index in range(expected):
            name = idx_to_tag.get(str(index))
            if name is None:
                raise DecoderError(f"{spec.slug}: {path.name}: idx_to_tag[{index}] is missing")
            name = str(name)
            if name not in tag_to_category:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: tag {name!r} has no tag_to_category entry"
                )
            names.append(name)
            categories.append(_map_label(spec.slug, tag_to_category[name]))

        rating_indices = _rating_indices(spec, names)
        artifacts = _camie_artifacts(spec, directory)
        return cls(
            slug=spec.slug,
            names=names,
            categories=categories,
            rating_indices=rating_indices,
            artifacts=artifacts,
            source=spec.tags.file,
        )


def _camie_artifacts(spec: ModelSpec, directory: Path) -> ThresholdArtifacts:
    thresholds = spec.tags.thresholds
    if thresholds.file:
        path = directory / thresholds.file
        if not path.is_file():
            raise ThresholdArtifactError(f"{spec.slug}: threshold artifact not found: {path}")
        artifacts = _thresholds.parse_camie_thresholds(path, slug=spec.slug)
        _thresholds.verify_against_card(artifacts, spec)
        return artifacts
    if thresholds.macro_f1_optimal is not None:
        return _thresholds.operating_point_artifacts(
            spec.slug,
            operating_point=float(thresholds.macro_f1_optimal),
            profiles=dict(thresholds.profiles),
            source="spec card",
        )
    return _thresholds.empty_artifacts(spec.slug)


# ---------------------------------------------------------------------------
# PixaiConfigDecoder — pixai-tagger-v1
# ---------------------------------------------------------------------------


class PixaiConfigDecoder(BaseTagDecoder):
    """``config.json``: ``tags[]`` in output order + ``tags_split``.

    ``tags_split`` is ``[["general", 15043], …]`` (6 categories incl.
    ``style``); ratings 30873–30876 (``rating:s``, ``rating:g``, ``rating:q``,
    ``rating:e``).  The same file carries ``category_best_threshold`` — the
    per-category threshold artifact.
    """

    @classmethod
    def from_model_dir(cls, spec: ModelSpec, local_dir: str | Path) -> "PixaiConfigDecoder":
        directory = Path(local_dir)
        path = directory / spec.tags.file
        data = _load_json(path, spec.slug)
        if not isinstance(data, Mapping):
            raise DecoderError(f"{spec.slug}: {path.name}: expected an object")
        tags = data.get("tags")
        tags_split = data.get("tags_split")
        if not isinstance(tags, list):
            raise DecoderError(f"{spec.slug}: {path.name}: expected a tags list")
        if not isinstance(tags_split, list) or not tags_split:
            raise DecoderError(f"{spec.slug}: {path.name}: expected a tags_split list")

        expected = spec.tags.n_tags
        if len(tags) != expected:
            raise TagCountMismatchError(spec.slug, expected, len(tags), source=spec.tags.file)

        names = [str(tag) for tag in tags]
        categories: list[str] = []
        for item in tags_split:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: tags_split entries must be [category, count]"
                )
            label, count = item[0], item[1]
            try:
                count_int = int(count)
            except (TypeError, ValueError) as exc:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: bad tags_split count {count!r}"
                ) from exc
            if count_int < 0:
                raise DecoderError(f"{spec.slug}: {path.name}: negative tags_split count")
            categories.extend([_map_label(spec.slug, label)] * count_int)
        if len(categories) != len(names):
            raise DecoderError(
                f"{spec.slug}: {path.name}: tags_split covers {len(categories)} tags, "
                f"tags[] has {len(names)}"
            )

        # the card's tags.categories is a label -> count map for pixai: verify it
        card_counts = {
            _map_label(spec.slug, label): int(value)
            for label, value in spec.tags.categories.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        if card_counts and len(card_counts) == len(spec.tags.categories):
            split_counts: dict[str, int] = {}
            for item in tags_split:
                category = _map_label(spec.slug, item[0])
                split_counts[category] = split_counts.get(category, 0) + int(item[1])
            if split_counts != card_counts:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: tags_split counts {split_counts} "
                    f"disagree with the card {card_counts}"
                )

        rating_indices = _rating_indices(spec, names)
        artifacts = _thresholds.parse_pixai_thresholds(
            data.get("category_best_threshold"), slug=spec.slug
        )
        _thresholds.verify_against_card(artifacts, spec)
        return cls(
            slug=spec.slug,
            names=names,
            categories=categories,
            rating_indices=rating_indices,
            artifacts=artifacts,
            source=spec.tags.file,
        )


# ---------------------------------------------------------------------------
# ModelVocabularyJsonDecoder — cl-tagger-v2
# ---------------------------------------------------------------------------


class ModelVocabularyJsonDecoder(BaseTagDecoder):
    """``v2_01a/model_vocabulary.json``: ``idx_to_tag`` + ``tag_to_category``.

    Ratings are scattered (explicit 12672, general 15632, questionable 34491,
    sensitive 37462).  Thresholds come from ``v2_01a/model_tag_metrics.npz``:
    ``best_thr`` is the per-tag layer (on by default — no per-category
    artifact); the calibration table is parsed and exposed but never applied
    (D-029).
    """

    @classmethod
    def from_model_dir(cls, spec: ModelSpec, local_dir: str | Path) -> "ModelVocabularyJsonDecoder":
        directory = Path(local_dir)
        path = directory / spec.tags.file
        data = _load_json(path, spec.slug)
        if not isinstance(data, Mapping):
            raise DecoderError(f"{spec.slug}: {path.name}: expected an object")
        idx_to_tag = data.get("idx_to_tag")
        tag_to_category = data.get("tag_to_category")
        if not isinstance(idx_to_tag, Mapping) or not isinstance(tag_to_category, Mapping):
            raise DecoderError(f"{spec.slug}: {path.name}: expected idx_to_tag and tag_to_category")

        declared = data.get("num_tags")
        if declared is not None and int(declared) != len(idx_to_tag):
            raise DecoderError(
                f"{spec.slug}: {path.name}: num_tags {declared} != {len(idx_to_tag)} idx_to_tag entries"
            )
        expected = spec.tags.n_tags
        if len(idx_to_tag) != expected:
            raise TagCountMismatchError(spec.slug, expected, len(idx_to_tag), source=spec.tags.file)

        names: list[str] = []
        categories: list[str] = []
        for index in range(expected):
            name = idx_to_tag.get(str(index))
            if name is None:
                raise DecoderError(f"{spec.slug}: {path.name}: idx_to_tag[{index}] is missing")
            name = str(name)
            if name not in tag_to_category:
                raise DecoderError(
                    f"{spec.slug}: {path.name}: tag {name!r} has no tag_to_category entry"
                )
            names.append(name)
            categories.append(_map_label(spec.slug, tag_to_category[name]))

        rating_indices = _rating_indices(spec, names)
        artifacts = _cl_tagger_v2_artifacts(spec, directory, names)
        return cls(
            slug=spec.slug,
            names=names,
            categories=categories,
            rating_indices=rating_indices,
            artifacts=artifacts,
            source=spec.tags.file,
        )


def _cl_tagger_v2_artifacts(
    spec: ModelSpec, directory: Path, names: Sequence[str]
) -> ThresholdArtifacts:
    thresholds = spec.tags.thresholds
    if not thresholds.file:
        return _thresholds.empty_artifacts(spec.slug)
    path = directory / thresholds.file
    if not path.is_file():
        raise ThresholdArtifactError(f"{spec.slug}: threshold artifact not found: {path}")
    artifacts = _thresholds.parse_cl_tagger_v2_metrics(path, slug=spec.slug, tag_names=names)
    _thresholds.verify_against_card(artifacts, spec)
    return artifacts


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------

DECODER_CLASSES: dict[str, type] = {
    "selected_tags.csv": SelectedTagsCsvDecoder,
    "tag_mapping.json": TagMappingJsonDecoder,
    "camie-tagger-v2-metadata.json": CamieMetadataDecoder,
    "config.json": PixaiConfigDecoder,
    "model_vocabulary.json": ModelVocabularyJsonDecoder,
}


def decoder_class_for(spec: ModelSpec) -> type:
    """Return the decoder class for a spec card, from its tag metadata file."""
    filename = Path(spec.tags.file).name
    try:
        return DECODER_CLASSES[filename]
    except KeyError:
        raise DecoderError(
            f"{spec.slug}: no decoder for tag metadata file {spec.tags.file!r}"
        ) from None


def build_decoder(spec: ModelSpec, local_dir: str | Path) -> TagDecoder:
    """Read the tag metadata of *spec* from *local_dir* into its decoder."""
    return decoder_class_for(spec).from_model_dir(spec, Path(local_dir))


__all__ = [
    "DECODER_CLASSES",
    "BaseTagDecoder",
    "CamieMetadataDecoder",
    "DecoderError",
    "ModelVocabularyJsonDecoder",
    "PixaiConfigDecoder",
    "RatingTagMismatchError",
    "SelectedTagsCsvDecoder",
    "TagCountMismatchError",
    "TagDecoder",
    "TagMappingJsonDecoder",
    "build_decoder",
    "decoder_class_for",
    "sigmoid",
    "sigmoid_policy",
]
