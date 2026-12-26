"""Typed view of the bundled ``tagger_spec/v1`` model cards.

Every measured fact the rest of the application reads comes from the JSON
cards copied into ``booru_dataset_tagger/data/specs/`` by
``scripts/sync_model_specs.py``.  This module validates the card structure and
turns it into frozen dataclasses; errors name the slug and the offending field.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .categories import map_categories, ordered_category_ids

SPEC_SCHEMA = "tagger_spec/v1"


class SpecValidationError(ValueError):
    """A model card failed validation (message names the slug and field)."""


@dataclass(frozen=True)
class LoaderSpec:
    framework: str
    strategy: str
    arch: str
    weights_file: str
    custom_code: bool
    load_seconds: float
    n_params: int | None
    dtype: str
    peak_rss_mb: float


@dataclass(frozen=True)
class PreprocessSpec:
    source_of_truth: str
    resize_mode: str
    target_size: tuple[int, int]
    interpolation: str
    pad_color: str | None
    alpha: str
    channel_order: str
    scale: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    notes: str


@dataclass(frozen=True)
class RatingTag:
    index: int
    name: str


@dataclass(frozen=True)
class CategoryThreshold:
    category: int | None
    name: str
    threshold: float
    alpha: float | None = None


@dataclass(frozen=True)
class ThresholdSpec:
    file: str | None = None
    source: str | None = None
    category_thresholds: tuple[CategoryThreshold, ...] = ()
    per_category: Mapping[str, float] = field(default_factory=dict)
    per_tag_threshold_column: str | None = None
    per_tag_threshold_range: tuple[float, float] | None = None
    per_tag_threshold_mean: float | None = None
    recommended_single_threshold: float | None = None
    macro_f1_optimal: float | None = None
    micro_f1_optimal: float | None = None
    profiles: Mapping[str, float] = field(default_factory=dict)
    usage: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def has_artifact(self) -> bool:
        """Whether the model ships calibrated threshold information."""
        return bool(
            self.file
            or self.category_thresholds
            or self.per_category
            or self.per_tag_threshold_column
            or self.per_tag_threshold_range
            or self.profiles
            or self.recommended_single_threshold is not None
            or self.macro_f1_optimal is not None
            or self.micro_f1_optimal is not None
        )


@dataclass(frozen=True)
class TagSpec:
    file: str
    format: str
    columns: tuple[str, ...]
    n_tags: int
    categories: Mapping[str, Any]
    category_map: Mapping[str, str]
    category_order: tuple[str, ...]
    rating_tags: tuple[RatingTag, ...]
    thresholds: ThresholdSpec
    categories_file: str | None = None

    @property
    def rating_indices(self) -> dict[str, int]:
        """Rating name -> class index, preserving card order."""
        return {tag.name: tag.index for tag in self.rating_tags}


@dataclass(frozen=True)
class EmbeddingSpec:
    available: bool
    method: str
    dim: int
    verified: bool
    l2_norm_per_fixture: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchingSpec:
    supported: bool
    dynamic_batch: bool
    max_abs_diff_batch2_vs_single: float


@dataclass(frozen=True)
class RuntimeSpec:
    device: str
    threads: int
    dtype: str
    seconds_per_image: float
    peak_rss_mb: float
    preprocess_seconds_per_image: float
    load_cpu_seconds: float
    cpu_seconds_per_image: float
    cpu_seconds_total: float
    total_probe_seconds: float
    shards: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    schema: str
    slug: str
    repo: str
    group: Literal["A", "B", "C"]
    group_guide: str
    gated: bool
    license: str
    revision: str
    local_dir: str
    size_gb: float
    n_classes: int
    files: Mapping[str, Any]
    loader: LoaderSpec
    preprocess: PreprocessSpec
    input_name: str
    input_layout: Literal["NCHW", "NHWC"]
    input_shape: tuple[int | None, ...]
    output_kind: Literal["logits", "probs"]
    output_names: tuple[str, ...]
    main_output: str | None
    auxiliary_outputs: tuple[Mapping[str, Any], ...]
    tags: TagSpec
    embeddings: EmbeddingSpec
    batching: BatchingSpec
    runtime: RuntimeSpec
    gotchas: tuple[str, ...]
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def has_embeddings(self) -> bool:
        return self.embeddings.available

    @property
    def has_threshold_artifacts(self) -> bool:
        return self.tags.thresholds.has_artifact


def _fail(slug: str, field_name: str, message: str) -> None:
    raise SpecValidationError(f"{slug}: {field_name}: {message}")


def _mapping(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> Mapping[str, Any]:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if not isinstance(value, Mapping):
        _fail(slug, field_name, f"expected an object, got {type(value).__name__}")
    return value


def _str(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> str:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if not isinstance(value, str):
        _fail(slug, field_name, f"expected a string, got {type(value).__name__}")
    return value


def _optional_str(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> str | None:
    value = parent.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        _fail(slug, field_name, f"expected a string or null, got {type(value).__name__}")
    return value


def _int(parent: Mapping[str, Any], key: str, slug: str, field_name: str) -> int:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(slug, field_name, f"expected an integer, got {type(value).__name__}")
    return value


def _float(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> float:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(slug, field_name, f"expected a number, got {type(value).__name__}")
    return float(value)


def _optional_float(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> float | None:
    value = parent.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(slug, field_name, f"expected a number or null, got {type(value).__name__}")
    return float(value)


def _bool(parent: Mapping[str, Any], key: str, slug: str, field_name: str) -> bool:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"true", "yes", "auto", "1"}:
            return True
        if normalised in {"false", "no", "0", ""}:
            return False
    _fail(slug, field_name, f"expected a boolean, got {value!r}")


def _list(parent: Mapping[str, Any], key: str, slug: str, field_name: str) -> list[Any]:
    if key not in parent:
        _fail(slug, field_name, "is missing")
    value = parent[key]
    if not isinstance(value, list):
        _fail(slug, field_name, f"expected a list, got {type(value).__name__}")
    return value


def _string_list(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> tuple[str, ...]:
    values = _list(parent, key, slug, field_name)
    if not all(isinstance(item, str) for item in values):
        _fail(slug, field_name, "expected a list of strings")
    return tuple(values)


def _number_list(
    parent: Mapping[str, Any], key: str, slug: str, field_name: str
) -> tuple[float, ...]:
    values = _list(parent, key, slug, field_name)
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
        _fail(slug, field_name, "expected a list of numbers")
    return tuple(float(item) for item in values)


_GROUP_CHANGE_RE = re.compile(r"GROUP\s+CHANGE\s+([ABC])\s*->\s*([ABC])\s+CONFIRMED", re.IGNORECASE)


def _final_group(slug: str, group_guide: str, gotchas: tuple[str, ...]) -> str:
    """Resolve the final A/B/C group from the card facts.

    The cards carry ``group_guide`` plus a measured ``gotchas`` list.  A
    confirmed group change in the gotchas overrides the guide value (this is
    how ``cl-tagger-v2`` becomes B instead of the guide's C).
    """
    for gotcha in gotchas:
        match = _GROUP_CHANGE_RE.search(gotcha)
        if match:
            return match.group(2).upper()
    if group_guide in {"A", "B", "C"}:
        return group_guide
    _fail(slug, "group_guide", f"unknown group {group_guide!r}")
    raise AssertionError("unreachable")


def _load_thresholds(raw: Mapping[str, Any], slug: str) -> ThresholdSpec:
    if not raw:
        return ThresholdSpec(raw={})

    category_thresholds: list[CategoryThreshold] = []
    for item in raw.get("category_thresholds", []) or []:
        if not isinstance(item, Mapping):
            _fail(slug, "tags.thresholds.category_thresholds", "expected objects")
        category_thresholds.append(
            CategoryThreshold(
                category=item.get("category") if isinstance(item.get("category"), int) else None,
                name=str(item.get("name", "")),
                threshold=float(item.get("threshold", 0.0)),
                alpha=float(item["alpha"]) if isinstance(item.get("alpha"), (int, float)) else None,
            )
        )

    per_category: dict[str, float] = {}
    raw_per_category = raw.get("per_category")
    if isinstance(raw_per_category, Mapping):
        per_category = {str(key): float(value) for key, value in raw_per_category.items()}

    profiles: dict[str, float] = {}
    raw_profiles = raw.get("profiles")
    if isinstance(raw_profiles, Mapping):
        profiles = {str(key): float(value) for key, value in raw_profiles.items()}

    per_tag_range = raw.get("per_tag_threshold_range")
    range_tuple: tuple[float, float] | None = None
    if isinstance(per_tag_range, list) and len(per_tag_range) == 2:
        range_tuple = (float(per_tag_range[0]), float(per_tag_range[1]))

    return ThresholdSpec(
        file=raw.get("file") if isinstance(raw.get("file"), str) else None,
        source=raw.get("source") if isinstance(raw.get("source"), str) else None,
        category_thresholds=tuple(category_thresholds),
        per_category=per_category,
        per_tag_threshold_column=raw.get("per_tag_threshold_column")
        if isinstance(raw.get("per_tag_threshold_column"), str)
        else None,
        per_tag_threshold_range=range_tuple,
        per_tag_threshold_mean=float(raw["per_tag_threshold_mean"])
        if isinstance(raw.get("per_tag_threshold_mean"), (int, float))
        else None,
        recommended_single_threshold=float(raw["recommended_single_threshold"])
        if isinstance(raw.get("recommended_single_threshold"), (int, float))
        else None,
        macro_f1_optimal=float(raw["macro_f1_optimal"])
        if isinstance(raw.get("macro_f1_optimal"), (int, float))
        else None,
        micro_f1_optimal=float(raw["micro_f1_optimal"])
        if isinstance(raw.get("micro_f1_optimal"), (int, float))
        else None,
        profiles=profiles,
        usage=raw.get("usage") if isinstance(raw.get("usage"), str) else None,
        raw=raw,
    )


def load_spec(path: str | Path) -> ModelSpec:
    """Load and validate one ``tagger_spec/v1`` JSON card."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpecValidationError(f"{path.name}: cannot read card: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise SpecValidationError(f"{path.name}: card root must be an object")

    slug = raw.get("slug") if isinstance(raw.get("slug"), str) and raw.get("slug") else path.stem
    schema = _str(raw, "schema", slug, "schema")
    if schema != SPEC_SCHEMA:
        _fail(slug, "schema", f"expected {SPEC_SCHEMA!r}, got {schema!r}")

    group_guide = _str(raw, "group_guide", slug, "group_guide")
    gotchas_raw = raw.get("gotchas", [])
    if not isinstance(gotchas_raw, list) or not all(isinstance(item, str) for item in gotchas_raw):
        _fail(slug, "gotchas", "expected a list of strings")
    gotchas = tuple(gotchas_raw)
    group = _final_group(slug, group_guide, gotchas)

    loader_raw = _mapping(raw, "loader", slug, "loader")
    n_params_raw = loader_raw.get("n_params")
    if n_params_raw is not None and (isinstance(n_params_raw, bool) or not isinstance(n_params_raw, int)):
        _fail(slug, "loader.n_params", "expected an integer or null")
    loader = LoaderSpec(
        framework=_str(loader_raw, "framework", slug, "loader.framework"),
        strategy=_str(loader_raw, "strategy", slug, "loader.strategy"),
        arch=_str(loader_raw, "arch", slug, "loader.arch"),
        weights_file=_str(loader_raw, "weights_file", slug, "loader.weights_file"),
        custom_code=_bool(loader_raw, "custom_code", slug, "loader.custom_code"),
        load_seconds=_float(loader_raw, "load_seconds", slug, "loader.load_seconds"),
        n_params=n_params_raw,
        dtype=_str(loader_raw, "dtype", slug, "loader.dtype"),
        peak_rss_mb=_float(loader_raw, "peak_rss_mb", slug, "loader.peak_rss_mb"),
    )

    preprocess_raw = _mapping(raw, "preprocess", slug, "preprocess")
    target_size_raw = _list(preprocess_raw, "target_size", slug, "preprocess.target_size")
    if len(target_size_raw) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in target_size_raw):
        _fail(slug, "preprocess.target_size", "expected two integers")
    preprocess = PreprocessSpec(
        source_of_truth=_str(preprocess_raw, "source_of_truth", slug, "preprocess.source_of_truth"),
        resize_mode=_str(preprocess_raw, "resize_mode", slug, "preprocess.resize_mode"),
        target_size=(int(target_size_raw[0]), int(target_size_raw[1])),
        interpolation=_str(preprocess_raw, "interpolation", slug, "preprocess.interpolation"),
        pad_color=_optional_str(preprocess_raw, "pad_color", slug, "preprocess.pad_color"),
        alpha=_str(preprocess_raw, "alpha", slug, "preprocess.alpha"),
        channel_order=_str(preprocess_raw, "channel_order", slug, "preprocess.channel_order"),
        scale=_str(preprocess_raw, "scale", slug, "preprocess.scale"),
        mean=_number_list(preprocess_raw, "mean", slug, "preprocess.mean"),
        std=_number_list(preprocess_raw, "std", slug, "preprocess.std"),
        notes=_str(preprocess_raw, "notes", slug, "preprocess.notes"),
    )

    input_raw = _mapping(raw, "input_tensor", slug, "input_tensor")
    input_layout = _str(input_raw, "layout", slug, "input_tensor.layout")
    if input_layout not in {"NCHW", "NHWC"}:
        _fail(slug, "input_tensor.layout", f"expected NCHW or NHWC, got {input_layout!r}")
    input_shape_raw = _list(input_raw, "shape", slug, "input_tensor.shape")
    input_shape: list[int | None] = []
    for value in input_shape_raw:
        if value is None:
            input_shape.append(None)
        elif isinstance(value, int) and not isinstance(value, bool):
            input_shape.append(value)
        else:
            _fail(slug, "input_tensor.shape", "expected integers or nulls")

    output_raw = _mapping(raw, "output", slug, "output")
    if "sigmoid_included" not in output_raw:
        _fail(slug, "output.sigmoid_included", "is missing")
    sigmoid_included = _bool(output_raw, "sigmoid_included", slug, "output.sigmoid_included")
    n_classes = _int(output_raw, "n_classes", slug, "output.n_classes")
    if n_classes <= 0:
        _fail(slug, "output.n_classes", "must be positive")
    output_kind: Literal["logits", "probs"] = "probs" if sigmoid_included else "logits"
    output_names = _string_list(output_raw, "names", slug, "output.names")
    main_output = _optional_str(output_raw, "main_output", slug, "output.main_output")
    aux_raw = output_raw.get("auxiliary_outputs", [])
    if not isinstance(aux_raw, list) or not all(isinstance(item, Mapping) for item in aux_raw):
        _fail(slug, "output.auxiliary_outputs", "expected a list of objects")

    tags_raw = _mapping(raw, "tags", slug, "tags")
    n_tags = _int(tags_raw, "n_tags", slug, "tags.n_tags")
    if n_tags != n_classes:
        _fail(slug, "tags.n_tags", f"{n_tags} != output.n_classes {n_classes}")
    categories_raw = _mapping(tags_raw, "categories", slug, "tags.categories")
    try:
        category_map = map_categories(categories_raw)
        category_order = ordered_category_ids(categories_raw)
    except ValueError as exc:
        raise SpecValidationError(f"{slug}: tags.categories: {exc}") from exc

    rating_tags_raw = _list(tags_raw, "rating_tags", slug, "tags.rating_tags")
    rating_tags: list[RatingTag] = []
    for item in rating_tags_raw:
        if not isinstance(item, Mapping):
            _fail(slug, "tags.rating_tags", "expected objects")
        index = item.get("index")
        name = item.get("name")
        if isinstance(index, bool) or not isinstance(index, int):
            _fail(slug, "tags.rating_tags.index", "expected an integer")
        if not isinstance(name, str):
            _fail(slug, "tags.rating_tags.name", "expected a string")
        if not 0 <= index < n_classes:
            _fail(slug, "tags.rating_tags.index", f"{index} outside [0, {n_classes})")
        rating_tags.append(RatingTag(index=index, name=name))

    thresholds_raw = tags_raw.get("thresholds", {})
    if not isinstance(thresholds_raw, Mapping):
        _fail(slug, "tags.thresholds", "expected an object")
    thresholds = _load_thresholds(thresholds_raw, slug)

    tags = TagSpec(
        file=_str(tags_raw, "file", slug, "tags.file"),
        format=_str(tags_raw, "format", slug, "tags.format"),
        columns=_string_list(tags_raw, "columns", slug, "tags.columns"),
        n_tags=n_tags,
        categories=categories_raw,
        category_map=category_map,
        category_order=category_order,
        rating_tags=tuple(rating_tags),
        thresholds=thresholds,
        categories_file=tags_raw.get("categories_file")
        if isinstance(tags_raw.get("categories_file"), str)
        else None,
    )

    embeddings_raw = _mapping(raw, "embeddings", slug, "embeddings")
    l2_raw = embeddings_raw.get("l2_norm_per_fixture", {})
    if not isinstance(l2_raw, Mapping):
        _fail(slug, "embeddings.l2_norm_per_fixture", "expected an object")
    embeddings = EmbeddingSpec(
        available=_bool(embeddings_raw, "available", slug, "embeddings.available"),
        method=_str(embeddings_raw, "method", slug, "embeddings.method"),
        dim=_int(embeddings_raw, "dim", slug, "embeddings.dim"),
        verified=_bool(embeddings_raw, "verified", slug, "embeddings.verified"),
        l2_norm_per_fixture={str(k): float(v) for k, v in l2_raw.items()},
    )

    batching_raw = _mapping(raw, "batching", slug, "batching")
    batching = BatchingSpec(
        supported=_bool(batching_raw, "supported", slug, "batching.supported"),
        dynamic_batch=_bool(batching_raw, "dynamic_batch", slug, "batching.dynamic_batch"),
        max_abs_diff_batch2_vs_single=_float(
            batching_raw,
            "max_abs_diff_batch2_vs_single",
            slug,
            "batching.max_abs_diff_batch2_vs_single",
        ),
    )

    runtime_raw = _mapping(raw, "runtime", slug, "runtime")
    shards_raw = runtime_raw.get("shards", {})
    if not isinstance(shards_raw, Mapping):
        _fail(slug, "runtime.shards", "expected an object")
    runtime = RuntimeSpec(
        device=_str(runtime_raw, "device", slug, "runtime.device"),
        threads=_int(runtime_raw, "threads", slug, "runtime.threads"),
        dtype=_str(runtime_raw, "dtype", slug, "runtime.dtype"),
        seconds_per_image=_float(runtime_raw, "seconds_per_image", slug, "runtime.seconds_per_image"),
        peak_rss_mb=_float(runtime_raw, "peak_rss_mb", slug, "runtime.peak_rss_mb"),
        preprocess_seconds_per_image=_float(
            runtime_raw,
            "preprocess_seconds_per_image",
            slug,
            "runtime.preprocess_seconds_per_image",
        ),
        load_cpu_seconds=_float(runtime_raw, "load_cpu_seconds", slug, "runtime.load_cpu_seconds"),
        cpu_seconds_per_image=_float(
            runtime_raw,
            "cpu_seconds_per_image",
            slug,
            "runtime.cpu_seconds_per_image",
        ),
        cpu_seconds_total=_float(runtime_raw, "cpu_seconds_total", slug, "runtime.cpu_seconds_total"),
        total_probe_seconds=_float(
            runtime_raw, "total_probe_seconds", slug, "runtime.total_probe_seconds"
        ),
        shards=shards_raw,
    )

    files_raw = raw.get("files", {})
    if not isinstance(files_raw, Mapping):
        _fail(slug, "files", "expected an object")

    return ModelSpec(
        schema=schema,
        slug=slug,
        repo=_str(raw, "repo", slug, "repo"),
        group=group,
        group_guide=group_guide,
        gated=_bool(raw, "gated", slug, "gated"),
        license=_str(raw, "license", slug, "license"),
        revision=_str(raw, "revision", slug, "revision"),
        local_dir=_str(raw, "local_dir", slug, "local_dir"),
        size_gb=_float(raw, "size_gb", slug, "size_gb"),
        n_classes=n_classes,
        files=files_raw,
        loader=loader,
        preprocess=preprocess,
        input_name=_str(input_raw, "name", slug, "input_tensor.name"),
        input_layout=input_layout,
        input_shape=tuple(input_shape),
        output_kind=output_kind,
        output_names=output_names,
        main_output=main_output,
        auxiliary_outputs=tuple(aux_raw),
        tags=tags,
        embeddings=embeddings,
        batching=batching,
        runtime=runtime,
        gotchas=gotchas,
        raw=raw,
    )
