"""Synthetic tag metadata files for the subplan-06 tests (no weights).

The decoders, threshold parsers and adapter builder read metadata files from a
model directory; these helpers write minimal but *valid* versions of those
files (exact tag counts, card category codes, card threshold values) into a
temporary directory so the default ``pytest`` run never needs ``models/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.model_specs import ModelSpec

FAMILIES: dict[str, str] = {
    "animetimm-caformer-b36": "animetimm",
    "animetimm-convnextv2-huge": "animetimm",
    "animetimm-eva-giant-560": "animetimm",
    "animetimm-eva02-large-448": "animetimm",
    "animetimm-swinv2-base-256": "animetimm",
    "animetimm-vit-giantopt-siglip-384": "animetimm",
    "ashen-wd-eva02-2026-canary": "ashen",
    "camie-tagger-v2": "camie",
    "cl-tagger": "cl_tagger",
    "cl-tagger-v2": "cl_tagger_v2",
    "danbooru-tagger-v1": "danbooru",
    "pixai-tagger-v1": "pixai",
    "wd-convnext-v3": "wd_v3",
    "wd-eva02-large-v3": "wd_v3",
    "wd-swinv2-v3": "wd_v3",
    "wd-vit-large-v3": "wd_v3",
    "wd-vit-v3": "wd_v3",
}


def family_of(slug: str) -> str:
    return FAMILIES[slug]


def names_for(spec: ModelSpec) -> list[str]:
    """Deterministic vocabulary: the card's rating names at their indices, else tag_<i>."""
    names = [f"tag_{index}" for index in range(spec.tags.n_tags)]
    for rating in spec.tags.rating_tags:
        names[rating.index] = rating.name
    return names


def _rating_label(spec: ModelSpec, index: int, labels: list[str]) -> str | None:
    if index in spec.tags.rating_indices.values():
        for label in labels:
            if label.lower() == "rating":
                return label
    return None


def _label_cycle(spec: ModelSpec, labels: list[str], index: int) -> str:
    rating = _rating_label(spec, index, labels)
    if rating is not None:
        return rating
    others = [label for label in labels if label.lower() != "rating"] or labels
    return others[index % len(others)]


def _write_csv_family(spec: ModelSpec, directory: Path) -> None:
    names = names_for(spec)
    columns = list(spec.tags.columns)
    code_labels = {str(code): str(label) for code, label in spec.tags.categories.items()}
    codes = sorted(code_labels, key=lambda code: int(code))
    rating_codes = [code for code in codes if code_labels[code].lower() == "rating"]
    non_rating_codes = [code for code in codes if code not in rating_codes] or codes
    rating_code = rating_codes[0] if rating_codes else non_rating_codes[0]

    per_tag_column = spec.tags.thresholds.per_tag_threshold_column
    per_tag_range = spec.tags.thresholds.per_tag_threshold_range

    path = directory / spec.tags.file
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, name in enumerate(names):
            row: dict[str, Any] = {column: "0" for column in columns}
            row["tag_id"] = str(index)
            row["name"] = name
            if index in spec.tags.rating_indices.values() and rating_codes:
                row["category"] = rating_code
            else:
                row["category"] = non_rating_codes[index % len(non_rating_codes)]
            if per_tag_column and per_tag_column in columns and per_tag_range:
                low, high = per_tag_range
                if index == 0:
                    value = low
                elif index == 1:
                    value = high
                else:
                    value = (low + high) / 2.0
                row[per_tag_column] = repr(float(value))
            writer.writerow(row)

    if spec.tags.categories_file:
        entries = [
            {"category": int(code), "name": str(label)}
            for code, label in spec.tags.categories.items()
        ]
        (directory / spec.tags.categories_file).write_text(
            json.dumps(entries, indent=2), encoding="utf-8"
        )

    thresholds = spec.tags.thresholds
    if thresholds.file == "thresholds.csv":
        with (directory / thresholds.file).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["category", "name", "alpha", "threshold", "f1", "precision", "recall"])
            for item in thresholds.category_thresholds:
                writer.writerow(
                    [item.category, item.name, item.alpha, item.threshold, 0.0, 0.0, 0.0]
                )


def _write_cl_tagger(spec: ModelSpec, directory: Path) -> None:
    names = names_for(spec)
    labels = [str(label) for label in spec.tags.categories]
    data = {
        str(index): {"tag": name, "category": _label_cycle(spec, labels, index)}
        for index, name in enumerate(names)
    }
    path = directory / spec.tags.file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_camie(spec: ModelSpec, directory: Path) -> None:
    names = names_for(spec)
    labels = [str(label) for label in spec.tags.categories]
    idx_to_tag = {str(index): name for index, name in enumerate(names)}
    tag_to_category = {
        name: _label_cycle(spec, labels, index) for index, name in enumerate(names)
    }
    data = {
        "dataset_info": {
            "total_tags": len(names),
            "categories": dict(spec.tags.categories),
            "tag_mapping": {
                "idx_to_tag": idx_to_tag,
                "tag_to_category": tag_to_category,
            },
        }
    }
    (directory / spec.tags.file).write_text(json.dumps(data), encoding="utf-8")

    thresholds = spec.tags.thresholds
    if thresholds.file:
        results = []
        for profile, value in thresholds.profiles.items():
            for category in ("OVERALL", "GENERAL"):
                results.append(
                    {
                        "CATEGORY": category,
                        "PROFILE": profile,
                        "THRESHOLD": float(value),
                        "MICRO-F1": 0.0,
                        "MACRO-F1": 0.0,
                    }
                )
        (directory / thresholds.file).write_text(
            json.dumps({"metadata": {}, "results": results}), encoding="utf-8"
        )


def _write_pixai(spec: ModelSpec, directory: Path) -> None:
    names = names_for(spec)
    tags_split = [[str(label), int(count)] for label, count in spec.tags.categories.items()]
    data = {
        "tags": names,
        "tags_split": tags_split,
        "category_best_threshold": {
            str(label): float(value)
            for label, value in spec.tags.thresholds.per_category.items()
        },
    }
    (directory / spec.tags.file).write_text(json.dumps(data), encoding="utf-8")


def _write_cl_tagger_v2(
    spec: ModelSpec, directory: Path, *, with_calibration: bool = False
) -> None:
    names = names_for(spec)
    labels = [str(label) for label in spec.tags.categories]
    idx_to_tag = {str(index): name for index, name in enumerate(names)}
    tag_to_category = {
        name: _label_cycle(spec, labels, index) for index, name in enumerate(names)
    }
    vocabulary = {
        "idx_to_tag": idx_to_tag,
        "tag_to_category": tag_to_category,
        "num_tags": len(names),
    }
    path = directory / spec.tags.file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocabulary), encoding="utf-8")

    thresholds = spec.tags.thresholds
    if thresholds.file:
        low, high = thresholds.per_tag_threshold_range or (0.0, 1.0)
        best_thr = np.full(len(names), (low + high) / 2.0, dtype=np.float32)
        best_thr[0] = low
        best_thr[1] = high
        arrays: dict[str, Any] = {
            "best_thr": best_thr,
            "tag_names": np.array(names, dtype=object),
            "calib_method": np.array(["jeffreys"], dtype=object),
        }
        if with_calibration:
            arrays["calibration_table"] = np.zeros((len(names), 100), dtype=np.float16)
        np.savez(directory / thresholds.file, **arrays)


def _write_preprocess_json(spec: ModelSpec, directory: Path) -> None:
    target = spec.preprocess.target_size[0]
    ops = [
        {"background_color": "white", "interpolation": "bilinear", "size": [512, 512], "type": "pad_to_size"},
        {"antialias": True, "interpolation": "bicubic", "max_size": None, "size": target, "type": "resize"},
        {"size": [target, target], "type": "center_crop"},
        {"type": "maybe_to_tensor"},
        {
            "mean": list(spec.preprocess.mean),
            "std": list(spec.preprocess.std),
            "type": "normalize",
        },
    ]
    data = {"pre": ops[:1], "test": ops, "val": ops}
    (directory / "preprocess.json").write_text(json.dumps(data), encoding="utf-8")


def write_model_dir(root: str | Path, slug: str, *, with_calibration: bool = False) -> Path:
    """Write the synthetic metadata files of *slug* into ``root/slug``."""
    spec = registry.get(slug)
    directory = Path(root) / slug
    directory.mkdir(parents=True, exist_ok=True)
    family = family_of(slug)
    if family == "animetimm":
        _write_csv_family(spec, directory)
        _write_preprocess_json(spec, directory)
    elif family in ("wd_v3", "ashen", "danbooru"):
        _write_csv_family(spec, directory)
    elif family == "cl_tagger":
        _write_cl_tagger(spec, directory)
    elif family == "camie":
        _write_camie(spec, directory)
    elif family == "pixai":
        _write_pixai(spec, directory)
    elif family == "cl_tagger_v2":
        _write_cl_tagger_v2(spec, directory, with_calibration=with_calibration)
    else:  # pragma: no cover - guarded by the dict
        raise ValueError(f"unknown family {family!r}")
    return directory


def write_all(root: str | Path) -> Path:
    """Write the synthetic metadata of all 17 slugs under *root*."""
    root = Path(root)
    for slug in registry.all_slugs():
        write_model_dir(root, slug)
    return root


__all__ = [
    "FAMILIES",
    "family_of",
    "names_for",
    "write_all",
    "write_model_dir",
]
