"""Registry of the 17 bundled booru taggers.

The registry is built from the package's own ``data/specs/`` cards and
``data/models.yaml``; it never reads the handoff directory at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml

from .model_specs import ModelSpec, load_spec

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPECS_DIR = DATA_DIR / "specs"
MODELS_YAML_PATH = DATA_DIR / "models.yaml"

EXPECTED_MODEL_COUNT = 17

SuggestedDevice = Literal["cpu", "either", "gpu"]

SUGGESTED_DEVICE_LABELS: dict[str, str] = {
    "cpu": "CPU (default)",
    "either": "either (CPU preselected)",
    "gpu": "GPU first",
}


def normalise_gated(value: object) -> bool:
    """Normalise ``gated`` from the cards (bool) or ``models.yaml`` (bool/auto)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"auto", "true", "yes", "1"}:
            return True
        if normalised in {"false", "no", "0", ""}:
            return False
    raise ValueError(f"cannot normalise gated value: {value!r}")


def load_models_yaml(path: str | Path = MODELS_YAML_PATH) -> dict[str, dict[str, Any]]:
    """Load ``models.yaml`` and return a slug -> entry mapping."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("models"), list):
        raise ValueError(f"{path}: expected a models list")

    entries: dict[str, dict[str, Any]] = {}
    for item in raw["models"]:
        if not isinstance(item, Mapping) or not isinstance(item.get("slug"), str):
            raise ValueError(f"{path}: invalid model entry {item!r}")
        slug = item["slug"]
        entry = dict(item)
        entry["gated"] = normalise_gated(entry.get("gated", False))
        entries[slug] = entry
    return entries


def _build_registry() -> tuple[dict[str, ModelSpec], dict[str, dict[str, Any]]]:
    cards = sorted(SPECS_DIR.glob("*.json"))
    if len(cards) != EXPECTED_MODEL_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_MODEL_COUNT} spec cards in {SPECS_DIR}, found {len(cards)}"
        )

    registry: dict[str, ModelSpec] = {}
    for card in cards:
        spec = load_spec(card)
        if spec.slug in registry:
            raise RuntimeError(f"duplicate model slug in {SPECS_DIR}: {spec.slug}")
        registry[spec.slug] = spec

    yaml_entries = load_models_yaml()
    if set(yaml_entries) != set(registry):
        missing = sorted(set(registry) - set(yaml_entries))
        extra = sorted(set(yaml_entries) - set(registry))
        raise RuntimeError(
            f"models.yaml and spec cards disagree: missing={missing}, extra={extra}"
        )

    for slug, spec in registry.items():
        yaml_entry = yaml_entries[slug]
        if bool(yaml_entry["gated"]) != spec.gated:
            raise RuntimeError(
                f"{slug}: gated mismatch between spec card ({spec.gated}) and models.yaml ({yaml_entry['gated']})"
            )
        yaml_repo = yaml_entry.get("repo")
        if isinstance(yaml_repo, str) and yaml_repo != spec.repo:
            raise RuntimeError(
                f"{slug}: repo mismatch between spec card ({spec.repo}) and models.yaml ({yaml_repo})"
            )

    return dict(sorted(registry.items())), yaml_entries


MODEL_REGISTRY, MODELS_YAML = _build_registry()


def get(slug: str) -> ModelSpec:
    """Return the spec for *slug*; raise ``KeyError`` for an unknown slug."""
    try:
        return MODEL_REGISTRY[slug]
    except KeyError as exc:
        raise KeyError(f"unknown model slug: {slug}") from exc


def all_slugs() -> tuple[str, ...]:
    """Return all 17 model slugs in sorted order."""
    return tuple(MODEL_REGISTRY)


def has_embeddings(slug: str) -> bool:
    return get(slug).has_embeddings


def has_threshold_artifacts(slug: str) -> bool:
    return get(slug).has_threshold_artifacts


def is_gated(slug: str) -> bool:
    return get(slug).gated


def suggested_device(slug: str) -> SuggestedDevice:
    """Return the placement suggestion from the measured CPU cost per image.

    ``< 20`` CPU-s/img -> CPU default; ``20–30`` -> either (CPU preselected);
    ``>= 30`` -> GPU first.  GPU timings were not measured; the CPU cost is
    the size proxy used by SPEC §1.2.
    """
    cpu_seconds = get(slug).runtime.cpu_seconds_per_image
    if cpu_seconds < 20.0:
        return "cpu"
    if cpu_seconds < 30.0:
        return "either"
    return "gpu"


def capability_flags(slug: str) -> dict[str, bool | str]:
    """Convenience view of the UI capability flags for one model."""
    spec = get(slug)
    return {
        "has_embeddings": spec.has_embeddings,
        "has_threshold_artifacts": spec.has_threshold_artifacts,
        "is_gated": spec.gated,
        "suggested_device": suggested_device(slug),
    }
