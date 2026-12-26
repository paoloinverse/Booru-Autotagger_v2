"""Model library inspection: storage, family signatures, validation.

``ModelStore(root).inspect()`` scans a model storage directory read-only and
returns one :class:`ModelState` per known model (the 17 bundled slugs) plus one
``unknown`` state per unrecognised folder that contains a weights file.

Layouts recognised
------------------
* ``<root>/<slug>/`` — the layout ``download_models.py`` produces.
* ``<root>/<repo-basename>/`` — an ``hf download --local-dir`` folder named
  after the repository.
* ``<root>/models--<org>--<repo>/snapshots/<rev>/`` — the HuggingFace cache
  layout; the snapshot path is returned in place (never copied).

Family signatures (``SPEC.md`` §1.2 *Smart inspection*)
------------------------------------------------------
animetimm ``model.safetensors`` + ``preprocess.json`` + ``selected_tags.csv``;
WD v3 ``model.onnx`` + ``selected_tags.csv``; cl-tagger
``cl_tagger_1_02/tag_mapping.json``; camie ``camie-tagger-v2-metadata.json``;
pixai ``config.json`` + ``tagger_pipeline.py``; danbooru ``onnx/model_prob.onnx``;
cl-tagger-v2 ``v2_01a/model_vocabulary.json`` + ``v2_01a/model.onnx.data``.
ashen (named in the SPEC n_tags table but missing from its 7-signature list,
D-031) is ``model.safetensors`` + ``selected_tags.csv`` — no ``preprocess.json``
and no ``model.onnx`` — and is matched after animetimm and WD v3.

Validation
----------
* every required file is present, else ``incomplete`` with ``missing``;
* every required file's size is within the named tolerance of the size the
  Hugging Face API reported for that repo file (bundled ``hf_inventory.json``),
  else ``invalid`` naming the size mismatch;
* the tag metadata parses and yields the expected ``n_tags``, else ``invalid``.

Extra files (``pytorch_model.bin``, tfevents, ``model.msgpack`` …) never make a
valid model invalid.  Inspection never moves, copies, deletes or renames
anything.

Unknown folders
---------------
A direct subfolder that contains a weights file and matches no family signature
becomes ``unknown`` under the ``custom:<folder>`` slug (D-028).  A non-slug
folder that matches a signature is tied to the model when its family has a
single slug (e.g. camie); a folder matching an ambiguous family (the 5 WD v3 or
6 animetimm models) without a slug/repo name is not reported — its signature is
known, so it is not a custom candidate.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from .. import paths
from . import registry
from .model_specs import ModelSpec

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HF_INVENTORY_PATH = DATA_DIR / "hf_inventory.json"

# Expected file sizes come from ``hf_inventory.json`` — the exact byte counts
# the Hugging Face API reports for every repo file.  A complete download
# matches them byte-for-byte, so the tolerance is deliberately tiny: it only
# absorbs the rounding an export tool or filesystem could introduce, and it
# can never mask a truncated download.  An interrupted download keeps the
# ``.incomplete`` suffix (never counted as the file) or is short by whole
# download chunks — kilobytes to gigabytes — far above this window.  The
# smallest required file is 511 bytes, so there is no absolute slack; the
# tolerance is proportional (int(expected * 1e-6): 0 bytes below ~1 MB).
SIZE_TOLERANCE_RATIO = 1e-6
SIZE_TOLERANCE_BYTES = 0

# Suffixes that make a folder "look like a model" for the unknown-folder hook.
WEIGHT_EXTENSIONS = frozenset(
    {".onnx", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack"}
)


class ModelStatus(StrEnum):
    """State of a model folder as reported to the GUI."""

    READY = "ready"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ModelState:
    """Inspection result for one model folder (known slug or unknown folder)."""

    status: ModelStatus
    path: Path | None = None
    missing: tuple[str, ...] = ()
    reason: str = ""
    n_tags_found: int | None = None
    size_bytes: int = 0


@dataclass(frozen=True)
class CustomModelSpec:
    """Placeholder for a user-registered custom model (D-028).

    An ``unknown`` folder is offered as a custom model stored under the
    ``custom:<folder>`` slug.  The user picks a backend family, a preprocessing
    recipe, a tag metadata file + column format, rating indices and a category
    map in the GUI dialog (subplan 15); this dataclass is the storage contract.
    """

    slug: str
    folder: str
    path: Path
    weights_file: str | None = None
    backend_family: str | None = None
    preprocess_recipe: str | None = None
    tag_file: str | None = None
    tag_format: str | None = None
    rating_indices: tuple[int, ...] = ()
    category_map: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FamilySignature:
    """Signature and validation facts for one model family."""

    family: str
    label: str
    n_tags: int
    signature: tuple[str, ...]
    weights: tuple[str, ...]
    tag_file: str
    tag_format: str

    @property
    def required_files(self) -> tuple[str, ...]:
        """Signature + primary weights + tag metadata, de-duplicated in order."""
        ordered: list[str] = []
        for name in (*self.signature, *self.weights, self.tag_file):
            if name not in ordered:
                ordered.append(name)
        return tuple(ordered)


FAMILIES: dict[str, FamilySignature] = {
    "cl_tagger_v2": FamilySignature(
        family="cl_tagger_v2",
        label="cl-tagger-v2",
        n_tags=108139,
        signature=("v2_01a/model_vocabulary.json", "v2_01a/model.onnx.data"),
        weights=(
            "v2_01a/model.onnx",
            "v2_01a/model.onnx.data",
            "v2_01a/model_split_files/part0.onnx",
            "v2_01a/model_split_files/part0.onnx.data",
            "v2_01a/model_split_files/part1.onnx",
            "v2_01a/model_split_files/part1.onnx.data",
        ),
        tag_file="v2_01a/model_vocabulary.json",
        tag_format="cl_tagger_v2_vocabulary",
    ),
    "cl_tagger": FamilySignature(
        family="cl_tagger",
        label="cl-tagger",
        n_tags=51213,
        signature=("cl_tagger_1_02/tag_mapping.json",),
        weights=("cl_tagger_1_02/model.onnx",),
        tag_file="cl_tagger_1_02/tag_mapping.json",
        tag_format="cl_tagger_mapping",
    ),
    "camie": FamilySignature(
        family="camie",
        label="camie",
        n_tags=70527,
        signature=("camie-tagger-v2-metadata.json",),
        weights=("camie-tagger-v2.onnx",),
        tag_file="camie-tagger-v2-metadata.json",
        tag_format="camie_metadata",
    ),
    "pixai": FamilySignature(
        family="pixai",
        label="pixai",
        n_tags=30877,
        signature=("config.json", "tagger_pipeline.py"),
        weights=("model.safetensors",),
        tag_file="config.json",
        tag_format="pixai_config",
    ),
    "danbooru": FamilySignature(
        family="danbooru",
        label="danbooru",
        n_tags=24000,
        signature=("onnx/model_prob.onnx",),
        weights=("onnx/model_prob.onnx",),
        tag_file="selected_tags.csv",
        tag_format="csv",
    ),
    "animetimm": FamilySignature(
        family="animetimm",
        label="animetimm",
        n_tags=12476,
        signature=("model.safetensors", "preprocess.json", "selected_tags.csv"),
        weights=("model.safetensors",),
        tag_file="selected_tags.csv",
        tag_format="csv",
    ),
    "wd_v3": FamilySignature(
        family="wd_v3",
        label="WD v3",
        n_tags=10861,
        signature=("model.onnx", "selected_tags.csv"),
        weights=("model.onnx",),
        tag_file="selected_tags.csv",
        tag_format="csv",
    ),
    "ashen": FamilySignature(
        family="ashen",
        label="ashen",
        n_tags=16473,
        signature=("model.safetensors", "selected_tags.csv"),
        weights=("model.safetensors",),
        tag_file="selected_tags.csv",
        tag_format="csv",
    ),
}

# Most specific first: animetimm models that also ship model.onnx must not be
# taken for WD v3 (preprocess.json is present), and WD v3 repos that also ship
# model.safetensors must not be taken for ashen (model.onnx is present).
FAMILY_ORDER: tuple[str, ...] = (
    "cl_tagger_v2",
    "cl_tagger",
    "camie",
    "pixai",
    "danbooru",
    "animetimm",
    "wd_v3",
    "ashen",
)


class TagMetadataError(ValueError):
    """Tag metadata could not be parsed."""


def custom_slug(folder_name: str) -> str:
    """Return the ``custom:<folder>`` slug used for an unknown folder (D-028)."""
    return f"custom:{folder_name}"


def size_within_tolerance(actual: int, expected: int) -> bool:
    """Whether *actual* bytes is within the named tolerance of *expected*."""
    allowed = max(SIZE_TOLERANCE_BYTES, int(expected * SIZE_TOLERANCE_RATIO))
    return abs(actual - expected) <= allowed


def detect_family(path: str | Path) -> str | None:
    """Return the family id whose signature matches *path*, or ``None``."""
    directory = Path(path)
    if not directory.is_dir():
        return None
    for family_id in FAMILY_ORDER:
        family = FAMILIES[family_id]
        if all((directory / rel).is_file() for rel in family.signature):
            return family_id
    return None


def _spec_file_set(spec: ModelSpec) -> set[str]:
    files = spec.files or {}
    names: set[str] = set()
    for key in ("weights", "config", "preprocess", "tags", "code"):
        value = files.get(key) or ()
        if isinstance(value, str):
            names.add(value)
        else:
            names.update(str(item) for item in value)
    readme = files.get("readme")
    if isinstance(readme, str):
        names.add(readme)
    return names


def family_for_spec(spec: ModelSpec) -> str:
    """Return the family id of a bundled spec card, from its measured files."""
    available = _spec_file_set(spec)
    for family_id in FAMILY_ORDER:
        signature = FAMILIES[family_id].signature
        if all(rel in available for rel in signature):
            return family_id
    raise KeyError(f"{spec.slug}: no family signature matches its card files")


def _build_slug_families() -> dict[str, str]:
    return {
        slug: family_for_spec(registry.get(slug)) for slug in registry.all_slugs()
    }


SLUG_FAMILY: dict[str, str] = _build_slug_families()


@lru_cache(maxsize=1)
def _inventory_sizes() -> dict[str, dict[str, int]]:
    raw = json.loads(HF_INVENTORY_PATH.read_text(encoding="utf-8"))
    repos = raw.get("repos") if isinstance(raw, Mapping) else None
    if not isinstance(repos, list):
        raise ValueError(f"{HF_INVENTORY_PATH}: missing repos list")
    sizes: dict[str, dict[str, int]] = {}
    for repo in repos:
        if not isinstance(repo, Mapping) or not isinstance(repo.get("repo"), str):
            continue
        siblings = repo.get("siblings") or []
        sizes[repo["repo"]] = {
            str(item["rfilename"]): int(item["size"])
            for item in siblings
            if isinstance(item, Mapping)
            and "rfilename" in item
            and "size" in item
        }
    return sizes


def expected_file_sizes() -> dict[str, dict[str, int]]:
    """Return ``repo -> {rfilename: size}`` from the bundled HF inventory."""
    return _inventory_sizes()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TagMetadataError(f"{path.name}: {exc}") from exc


def _count_csv_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                return 0
            if not any(cell.strip() for cell in header):
                return 0
            return sum(1 for row in reader if any(cell.strip() for cell in row))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise TagMetadataError(f"{path.name}: {exc}") from exc


def read_n_tags(path: str | Path, tag_format: str) -> int:
    """Parse a family's tag metadata file and return its number of tags."""
    path = Path(path)
    if tag_format == "csv":
        return _count_csv_rows(path)

    if tag_format == "cl_tagger_mapping":
        data = _load_json(path)
        if not isinstance(data, Mapping):
            raise TagMetadataError(f"{path.name}: expected a JSON object")
        return len(data)

    if tag_format == "camie_metadata":
        data = _load_json(path)
        try:
            idx_to_tag = data["dataset_info"]["tag_mapping"]["idx_to_tag"]
        except (KeyError, TypeError) as exc:
            raise TagMetadataError(
                f"{path.name}: expected dataset_info.tag_mapping.idx_to_tag"
            ) from exc
        if not isinstance(idx_to_tag, Mapping):
            raise TagMetadataError(f"{path.name}: idx_to_tag is not an object")
        return len(idx_to_tag)

    if tag_format == "pixai_config":
        data = _load_json(path)
        tags = data.get("tags") if isinstance(data, Mapping) else None
        if not isinstance(tags, list):
            raise TagMetadataError(f"{path.name}: expected a tags list")
        return len(tags)

    if tag_format == "cl_tagger_v2_vocabulary":
        data = _load_json(path)
        idx_to_tag = data.get("idx_to_tag") if isinstance(data, Mapping) else None
        if not isinstance(idx_to_tag, Mapping):
            raise TagMetadataError(f"{path.name}: expected an idx_to_tag object")
        return len(idx_to_tag)

    raise TagMetadataError(f"unknown tag format: {tag_format!r}")


def find_weights_file(folder: str | Path) -> str | None:
    """Return the first weights file (relative path) under *folder*, or None."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    matches: list[str] = []
    for entry in folder.rglob("*"):
        if not entry.is_file():
            continue
        rel = entry.relative_to(folder).as_posix()
        if rel == ".cache" or rel.startswith(".cache/"):
            continue
        if entry.suffix.lower() in WEIGHT_EXTENSIONS:
            matches.append(rel)
    return sorted(matches)[0] if matches else None


def _dir_size(path: Path) -> int:
    """Total apparent size of the files under *path* (follows file symlinks)."""
    if not path.is_dir():
        return 0
    total = 0
    for entry in path.rglob("*"):
        if not entry.is_file():
            continue
        rel = entry.relative_to(path).as_posix()
        if rel == ".cache" or rel.startswith(".cache/"):
            continue
        try:
            total += entry.stat().st_size
        except OSError:
            continue
    return total


def _repo_basename(repo: str) -> str:
    return repo.rsplit("/", 1)[-1]


def _hf_cache_dirname(repo: str) -> str:
    return "models--" + repo.replace("/", "--")


class ModelStore:
    """Read-only inspection of a model storage directory."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = (
            Path(root).expanduser() if root is not None else paths.default_model_dir()
        )

    def inspect(self) -> dict[str, ModelState]:
        """Return one state per known model plus one per unknown folder."""
        states: dict[str, ModelState] = {}
        found_slugs: set[str] = set()

        for slug in registry.all_slugs():
            spec = registry.get(slug)
            family = FAMILIES[SLUG_FAMILY[slug]]
            path = self._find_known_dir(slug, spec)
            if path is None:
                states[slug] = ModelState(
                    status=ModelStatus.INCOMPLETE,
                    path=None,
                    missing=family.required_files,
                    reason="model folder not found",
                    n_tags_found=None,
                    size_bytes=0,
                )
                continue
            found_slugs.add(slug)
            states[slug] = self._validate(spec, family, path)

        for child in self._candidate_subdirs():
            family_id = detect_family(child)
            if family_id is not None:
                slug = self._unique_slug_for_family(family_id)
                if slug is not None and slug not in found_slugs:
                    found_slugs.add(slug)
                    states[slug] = self._validate(
                        registry.get(slug), FAMILIES[family_id], child
                    )
                continue
            weights = find_weights_file(child)
            if weights is None:
                continue
            states[custom_slug(child.name)] = ModelState(
                status=ModelStatus.UNKNOWN,
                path=child,
                missing=(),
                reason=(
                    "no known model signature; offered as a custom model "
                    f"(weights: {weights})"
                ),
                n_tags_found=None,
                size_bytes=_dir_size(child),
            )

        return states

    def custom_candidates(self) -> dict[str, CustomModelSpec]:
        """Return the ``unknown`` folders as custom-model placeholders (D-028)."""
        candidates: dict[str, CustomModelSpec] = {}
        for slug, state in self.inspect().items():
            if state.status != ModelStatus.UNKNOWN or state.path is None:
                continue
            candidates[slug] = CustomModelSpec(
                slug=slug,
                folder=state.path.name,
                path=state.path,
                weights_file=find_weights_file(state.path),
            )
        return candidates

    # -- internals -----------------------------------------------------

    def _find_known_dir(self, slug: str, spec: ModelSpec) -> Path | None:
        for candidate in (self.root / slug, self.root / _repo_basename(spec.repo)):
            if candidate.is_dir():
                return candidate
        return self._hf_snapshot(spec)

    def _hf_snapshot(self, spec: ModelSpec) -> Path | None:
        snapshots = self.root / _hf_cache_dirname(spec.repo) / "snapshots"
        if not snapshots.is_dir():
            return None
        try:
            candidates = [entry for entry in snapshots.iterdir() if entry.is_dir()]
        except OSError:
            return None
        if not candidates:
            return None
        revision = getattr(spec, "revision", None)
        if isinstance(revision, str) and revision:
            preferred = snapshots / revision
            if preferred.is_dir():
                return preferred
        if len(candidates) == 1:
            return candidates[0]
        try:
            candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
        except OSError:
            candidates.sort(key=lambda p: p.name, reverse=True)
        return candidates[0]

    def _known_names(self) -> set[str]:
        names: set[str] = set()
        for slug in registry.all_slugs():
            spec = registry.get(slug)
            names.add(slug)
            names.add(_repo_basename(spec.repo))
            names.add(_hf_cache_dirname(spec.repo))
        return names

    def _candidate_subdirs(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        known = self._known_names()
        try:
            children = sorted(self.root.iterdir(), key=lambda item: item.name)
        except OSError:
            return []
        candidates: list[Path] = []
        for child in children:
            if not child.is_dir():
                continue
            if child.name.startswith("."):
                continue
            if child.name in known:
                continue
            if child.name.startswith("models--"):
                # An HF cache dir for an unknown repo is cache machinery, not
                # a custom-model folder.
                continue
            candidates.append(child)
        return candidates

    @staticmethod
    def _unique_slug_for_family(family_id: str) -> str | None:
        slugs = [slug for slug, fam in SLUG_FAMILY.items() if fam == family_id]
        return slugs[0] if len(slugs) == 1 else None

    def _validate(
        self, spec: ModelSpec, family: FamilySignature, path: Path
    ) -> ModelState:
        required = family.required_files
        missing = tuple(rel for rel in required if not (path / rel).is_file())

        tag_path = path / family.tag_file
        n_tags_found: int | None = None
        tag_reason: str | None = None
        if tag_path.is_file():
            try:
                n_tags_found = read_n_tags(tag_path, family.tag_format)
            except TagMetadataError as exc:
                tag_reason = f"tag metadata unreadable: {exc}"

        size_bytes = _dir_size(path)

        if missing:
            return ModelState(
                status=ModelStatus.INCOMPLETE,
                path=path,
                missing=missing,
                reason=f"missing {len(missing)} required file(s)",
                n_tags_found=n_tags_found,
                size_bytes=size_bytes,
            )

        sizes = expected_file_sizes().get(spec.repo, {})
        size_mismatches: list[str] = []
        for rel in required:
            expected = sizes.get(rel)
            if expected is None:
                continue
            try:
                actual = (path / rel).stat().st_size
            except OSError:
                size_mismatches.append(f"{rel}: unreadable")
                continue
            if not size_within_tolerance(actual, expected):
                size_mismatches.append(
                    f"{rel}: expected {expected} bytes, found {actual}"
                )

        if tag_reason is None and n_tags_found != family.n_tags:
            tag_reason = f"n_tags mismatch: expected {family.n_tags}, found {n_tags_found}"

        reasons: list[str] = []
        if size_mismatches:
            reasons.append("size mismatch: " + "; ".join(size_mismatches))
        if tag_reason is not None:
            reasons.append(tag_reason)
        if reasons:
            return ModelState(
                status=ModelStatus.INVALID,
                path=path,
                missing=(),
                reason="; ".join(reasons),
                n_tags_found=n_tags_found,
                size_bytes=size_bytes,
            )

        return ModelState(
            status=ModelStatus.READY,
            path=path,
            missing=(),
            reason="all checks passed",
            n_tags_found=n_tags_found,
            size_bytes=size_bytes,
        )


# -- CLI ----------------------------------------------------------------

TABLE_COLUMNS = ("slug", "status", "path", "reason / missing", "n_tags", "size")


def format_size(size_bytes: int) -> str:
    """Human-readable byte size for the CLI table."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0:
            return f"{value:.2f} {unit}"
    return f"{value:.2f} PB"


def format_table(states: Mapping[str, ModelState]) -> str:
    """Render the inspection result as a readable fixed-width table."""
    rows: list[list[str]] = []
    for slug, state in states.items():
        detail = state.reason or "-"
        if state.missing:
            missing = ", ".join(state.missing)
            detail = f"{detail}; missing: {missing}" if state.reason else f"missing: {missing}"
        rows.append(
            [
                slug,
                str(state.status),
                str(state.path) if state.path is not None else "-",
                detail,
                str(state.n_tags_found) if state.n_tags_found is not None else "-",
                format_size(state.size_bytes),
            ]
        )

    widths = [len(column) for column in TABLE_COLUMNS]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    lines = [
        "  ".join(column.ljust(widths[i]) for i, column in enumerate(TABLE_COLUMNS)),
        "  ".join("-" * widths[i] for i in range(len(TABLE_COLUMNS))),
    ]
    for row in rows:
        lines.append(
            "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m booru_dataset_tagger.core.model_store",
        description="Inspect a model storage directory (read-only).",
    )
    parser.add_argument(
        "--inspect",
        metavar="DIR",
        required=True,
        help="model storage directory to inspect",
    )
    args = parser.parse_args(argv)

    root = Path(args.inspect).expanduser()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2

    states = ModelStore(root).inspect()
    print(format_table(states))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
