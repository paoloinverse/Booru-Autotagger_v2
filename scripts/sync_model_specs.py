#!/usr/bin/env python3
"""Copy the measured model facts from the handoff into the package.

The handoff directory is read-only evidence: this script only reads from it.
It copies the 17 spec cards and the five manifests into
``src/booru_dataset_tagger/data/`` and writes a deterministic ``INDEX.json``
with a sha256 and the handoff source path for every bundled file.

``recon/hf_inventory.json`` carries the per-file sizes the smart inspection
(``core/model_store.py``) compares against; ``download_manifest.json`` is
aggregate-only.

Usage::

    python scripts/sync_model_specs.py           # copy + write INDEX.json
    python scripts/sync_model_specs.py --check   # verify copies and sources
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "booru_taggers_abstraction_layer_handoff"
DATA = ROOT / "src" / "booru_dataset_tagger" / "data"
INDEX_NAME = "INDEX.json"
INDEX_SCHEMA = "booru_dataset_tag_index/v1"

MANIFESTS = {
    "models.yaml": HANDOFF / "models.yaml",
    "cpu_profile.json": HANDOFF / "reports" / "cpu_profile.json",
    "download_manifest.json": HANDOFF / "reports" / "download_manifest.json",
    "batching_check.json": HANDOFF / "reports" / "batching_check.json",
    "hf_inventory.json": HANDOFF / "recon" / "hf_inventory.json",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def expected_sources() -> dict[str, Path]:
    specs_dir = HANDOFF / "reports" / "specs"
    cards = sorted(specs_dir.glob("*.json"))
    if len(cards) != 17:
        raise SystemExit(
            f"expected 17 spec cards in {specs_dir}, found {len(cards)}"
        )

    sources: dict[str, Path] = {}
    for card in cards:
        sources[f"specs/{card.name}"] = card
    sources.update(MANIFESTS)
    return sources


def build_index(sources: dict[str, Path]) -> dict[str, object]:
    files: dict[str, dict[str, str]] = {}
    for relative in sorted(sources):
        source = sources[relative]
        if not source.is_file():
            raise SystemExit(f"missing handoff source: {source}")
        files[relative] = {
            "sha256": sha256_file(source),
            "source": source.relative_to(ROOT).as_posix(),
        }
    return {"schema": INDEX_SCHEMA, "files": files}


def sync() -> int:
    sources = expected_sources()
    index = build_index(sources)

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "specs").mkdir(parents=True, exist_ok=True)

    for relative, source in sorted(sources.items()):
        destination = DATA / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    index_path = DATA / INDEX_NAME
    index_path.write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"synced {len(sources)} files into {DATA.relative_to(ROOT).as_posix()}")
    print(f"wrote {index_path.relative_to(ROOT).as_posix()}")
    return 0


def check() -> int:
    sources = expected_sources()
    index_path = DATA / INDEX_NAME
    if not index_path.is_file():
        print(f"ERROR: missing {index_path}", file=sys.stderr)
        return 1

    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: invalid {index_path}: {exc}", file=sys.stderr)
        return 1

    errors: list[str] = []
    if index.get("schema") != INDEX_SCHEMA:
        errors.append(
            f"INDEX schema is {index.get('schema')!r}, expected {INDEX_SCHEMA!r}"
        )

    files = index.get("files")
    if not isinstance(files, dict):
        print("ERROR: INDEX.json has no files mapping", file=sys.stderr)
        return 1

    expected_paths = set(sources)
    indexed_paths = set(files)
    for missing in sorted(expected_paths - indexed_paths):
        errors.append(f"INDEX is missing {missing}")
    for extra in sorted(indexed_paths - expected_paths):
        errors.append(f"INDEX has unexpected entry {extra}")

    for relative in sorted(expected_paths & indexed_paths):
        entry = files.get(relative)
        if not isinstance(entry, dict):
            errors.append(f"INDEX entry for {relative} is not an object")
            continue

        source = sources[relative]
        bundled = DATA / relative
        expected_source_rel = source.relative_to(ROOT).as_posix()

        if entry.get("source") != expected_source_rel:
            errors.append(
                f"{relative}: source is {entry.get('source')!r}, expected {expected_source_rel!r}"
            )
        if not bundled.is_file():
            errors.append(f"{relative}: bundled file is missing")
            continue
        if not source.is_file():
            errors.append(f"{relative}: handoff source is missing")
            continue

        expected_hash = entry.get("sha256")
        bundled_hash = sha256_file(bundled)
        source_hash = sha256_file(source)
        if bundled_hash != expected_hash:
            errors.append(
                f"{relative}: bundled sha256 {bundled_hash} != INDEX {expected_hash}"
            )
        if source_hash != expected_hash:
            errors.append(
                f"{relative}: handoff source sha256 {source_hash} != INDEX {expected_hash}"
            )

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(sources)} bundled files match INDEX.json and their handoff sources"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the bundled copies against INDEX.json and the handoff",
    )
    args = parser.parse_args(argv)
    return check() if args.check else sync()


if __name__ == "__main__":
    raise SystemExit(main())
