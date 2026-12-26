"""Bundled data drift guard: copies, INDEX.json and handoff sources."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from booru_dataset_tagger import paths

ROOT = paths.workspace_root()
HANDOFF = ROOT / "booru_taggers_abstraction_layer_handoff"
DATA = ROOT / "src" / "booru_dataset_tagger" / "data"
SCRIPT = ROOT / "scripts" / "sync_model_specs.py"
MANIFESTS = ("cpu_profile.json", "download_manifest.json", "batching_check.json")
INVENTORY = "hf_inventory.json"


def _sources() -> dict[str, Path]:
    sources: dict[str, Path] = {}
    cards = sorted((HANDOFF / "reports" / "specs").glob("*.json"))
    assert len(cards) == 17
    for card in cards:
        sources[f"specs/{card.name}"] = card
    sources["models.yaml"] = HANDOFF / "models.yaml"
    for name in MANIFESTS:
        sources[name] = HANDOFF / "reports" / name
    sources[INVENTORY] = HANDOFF / "recon" / INVENTORY
    return sources


def test_bundled_copies_are_byte_identical_to_handoff() -> None:
    sources = _sources()
    assert len(sources) == 22
    for relative, source in sources.items():
        bundled = DATA / relative
        assert bundled.is_file(), relative
        assert bundled.read_bytes() == source.read_bytes(), relative


def test_index_hashes_and_sources() -> None:
    index = json.loads((DATA / "INDEX.json").read_text(encoding="utf-8"))
    assert index["schema"] == "booru_dataset_tag_index/v1"
    files = index["files"]
    sources = _sources()
    assert set(files) == set(sources)
    for relative, source in sources.items():
        entry = files[relative]
        assert entry["source"] == source.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert entry["sha256"] == digest
        assert hashlib.sha256((DATA / relative).read_bytes()).hexdigest() == digest


def test_check_cli_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("OK:")


def test_handoff_tree_is_unmodified() -> None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "booru_taggers_abstraction_layer_handoff"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def _copy_minimal_handoff(destination: Path) -> None:
    handoff = destination / "booru_taggers_abstraction_layer_handoff"
    (handoff / "reports" / "specs").mkdir(parents=True)
    shutil.copy2(HANDOFF / "models.yaml", handoff / "models.yaml")
    for name in MANIFESTS:
        shutil.copy2(HANDOFF / "reports" / name, handoff / "reports" / name)
    (handoff / "recon").mkdir()
    shutil.copy2(HANDOFF / "recon" / INVENTORY, handoff / "recon" / INVENTORY)
    for card in sorted((HANDOFF / "reports" / "specs").glob("*.json")):
        shutil.copy2(card, handoff / "reports" / "specs" / card.name)


def test_check_fails_when_a_bundled_copy_is_modified(tmp_path) -> None:
    _copy_minimal_handoff(tmp_path)
    (tmp_path / "scripts").mkdir()
    shutil.copy2(SCRIPT, tmp_path / "scripts" / "sync_model_specs.py")

    script = tmp_path / "scripts" / "sync_model_specs.py"
    sync = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert sync.returncode == 0, sync.stderr

    check = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr

    modified = tmp_path / "src" / "booru_dataset_tagger" / "data" / "specs" / "wd-vit-v3.json"
    modified.write_bytes(modified.read_bytes() + b"\n")
    drift = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, check=False)
    assert drift.returncode != 0
    assert "ERROR:" in drift.stderr
