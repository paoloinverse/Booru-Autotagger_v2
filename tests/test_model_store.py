"""Subplan 03 — model library inspection (synthetic directory trees)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.model_store import (
    FAMILIES,
    FAMILY_ORDER,
    SLUG_FAMILY,
    CustomModelSpec,
    ModelState,
    ModelStatus,
    ModelStore,
    TagMetadataError,
    custom_slug,
    detect_family,
    expected_file_sizes,
    family_for_spec,
    find_weights_file,
    read_n_tags,
    size_within_tolerance,
)

# The seven signatures of SPEC.md §1.2 *Smart inspection* (plus ashen, which
# the SPEC n_tags table names but its signature list omits — D-031).
SPEC_SIGNATURES = {
    "animetimm": ("model.safetensors", "preprocess.json", "selected_tags.csv"),
    "wd_v3": ("model.onnx", "selected_tags.csv"),
    "cl_tagger": ("cl_tagger_1_02/tag_mapping.json",),
    "camie": ("camie-tagger-v2-metadata.json",),
    "pixai": ("config.json", "tagger_pipeline.py"),
    "danbooru": ("onnx/model_prob.onnx",),
    "cl_tagger_v2": ("v2_01a/model_vocabulary.json", "v2_01a/model.onnx.data"),
}
SPEC_N_TAGS = {
    "wd_v3": 10861,
    "animetimm": 12476,
    "ashen": 16473,
    "danbooru": 24000,
    "pixai": 30877,
    "cl_tagger": 51213,
    "camie": 70527,
    "cl_tagger_v2": 108139,
}


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _tag_content(family_id: str, n_tags: int | None = None) -> bytes:
    """Minimal tag metadata in the family's measured format."""
    family = FAMILIES[family_id]
    n = family.n_tags if n_tags is None else n_tags
    fmt = family.tag_format
    if fmt == "csv":
        lines = ["tag_id,name,category,count"]
        lines.extend(f"{i},tag_{i},0,1" for i in range(n))
        return ("\n".join(lines) + "\n").encode("utf-8")
    if fmt == "cl_tagger_mapping":
        data = {
            str(i): {"tag": f"tag_{i}", "category": "General"} for i in range(n)
        }
        return json.dumps(data).encode("utf-8")
    if fmt == "camie_metadata":
        data = {
            "dataset_info": {
                "total_tags": n,
                "tag_mapping": {
                    "idx_to_tag": {str(i): f"tag_{i}" for i in range(n)},
                    "tag_to_category": {f"tag_{i}": "general" for i in range(n)},
                },
            }
        }
        return json.dumps(data).encode("utf-8")
    if fmt == "pixai_config":
        data = {
            "tags": [f"tag_{i}" for i in range(n)],
            "tags_split": [["general", n - 4], ["rating", 4]],
        }
        return json.dumps(data).encode("utf-8")
    if fmt == "cl_tagger_v2_vocabulary":
        data = {
            "num_tags": n,
            "idx_to_tag": {str(i): f"tag_{i}" for i in range(n)},
            "tag_to_category": {f"tag_{i}": "General" for i in range(n)},
        }
        return json.dumps(data).encode("utf-8")
    raise AssertionError(f"unhandled tag format {fmt!r}")


def _write_padded(path: Path, content: bytes, size: int, pad: bytes) -> None:
    assert len(content) <= size, f"{path.name}: content larger than expected size"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content + pad * (size - len(content)))


def _write_sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)


def _write_required_file(
    folder: Path, family_id: str, rel: str, expected: int, n_tags: int | None = None
) -> None:
    family = FAMILIES[family_id]
    target = folder / rel
    if rel == family.tag_file:
        pad = b"\n" if family.tag_format == "csv" else b" "
        _write_padded(target, _tag_content(family_id, n_tags), expected, pad)
    elif rel.endswith(".json"):
        _write_padded(target, b"{}", expected, b" ")
    elif rel.endswith(".py"):
        _write_padded(target, b"# synthetic tagger pipeline\n", expected, b"\n")
    else:
        _write_sparse(target, expected)


def _build_ready_model(
    root: Path, slug: str, folder_name: str | None = None, n_tags: int | None = None
) -> Path:
    spec = registry.get(slug)
    family_id = SLUG_FAMILY[slug]
    family = FAMILIES[family_id]
    sizes = expected_file_sizes()[spec.repo]
    folder = root / (folder_name or slug)
    folder.mkdir(parents=True, exist_ok=True)
    for rel in family.required_files:
        _write_required_file(folder, family_id, rel, sizes[rel], n_tags=n_tags)
    return folder


def _tree_snapshot(root: Path) -> list[tuple[str, int, int]]:
    snapshot: list[tuple[str, int, int]] = []
    for entry in sorted(root.rglob("*")):
        stat = entry.stat()
        snapshot.append(
            (entry.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns)
        )
    return snapshot


@pytest.fixture(scope="module")
def ready_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("ready_models")
    for slug in registry.all_slugs():
        _build_ready_model(root, slug)
    return root


@pytest.fixture(scope="module")
def ready_states(ready_tree):
    return ModelStore(ready_tree).inspect()


# -- metadata / signature tables ----------------------------------------


def test_default_root_is_paths_default_model_dir() -> None:
    assert ModelStore().root == paths.default_model_dir()


def test_spec_signatures_are_the_documented_ones() -> None:
    for family_id, signature in SPEC_SIGNATURES.items():
        assert FAMILIES[family_id].signature == signature
    assert FAMILIES["ashen"].signature == ("model.safetensors", "selected_tags.csv")
    assert set(FAMILIES) == set(SPEC_SIGNATURES) | {"ashen"}


def test_expected_n_tags_match_spec() -> None:
    assert {family_id: FAMILIES[family_id].n_tags for family_id in FAMILIES} == SPEC_N_TAGS


def test_all_17_slugs_map_to_a_family() -> None:
    assert len(SLUG_FAMILY) == 17
    assert set(SLUG_FAMILY) == set(registry.all_slugs())
    counts: dict[str, int] = {}
    for slug in registry.all_slugs():
        family_id = family_for_spec(registry.get(slug))
        assert family_id == SLUG_FAMILY[slug]
        counts[family_id] = counts.get(family_id, 0) + 1
    assert counts == {
        "animetimm": 6,
        "wd_v3": 5,
        "ashen": 1,
        "danbooru": 1,
        "cl_tagger": 1,
        "camie": 1,
        "pixai": 1,
        "cl_tagger_v2": 1,
    }


def test_every_required_file_has_a_bundled_inventory_size() -> None:
    inventory = expected_file_sizes()
    assert len(inventory) == 17
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        sizes = inventory[spec.repo]
        for rel in FAMILIES[SLUG_FAMILY[slug]].required_files:
            assert rel in sizes, f"{slug}: {rel} missing from hf_inventory.json"
            assert sizes[rel] > 0


# -- family signature detection ----------------------------------------


@pytest.mark.parametrize("family_id", FAMILY_ORDER)
def test_family_signature_detected_from_synthetic_folder(
    tmp_path: Path, family_id: str
) -> None:
    folder = tmp_path / family_id
    for rel in FAMILIES[family_id].signature:
        _touch(folder / rel)
    assert detect_family(folder) == family_id


def test_signature_priority_overlaps(tmp_path: Path) -> None:
    # animetimm models that also ship model.onnx stay animetimm (preprocess.json)
    animetimm = tmp_path / "animetimm"
    for rel in ("model.onnx", "model.safetensors", "preprocess.json", "selected_tags.csv"):
        _touch(animetimm / rel)
    assert detect_family(animetimm) == "animetimm"

    # WD v3 repos also ship model.safetensors but stay wd_v3 (model.onnx)
    wd = tmp_path / "wd"
    for rel in ("model.onnx", "model.safetensors", "selected_tags.csv"):
        _touch(wd / rel)
    assert detect_family(wd) == "wd_v3"

    # ashen has no model.onnx and no preprocess.json
    ashen = tmp_path / "ashen"
    for rel in ("model.safetensors", "selected_tags.csv"):
        _touch(ashen / rel)
    assert detect_family(ashen) == "ashen"


def test_no_signature_for_lone_weights_or_empty_folder(tmp_path: Path) -> None:
    lone = tmp_path / "lone"
    _touch(lone / "model.onnx")
    assert detect_family(lone) is None

    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_family(empty) is None
    assert detect_family(tmp_path / "does-not-exist") is None


# -- ready / incomplete / invalid --------------------------------------


def test_inspect_returns_one_state_per_known_model_on_empty_root(
    tmp_path: Path,
) -> None:
    states = ModelStore(tmp_path).inspect()
    assert list(states) == list(registry.all_slugs())
    assert len(states) == 17
    for slug, state in states.items():
        family = FAMILIES[SLUG_FAMILY[slug]]
        assert state.status == ModelStatus.INCOMPLETE
        assert state.status in {"ready", "incomplete", "invalid"}
        assert state.path is None
        assert state.missing == family.required_files
        assert state.reason
        assert state.n_tags_found is None
        assert state.size_bytes == 0


def test_inspect_missing_root_is_all_incomplete(tmp_path: Path) -> None:
    states = ModelStore(tmp_path / "nope").inspect()
    assert len(states) == 17
    assert all(state.status == ModelStatus.INCOMPLETE for state in states.values())


@pytest.mark.parametrize("slug", registry.all_slugs())
def test_ready_model(ready_states, slug: str) -> None:
    state = ready_states[slug]
    spec = registry.get(slug)
    family = FAMILIES[SLUG_FAMILY[slug]]
    sizes = expected_file_sizes()[spec.repo]
    assert state.status == ModelStatus.READY
    assert state.path is not None and state.path.name == slug
    assert state.missing == ()
    assert state.reason
    assert state.n_tags_found == family.n_tags
    assert state.size_bytes == sum(sizes[rel] for rel in family.required_files)


def test_incomplete_lists_missing_tag_file(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "wd-vit-v3")
    (folder / "selected_tags.csv").unlink()
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.status == ModelStatus.INCOMPLETE
    assert state.missing == ("selected_tags.csv",)
    assert state.n_tags_found is None
    assert "missing" in state.reason
    assert state.path == folder


def test_incomplete_lists_missing_primary_weights(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "wd-vit-v3")
    (folder / "model.onnx").unlink()
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.status == ModelStatus.INCOMPLETE
    assert state.missing == ("model.onnx",)
    assert state.n_tags_found == FAMILIES["wd_v3"].n_tags


def test_cl_tagger_v2_missing_external_data_is_incomplete(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "cl-tagger-v2")
    (folder / "v2_01a/model.onnx.data").unlink()
    state = ModelStore(tmp_path).inspect()["cl-tagger-v2"]
    assert state.status == ModelStatus.INCOMPLETE
    assert state.missing == ("v2_01a/model.onnx.data",)


def test_cl_tagger_v2_missing_split_part_is_incomplete(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "cl-tagger-v2")
    (folder / "v2_01a/model_split_files/part1.onnx.data").unlink()
    state = ModelStore(tmp_path).inspect()["cl-tagger-v2"]
    assert state.status == ModelStatus.INCOMPLETE
    assert state.missing == ("v2_01a/model_split_files/part1.onnx.data",)


def test_invalid_reports_n_tags_mismatch(tmp_path: Path) -> None:
    slug = "wd-vit-v3"
    family_id = SLUG_FAMILY[slug]
    family = FAMILIES[family_id]
    expected_size = expected_file_sizes()[registry.get(slug).repo][family.tag_file]
    folder = _build_ready_model(tmp_path, slug)
    # Same file size, one tag fewer -> only the n_tags check fails.
    _write_padded(
        folder / family.tag_file,
        _tag_content(family_id, family.n_tags - 1),
        expected_size,
        b"\n",
    )
    state = ModelStore(tmp_path).inspect()[slug]
    assert state.status == ModelStatus.INVALID
    assert state.missing == ()
    assert state.n_tags_found == family.n_tags - 1
    assert f"expected {family.n_tags}" in state.reason
    assert f"found {family.n_tags - 1}" in state.reason


def test_invalid_reports_size_mismatch(tmp_path: Path) -> None:
    slug = "wd-vit-v3"
    spec = registry.get(slug)
    expected = expected_file_sizes()[spec.repo]["model.onnx"]
    folder = _build_ready_model(tmp_path, slug)
    _write_sparse(folder / "model.onnx", expected - 1_000_000)
    state = ModelStore(tmp_path).inspect()[slug]
    assert state.status == ModelStatus.INVALID
    assert state.missing == ()
    assert "model.onnx" in state.reason
    assert f"expected {expected}" in state.reason
    assert f"found {expected - 1_000_000}" in state.reason
    assert state.n_tags_found == FAMILIES["wd_v3"].n_tags


def test_invalid_unparseable_tag_metadata(tmp_path: Path) -> None:
    slug = "camie-tagger-v2"
    family = FAMILIES["camie"]
    expected = expected_file_sizes()[registry.get(slug).repo][family.tag_file]
    folder = _build_ready_model(tmp_path, slug)
    _write_padded(folder / family.tag_file, b"not json", expected, b" ")
    state = ModelStore(tmp_path).inspect()[slug]
    assert state.status == ModelStatus.INVALID
    assert state.n_tags_found is None
    assert "tag metadata unreadable" in state.reason


def test_size_tolerance_accepts_tiny_drift_and_rejects_truncation(
    tmp_path: Path,
) -> None:
    slug = "wd-vit-v3"
    expected = expected_file_sizes()[registry.get(slug).repo]["model.onnx"]
    allowed = int(expected * 1e-6)
    assert allowed > 100
    assert size_within_tolerance(expected + 100, expected)
    assert not size_within_tolerance(expected + allowed + 1, expected)

    folder = _build_ready_model(tmp_path, slug)
    _write_sparse(folder / "model.onnx", expected + 100)
    assert ModelStore(tmp_path).inspect()[slug].status == ModelStatus.READY

    _write_sparse(folder / "model.onnx", expected + allowed + 1)
    assert ModelStore(tmp_path).inspect()[slug].status == ModelStatus.INVALID


def test_size_tolerance_is_zero_for_small_files(tmp_path: Path) -> None:
    slug = "animetimm-caformer-b36"
    expected = expected_file_sizes()[registry.get(slug).repo]["preprocess.json"]
    assert int(expected * 1e-6) == 0
    assert size_within_tolerance(expected, expected)
    assert not size_within_tolerance(expected + 1, expected)

    folder = _build_ready_model(tmp_path, slug)
    _write_padded(folder / "preprocess.json", b"{}", expected + 1, b" ")
    state = ModelStore(tmp_path).inspect()[slug]
    assert state.status == ModelStatus.INVALID
    assert "preprocess.json" in state.reason


def test_extra_files_do_not_invalidate_a_ready_model(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "wd-vit-v3")
    (folder / "pytorch_model.bin").write_bytes(b"duplicate")
    (folder / "model.msgpack").write_bytes(b"jax duplicate")
    (folder / "events.out.tfevents.1.2.3").write_bytes(b"junk")
    (folder / "notes").mkdir()
    (folder / "notes" / "readme.txt").write_text("junk", encoding="utf-8")
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.status == ModelStatus.READY


def test_alternate_weight_files_are_not_required(tmp_path: Path) -> None:
    # The signature + canonical loader weights are required; model.safetensors
    # is an embedding-only alternate for WD v3.
    folder = _build_ready_model(tmp_path, "wd-vit-v3")
    (folder / "model.safetensors").write_bytes(b"")
    assert ModelStore(tmp_path).inspect()["wd-vit-v3"].status == ModelStatus.READY


def test_repo_basename_folder_is_recognised(tmp_path: Path) -> None:
    spec = registry.get("wd-vit-v3")
    folder = _build_ready_model(
        tmp_path, "wd-vit-v3", folder_name=spec.repo.rsplit("/", 1)[-1]
    )
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.status == ModelStatus.READY
    assert state.path == folder


def test_unique_family_folder_is_matched_by_signature(tmp_path: Path) -> None:
    folder = _build_ready_model(tmp_path, "camie-tagger-v2", folder_name="my-camie-copy")
    state = ModelStore(tmp_path).inspect()["camie-tagger-v2"]
    assert state.status == ModelStatus.READY
    assert state.path == folder


# -- HF cache layout ---------------------------------------------------


def _build_hf_cache_model(
    root: Path, slug: str, revision: str | None = None, symlink: bool = True
) -> Path:
    spec = registry.get(slug)
    family = FAMILIES[SLUG_FAMILY[slug]]
    sizes = expected_file_sizes()[spec.repo]
    cache = root / ("models--" + spec.repo.replace("/", "--"))
    snapshot = cache / "snapshots" / (revision or spec.revision)
    snapshot.mkdir(parents=True, exist_ok=True)
    for rel in family.required_files:
        target = snapshot / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if symlink:
            blob = cache / "blobs" / ("blob-" + rel.replace("/", "-"))
            if rel == family.tag_file:
                pad = b"\n" if family.tag_format == "csv" else b" "
                _write_padded(blob, _tag_content(SLUG_FAMILY[slug]), sizes[rel], pad)
            elif rel.endswith(".json"):
                _write_padded(blob, b"{}", sizes[rel], b" ")
            elif rel.endswith(".py"):
                _write_padded(blob, b"# synthetic\n", sizes[rel], b"\n")
            else:
                _write_sparse(blob, sizes[rel])
            target.symlink_to(os.path.relpath(blob, target.parent))
        else:
            _write_required_file(snapshot, SLUG_FAMILY[slug], rel, sizes[rel])
    return snapshot


def test_hf_cache_layout_is_recognised_in_place(tmp_path: Path) -> None:
    snapshot = _build_hf_cache_model(tmp_path, "wd-vit-v3")
    states = ModelStore(tmp_path).inspect()
    state = states["wd-vit-v3"]
    assert state.status == ModelStatus.READY
    assert state.path == snapshot
    assert state.n_tags_found == FAMILIES["wd_v3"].n_tags
    # Nothing was copied out of the cache: root has only the cache directory.
    assert [entry.name for entry in tmp_path.iterdir()] == [
        "models--SmilingWolf--wd-vit-tagger-v3"
    ]
    assert (snapshot / "model.onnx").is_symlink()


def test_hf_cache_prefers_the_spec_revision(tmp_path: Path) -> None:
    spec = registry.get("wd-vit-v3")
    snapshot = _build_hf_cache_model(tmp_path, "wd-vit-v3", revision=spec.revision)
    other = tmp_path / ("models--" + spec.repo.replace("/", "--")) / "snapshots" / "zzz-other"
    other.mkdir(parents=True)
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.path == snapshot
    assert state.status == ModelStatus.READY


def test_hf_cache_single_snapshot_is_used_when_revision_differs(tmp_path: Path) -> None:
    snapshot = _build_hf_cache_model(tmp_path, "wd-vit-v3", revision="deadbeef")
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.path == snapshot
    assert state.status == ModelStatus.READY


def test_hf_cache_missing_snapshot_files_is_incomplete(tmp_path: Path) -> None:
    snapshot = _build_hf_cache_model(tmp_path, "wd-vit-v3")
    (snapshot / "selected_tags.csv").unlink()
    state = ModelStore(tmp_path).inspect()["wd-vit-v3"]
    assert state.status == ModelStatus.INCOMPLETE
    assert state.missing == ("selected_tags.csv",)


# -- unknown folders / custom model hook --------------------------------


def test_unknown_folder_with_weights_file(tmp_path: Path) -> None:
    mystery = tmp_path / "mystery-model"
    mystery.mkdir()
    (mystery / "model.onnx").write_bytes(b"weights")

    states = ModelStore(tmp_path).inspect()
    key = "custom:mystery-model"
    assert key in states
    state = states[key]
    assert state.status == ModelStatus.UNKNOWN
    assert state.path == mystery
    assert state.missing == ()
    assert "custom model" in state.reason
    assert "model.onnx" in state.reason
    assert state.n_tags_found is None
    assert state.size_bytes == len(b"weights")

    candidates = ModelStore(tmp_path).custom_candidates()
    assert set(candidates) == {key}
    spec = candidates[key]
    assert isinstance(spec, CustomModelSpec)
    assert spec.slug == key
    assert spec.folder == "mystery-model"
    assert spec.path == mystery
    assert spec.weights_file == "model.onnx"


def test_empty_folder_and_non_model_folder_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "empty-folder").mkdir()
    notes = tmp_path / "notes-only"
    notes.mkdir()
    (notes / "readme.txt").write_text("nothing to load", encoding="utf-8")
    states = ModelStore(tmp_path).inspect()
    assert len(states) == 17
    assert not any(slug.startswith("custom:") for slug in states)


def test_nested_weights_file_marks_unknown_folder(tmp_path: Path) -> None:
    folder = tmp_path / "nested-model"
    (folder / "onnx").mkdir(parents=True)
    (folder / "onnx" / "model.onnx").write_bytes(b"x")
    assert find_weights_file(folder) == "onnx/model.onnx"
    states = ModelStore(tmp_path).inspect()
    assert states["custom:nested-model"].status == ModelStatus.UNKNOWN


def test_custom_slug_format() -> None:
    assert custom_slug("my-folder") == "custom:my-folder"


# -- read-only guarantee ------------------------------------------------


def test_inspection_is_read_only(tmp_path: Path) -> None:
    _build_ready_model(tmp_path, "wd-vit-v3")
    mystery = tmp_path / "mystery-model"
    mystery.mkdir()
    (mystery / "weights.safetensors").write_bytes(b"abc")
    (tmp_path / "empty").mkdir()
    before = _tree_snapshot(tmp_path)
    ModelStore(tmp_path).inspect()
    ModelStore(tmp_path).custom_candidates()
    after = _tree_snapshot(tmp_path)
    assert before == after


# -- tag metadata parsers -----------------------------------------------


def test_read_n_tags_all_formats(tmp_path: Path) -> None:
    for family_id in FAMILY_ORDER:
        family = FAMILIES[family_id]
        target = tmp_path / f"{family_id}.tag"
        content = _tag_content(family_id, n_tags=5)
        target.write_bytes(content)
        assert read_n_tags(target, family.tag_format) == 5


def test_read_n_tags_rejects_bad_metadata(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(TagMetadataError):
        read_n_tags(bad, "camie_metadata")
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"tags": 3}', encoding="utf-8")
    with pytest.raises(TagMetadataError):
        read_n_tags(wrong, "pixai_config")
    with pytest.raises(TagMetadataError):
        read_n_tags(wrong, "no-such-format")


def test_csv_reader_skips_blank_lines(tmp_path: Path) -> None:
    csv_file = tmp_path / "selected_tags.csv"
    csv_file.write_text("tag_id,name\n0,a\n\n1,b\n\n", encoding="utf-8")
    assert read_n_tags(csv_file, "csv") == 2


# -- CLI ----------------------------------------------------------------


def test_cli_inspect_prints_table(tmp_path: Path) -> None:
    _build_ready_model(tmp_path, "wd-vit-v3")
    mystery = tmp_path / "mystery-model"
    mystery.mkdir()
    (mystery / "model.onnx").write_bytes(b"abc")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "booru_dataset_tagger.core.model_store",
            "--inspect",
            str(tmp_path),
        ],
        cwd=paths.workspace_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["slug", "status", "path", "reason", "/", "missing", "n_tags", "size"]
    assert any(line.startswith("wd-vit-v3") and "ready" in line for line in lines)
    assert any("custom:mystery-model" in line and "unknown" in line for line in lines)
    incomplete = next(line for line in lines if line.startswith("animetimm-caformer-b36"))
    assert "incomplete" in incomplete
    assert "model.safetensors" in incomplete
    assert "missing:" in incomplete


def test_cli_rejects_missing_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "booru_dataset_tagger.core.model_store",
            "--inspect",
            str(tmp_path / "does-not-exist"),
        ],
        cwd=paths.workspace_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "not a directory" in result.stderr


def test_model_state_field_order() -> None:
    state = ModelState("ready", None, (), "ok", 1, 2)
    assert state.status == "ready"
    assert state.path is None
    assert state.missing == ()
    assert state.reason == "ok"
    assert state.n_tags_found == 1
    assert state.size_bytes == 2
