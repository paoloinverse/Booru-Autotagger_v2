# 03 — Model library: storage, smart inspection, validation

**Status:** DONE · **Depends on:** 01, 02 · **Blocks:** 04, 15

## Goal
Point the app at a model storage directory (default `./models/`, or any directory the user picks) and get, per known model, a `ready` / `incomplete` / `unknown` / `invalid` state with the reason — read-only, reusing independently downloaded models and recognising an HF cache layout.

## Inputs
- `SPEC.md` §1.1 *Local Model Storage with Smart Inspection*; §1.2 *Models: fetching, storage, inspection* (signatures, states, n_tags list)
- `reports/download_manifest.json` (expected files + sizes), spec cards `files` block
- D-028 (custom model)

## Steps
1. `core/model_store.py`: `ModelStore(root)`, `inspect() -> dict[slug, ModelState]`, `ModelState(status, path, missing, reason, n_tags_found, size_bytes)`.
2. Family signatures (7) exactly as `SPEC.md` §1.2.
3. Validation: primary weights present; file sizes within tolerance of the manifest; tag metadata parses to the expected n_tags.
4. HF cache layout: `models--<org>--<repo>/snapshots/<rev>/` recognised and returned in place.
5. `unknown` detection: folder with a weights file but no known signature → `unknown`; custom-model registration hook (D-028).
6. CLI: `python -m booru_dataset_tagger.core.model_store --inspect DIR` prints the table.
7. Tests with synthetic directory trees.

## Checklist
- [x] `inspect()` returns one state per known model with `status ∈ {ready, incomplete, invalid}` and a reason — evidence: `tests/test_model_store.py::test_inspect_returns_one_state_per_known_model_on_empty_root`, `::test_ready_model`, `::test_incomplete_lists_missing_tag_file`, `::test_invalid_reports_n_tags_mismatch` (pytest: 106 passed)
- [x] all 7 family signatures are detected from synthetic folders — evidence: `tests/test_model_store.py::test_family_signature_detected_from_synthetic_folder` (8 parametrized families = the 7 SPEC §1.2 signatures + ashen, D-031), `::test_signature_priority_overlaps`
- [x] `incomplete` lists the missing files; `invalid` names the mismatch (n_tags expected vs found, or the size mismatch) — evidence: `tests/test_model_store.py::test_incomplete_lists_missing_tag_file`, `::test_incomplete_lists_missing_primary_weights`, `::test_cl_tagger_v2_missing_external_data_is_incomplete`, `::test_invalid_reports_n_tags_mismatch`, `::test_invalid_reports_size_mismatch`
- [x] `ready` requires primary weights + sizes within tolerance + the tag metadata count — evidence: `tests/test_model_store.py::test_ready_model` (all 17 slugs), `::test_size_tolerance_accepts_tiny_drift_and_rejects_truncation`, `::test_size_tolerance_is_zero_for_small_files`
- [x] the HF cache layout is recognised and used in place (no copy) — evidence: `tests/test_model_store.py::test_hf_cache_layout_is_recognised_in_place`, `::test_hf_cache_prefers_the_spec_revision`, `::test_hf_cache_single_snapshot_is_used_when_revision_differs`
- [x] an unknown folder with a weights file is `unknown` (offered as a custom model); an empty folder is ignored — evidence: `tests/test_model_store.py::test_unknown_folder_with_weights_file` (`custom:mystery-model`, `CustomModelSpec` hook), `::test_empty_folder_and_non_model_folder_are_ignored`, `::test_nested_weights_file_marks_unknown_folder`
- [x] inspection is read-only: a tree snapshot (paths, sizes, mtimes) before and after is identical — evidence: `tests/test_model_store.py::test_inspection_is_read_only`
- [x] the size tolerance is a named constant, commented and documented in `DESIGN.md` §7.1 — evidence: `DESIGN.md` §7.1 (`SIZE_TOLERANCE_RATIO = 1e-6`, `SIZE_TOLERANCE_BYTES = 0`), `core/model_store.py` constants + comment, `tests/test_model_store.py::test_size_tolerance_accepts_tiny_drift_and_rejects_truncation`
- [x] `--inspect DIR` prints the table — evidence: command output in `tracking.md` (05/end entry), `tests/test_model_store.py::test_cli_inspect_prints_table`

## Artifacts
`core/model_store.py`, `tests/test_model_store.py`

## Gotchas
- cl-tagger-v2 has 6 weight files per version (`model.onnx`, `model.onnx.data`, 4 split parts) — a missing `.data` must be reported, not ignored.
- Repos contain duplicates (`pytorch_model.bin`, tfevents, `model.msgpack`) — the manifest's exclude patterns matter.
- Never move, delete or rename anything (inspection is read-only).
- The tolerance must not mask a truncated download: compare against the manifest's expected sizes.
