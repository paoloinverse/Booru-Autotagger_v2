# 02 — Model spec registry (bundled model facts)

**Status:** DONE · **Depends on:** 01 · **Blocks:** 03, 05, 06, 07, 08, 15

## Goal
The 17 measured spec cards become typed, validated model facts inside the package — the single source the abstraction layer, the GUI and the exports read from. No network, no hand transcription.

## Inputs
- `booru_taggers_abstraction_layer_handoff/reports/specs/*.json` (17, schema `tagger_spec/v1`), `models.yaml`, `reports/cpu_profile.json`, `reports/download_manifest.json`, `reports/batching_check.json`
- `docs/model_matrix.md`, `docs/abstraction_layer_findings.md` §1–§4
- `DECISION_LOG.md` D-015, D-016

## Steps
1. `scripts/sync_model_specs.py`: copy the 17 spec cards + the four manifests into `src/booru_dataset_tagger/data/`; write `INDEX.json` (relative path → sha256 → source path); `--check` re-hashes and fails on drift; never writes into the handoff.
2. `core/model_specs.py`: dataclasses `ModelSpec`, `LoaderSpec`, `PreprocessSpec`, `TagSpec`, `ThresholdSpec`, `EmbeddingSpec`, `BatchingSpec`, `RuntimeSpec`; `load_spec(path) -> ModelSpec`; validation errors name the slug and the field.
3. `core/categories.py`: canonical ids and order (D-016); `map_category(label)`; per-model category map; extras `artist`, `year`, `style`.
4. `core/registry.py`: `MODEL_REGISTRY` (17), `get(slug)`, `all_slugs()`, capability flags, `suggested_device(slug)` from the <20 / 20–30 / ≥30 CPU-s/img rule.
5. Tests.

## Checklist
- [x] `scripts/sync_model_specs.py` copies the 17 cards + `models.yaml` + `cpu_profile.json` + `download_manifest.json` + `batching_check.json` into `data/` and writes `INDEX.json` with a sha256 per file; `--check` passes and fails when a copy is modified — evidence: `python scripts/sync_model_specs.py --check` → `OK: 21 bundled files match INDEX.json and their handoff sources`; `tests/test_spec_drift.py::test_check_cli_passes` and `::test_check_fails_when_a_bundled_copy_is_modified` passed
- [x] `core/model_specs.py` loads all 17 cards into typed dataclasses without error — evidence: `tests/test_model_specs.py` passed (`test_loads_all_17_cards_into_typed_specs`)
- [x] `MODEL_REGISTRY` has exactly 17 entries; spot checks: `wd-vit-v3` n_classes 10,861, `cl-tagger-v2` 108,139, pixai ratings 30873–30876, camie ratings 20–23, danbooru no ratings, 5 WD v3 `output_kind == "probs"` — evidence: `tests/test_registry.py` passed (`test_registry_has_exactly_17_entries`, `test_spot_checks`)
- [x] the final group comes from the spec cards, not `group_guide` (cl-tagger-v2 is B) — evidence: `tests/test_registry.py::test_final_group_uses_card_facts_not_group_guide` passed (`group_guide == "C"`, `group == "B"`; A/B/C counts 12/4/1)
- [x] every model category label maps to a canonical id; `artist` / `year` / `style` become extras; an unknown label raises — evidence: `tests/test_categories.py` passed (`test_every_model_category_label_maps_to_canonical_id`, `test_unknown_category_raises`)
- [x] `suggested_device()` reproduces the SPEC §1.2 placement table for all 17 models (CPU / either / GPU first) — evidence: `tests/test_placement_rule.py::test_placement_table_for_all_17_models` passed
- [x] a test asserts the bundled copies are byte-identical to the handoff sources and the handoff tree is unmodified — evidence: `tests/test_spec_drift.py` passed (`test_bundled_copies_are_byte_identical_to_handoff`, `test_handoff_tree_is_unmodified`)
- [x] a negative test rejects a card with a missing `output.sigmoid_included` or an unknown category label — evidence: `tests/test_model_specs.py::test_missing_sigmoid_included_is_rejected` and `::test_unknown_category_label_is_rejected` passed

## Artifacts
`scripts/sync_model_specs.py`, `src/booru_dataset_tagger/data/{specs/*.json,models.yaml,cpu_profile.json,download_manifest.json,batching_check.json,INDEX.json}`, `core/model_specs.py`, `core/categories.py`, `core/registry.py`, tests.

## Gotchas
- `gated` is a bool in the spec cards and `auto` in `models.yaml` — normalise.
- Categories are `{code: name}` (WD v3, animetimm) or `{name: count}` (camie, cl-tagger, pixai, cl-tagger-v2) — normalise both.
- The handoff docs are generated (`make_reports.py --check`); never edit them.
- `INDEX.json` hashes are the drift guard: regenerate with the script, never by hand.
