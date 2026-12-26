# 06 — Abstraction layer: decoders, thresholds, embeddings, adapter registry

**Status:** DONE · **Depends on:** 02, 05 · **Blocks:** 07, 11, 16

## Goal
Raw output → dense probabilities with the right sigmoid policy; tag names, categories and rating indices; threshold artifacts; embeddings; and the 17-row adapter registry.

## Inputs
- spec cards `output`, `tags`, `embeddings`; `docs/abstraction_layer_findings.md` §2 and §4 (adapter assignment table)
- `SPEC.md` §1.2 *Decoding, thresholds and MCut*; D-005, D-019, D-029, D-030

## Steps
1. `core/decoders.py`: five decoders + `decode(raw, apply_sigmoid)`.
2. `core/thresholds.py`: parse the five artifact kinds; `ThresholdArtifacts`; `resolve()`.
3. `core/embeddings.py`: timm pre-logits, ONNX `embedding` output, lazy WD v3 torch, pixai head hook.
4. `core/adapters.py`: `AdapterBundle` per slug, mirroring findings §4.
5. `scripts/capability_check.py`: print the 17-row capability matrix and compare it to `docs/model_matrix.md`.

## Checklist
- [x] the five decoders cover all 17 models and return `n_tags` names + canonical category ids + rating indices — evidence: `tests/test_decoders.py::test_five_decoders_cover_all_17_models`, `::test_categories_are_canonical_ids`, `::test_rating_indices_come_from_the_metadata`, `::test_real_metadata_decodes` (17/17 on `models/`); `core/decoders.py`
- [x] sigmoid policy: WD v3 ×5 and danbooru `model_prob.onnx` are `probs` (no second sigmoid); the other 11 are `logits` → sigmoid — evidence: `tests/test_decoders.py::test_sigmoid_policy_is_per_model`, `::test_decode_known_logit_vector`, `::test_probs_models_are_not_sigmoided_twice`, `::test_sigmoid_is_numerically_stable`
- [x] rating indices come from the metadata: 0–3 / 20–23 / 30873–30876 / scattered / none — evidence: `tests/test_decoders.py::test_rating_indices_come_from_the_metadata`, `::test_rating_name_mismatch_raises`, `::test_real_cl_tagger_v2_vocabulary_and_metrics`
- [x] threshold artifacts parsed: animetimm per-category + per-tag; pixai per-category; danbooru 0.38/0.73; camie 0.4918/0.6143; cl-tagger-v2 `best_thr` — evidence: `tests/test_thresholds.py::test_animetimm_per_category_and_per_tag`, `::test_pixai_per_category_thresholds`, `::test_danbooru_operating_point`, `::test_camie_operating_point_from_validation_results`, `::test_cl_tagger_v2_per_tag_layer_default_on`, `::test_real_threshold_artifacts`; `core/thresholds.py`
- [x] `thresholds.resolve()` implements the D-030 chain (per-tag layer → user value → per-category → operating point → 0.5) — evidence: `tests/test_thresholds.py::test_resolve_level_1_per_tag_layer_wins_over_user_value`, `::test_resolve_level_2_user_value_when_the_tag_has_no_layer_value`, `::test_resolve_level_3_per_category_artifact`, `::test_resolve_level_4_operating_point`, `::test_resolve_level_5_default_half`
- [x] cl-tagger-v2's calibration table is parsed and exposed but not applied (D-029) — evidence: `tests/test_thresholds.py::test_cl_tagger_v2_calibration_table_is_parsed_but_not_applied`, `::test_cl_tagger_v2_tag_names_must_match_the_vocabulary_order`, `::test_real_threshold_artifacts` (float16 `[108139, 100]`, `tag_names_verified=True`)
- [x] embeddings: 13/17 have a capability; the 4 ONNX-only Group B models report *no embeddings* — evidence: `tests/test_embeddings.py::test_13_of_17_have_an_embedding_capability`, `::test_embedding_class_per_family`, `::test_embedding_dim_per_model`; live `pixai` hook L2 73.6176 and `wd-vit-v3` (1,768) in `tracking.md` 08/evidence
- [x] `adapters.py` matches findings §4 row for row for all 17 models — evidence: `tests/test_adapters.py::test_adapters_match_findings_section4_row_for_row` (parses `docs/abstraction_layer_findings.md` §4 read-only), `::test_onnx_alt_embedding_attaches_to_the_onnx_backend`, `::test_build_adapter_builds_all_parts_without_loading`
- [x] `scripts/capability_check.py` output matches `docs/model_matrix.md` — evidence: `tracking.md` 08/evidence — `python scripts/capability_check.py` → 17 rows, `matched 17/17 rows against model_matrix.md (+ findings §2 batching)`, exit 0; tampered matrix → exit 1; `tests/test_adapters.py::test_capability_check_matches_all_17_real_models`, `::test_capability_check_detects_a_mismatch`

## Artifacts
`core/decoders.py`, `core/thresholds.py`, `core/embeddings.py`, `core/adapters.py`, `scripts/capability_check.py`, tests.

## Gotchas
- n_tags mismatches are `invalid` models, not crashes.
- camie's main output is `refined_predictions` (outputs[1]).
- danbooru `model_prob.onnx` = probs, `model.onnx` = logits; the spec card names `model_prob.onnx` as primary.
- WD v3 embeddings load torch lazily — do not load it for inference.
- cl-tagger-v2's `model_tag_metrics.npz` `tag_names` must match the vocabulary order.
