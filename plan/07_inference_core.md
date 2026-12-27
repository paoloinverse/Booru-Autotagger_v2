# 07 — Inference core: thresholds, MCut, ensemble, promotion, filters, ordering

**Status:** DONE · **Depends on:** 02, 06 · **Blocks:** 09, 11, 12, 16

## Goal
The pure decision pipeline of `DESIGN.md` §4: dense probabilities in, ordered `TagResult` list out — every rule of `SPEC.md` §1.2 *Decoding, thresholds and MCut*, *Positive tag promotion*, *List immunity* and §1.1 *Category Filtering & Tag Topology*.

## Inputs
- `SPEC.md` §1.1 *Granular Thresholding*, *Category Filtering*, *Negative Substring Filtering*, *Positive Tag Promotion*, *Per-Node List Immunity*; the four matching §1.2 sub-sections
- D-001, D-002, D-003, D-005, D-016, D-017, D-030
- `reports/outputs/*.npy` (recorded probability matrices for the pipeline check)

## Steps
1. `core/pipeline.py`: `resolve_thresholds()`, `mcut()`, `ensemble_average()`, `promote()`, `filter_negatives()`, `apply_categories()`, `order_and_cap()`; `run_pipeline(per_model, request) -> list[TagResult]`.
2. Immunity resolution: `effective_flags(path, immunity_map)` (nearest ancestor-or-self).
3. Positive entry validation against the loaded vocabularies.
4. Tests with synthetic vectors; `scripts/pipeline_check.py` on the recorded matrices.

## Checklist
- [x] threshold resolution: per-tag layer → user value → per-category artifact → operating point → 0.5 (D-030) — evidence: `tests/test_thresholds.py::test_resolve_level_1_per_tag_layer_wins_over_user_value` … `::test_resolve_level_5_default_half`, `::test_pipeline_resolve_thresholds_returns_the_whole_vector`
- [x] a user value overrides the artifact default; clearing it restores the artifact value — evidence: `tests/test_thresholds.py::test_user_value_overrides_the_artifact_default_and_clearing_restores_it`, `::test_pipeline_resolve_thresholds_user_override_and_clearing`; `tests/test_ensemble.py::test_user_value_overrides_the_artifact_and_clearing_restores_it`
- [x] MCut: filter ≥ 0.05, descending, midpoint of the largest adjacent gap; edge cases (<2 values, all equal) defined — evidence: `tests/test_mcut.py` (all 8 tests)
- [x] MCut is computed on the un-promoted scores and overrides the per-model comparison for the image; the per-model values are untouched — evidence: `tests/test_pipeline.py::test_mcut_on_vs_off_on_the_same_scores`, `::test_mcut_ignores_the_per_model_thresholds_and_restores_them_when_off`, `::test_per_model_thresholds_are_not_mutated`; `tests/test_promotion.py::test_promoted_tag_is_kept_below_the_mcut_cutoff_and_does_not_move_it`
- [x] ensemble: arithmetic mean per tag over the active models that contain the tag (D-017); single model = its own probs — evidence: `tests/test_ensemble.py::test_arithmetic_mean_per_tag_over_the_models_that_contain_it`, `::test_single_model_reduces_to_its_own_probabilities`, `::test_per_model_threshold_rule_any_model_clears_its_own_threshold`
- [x] promotion: `s = p(1+c)`, cap at 0.9 with the exponential tail; monotone, continuous at the knee, never ≥ 1.0; `c=0` no-op; `c=1` doubles below the knee — evidence: `tests/test_promotion.py::test_c1_doubles_below_the_knee`, `::test_knee_is_continuous_with_matching_slope`, `::test_above_the_knee_follows_the_exponential_tail`, `::test_asymptote_never_reaches_one`, `::test_monotone_in_score_and_coefficient`, `::test_c0_is_a_noop_everywhere`
- [x] promotion is applied once per tag per image, after the ensemble average and before the comparison; a promoted tag is kept below threshold and flagged — evidence: `tests/test_promotion.py::test_applied_once_per_tag_after_the_ensemble_average`, `::test_promoted_tag_is_kept_below_threshold_and_flagged`, `::test_promoted_tag_is_kept_below_the_mcut_cutoff_and_does_not_move_it`
- [x] a positive entry not in any loaded vocabulary is rejected with a warning — evidence: `tests/test_pipeline.py::test_positive_validation_accepts_vocabulary_spellings_and_rejects_unknown`, `::test_validate_positives_then_run_pipeline`
- [x] negative substrings: case-insensitive substring, dropped; skipped for `immune_negatives` — evidence: `tests/test_pipeline.py::test_negative_substrings_are_case_insensitive_and_substring`, `::test_filter_negatives_direct`, `::test_immune_negatives_skips_the_negative_filter`
- [x] immunity: nearest ancestor-or-self resolution; `immune_positives` disables promotion for the image — evidence: `tests/test_immunity.py::test_folder_inheritance`, `::test_child_overrides_its_folder`, `::test_nearest_ancestor_wins_for_each_flag_independently`, `::test_run_pipeline_uses_the_resolved_flags`; `tests/test_promotion.py::test_immune_positives_skips_promotion`
- [x] category toggles drop disabled categories; order general → quality → character → copyright → rating → meta → model → extras; descending score within a bin; capped to max tags (10–300, default 75) — evidence: `tests/test_order.py` (all 9 tests); `tests/test_pipeline.py::test_pipeline_ordering_and_category_filter_in_run_pipeline`
- [x] `scripts/pipeline_check.py` on `reports/outputs/*.npy` reproduces the recorded top-50 for every model (no weights needed) — evidence: output in `tracking.md` (17/17 models, 102/102 fixtures, max |Δ| 5.0e-7, exit 0)

## Artifacts
`core/pipeline.py`, `scripts/pipeline_check.py`, tests.

## Gotchas
- The ensemble × per-model threshold rule is D-017 (approved 2026-12-26).
- The category order is D-016 (approved 2026-12-26).
- Max tag count is applied after category filtering and the negative filter.
- MCut's cutoff is computed before promotion; promotion only lifts a tag relative to it.
- A promoted tag beats a negative entry: that collision is resolved in the list editor (D-002), not per image.
- The merged tag's category follows D-033 (accepted 2026-12-27): the first active model in ascending slug order whose vocabulary contains the tag (the 17 vocabularies disagree for 4,470 shared tags).
