# 07 — Inference core: thresholds, MCut, ensemble, promotion, filters, ordering

**Status:** TODO · **Depends on:** 02, 06 · **Blocks:** 09, 11, 12, 16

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
- [ ] threshold resolution: per-tag layer → user value → per-category artifact → operating point → 0.5 (D-030) — evidence: `tests/test_thresholds.py`
- [ ] a user value overrides the artifact default; clearing it restores the artifact value — evidence: test
- [ ] MCut: filter ≥ 0.05, descending, midpoint of the largest adjacent gap; edge cases (<2 values, all equal) defined — evidence: `tests/test_mcut.py`
- [ ] MCut is computed on the un-promoted scores and overrides the per-model comparison for the image; the per-model values are untouched — evidence: test
- [ ] ensemble: arithmetic mean per tag over the active models that contain the tag (D-017); single model = its own probs — evidence: `tests/test_ensemble.py`
- [ ] promotion: `s = p(1+c)`, cap at 0.9 with the exponential tail; monotone, continuous at the knee, never ≥ 1.0; `c=0` no-op; `c=1` doubles below the knee — evidence: `tests/test_promotion.py`
- [ ] promotion is applied once per tag per image, after the ensemble average and before the comparison; a promoted tag is kept below threshold and flagged — evidence: test
- [ ] a positive entry not in any loaded vocabulary is rejected with a warning — evidence: test
- [ ] negative substrings: case-insensitive substring, dropped; skipped for `immune_negatives` — evidence: test
- [ ] immunity: nearest ancestor-or-self resolution; `immune_positives` disables promotion for the image — evidence: test
- [ ] category toggles drop disabled categories; order general → quality → character → copyright → rating → meta → model → extras; descending score within a bin; capped to max tags (10–300, default 75) — evidence: `tests/test_order.py`
- [ ] `scripts/pipeline_check.py` on `reports/outputs/*.npy` reproduces the recorded top-50 for every model (no weights needed) — evidence: output in `tracking.md`

## Artifacts
`core/pipeline.py`, `scripts/pipeline_check.py`, tests.

## Gotchas
- The ensemble × per-model threshold rule is D-017 (approved 2026-12-26).
- The category order is D-016 (approved 2026-12-26).
- Max tag count is applied after category filtering and the negative filter.
- MCut's cutoff is computed before promotion; promotion only lifts a tag relative to it.
- A promoted tag beats a negative entry: that collision is resolved in the list editor (D-002), not per image.
