# 06 — Abstraction layer: decoders, thresholds, embeddings, adapter registry

**Status:** TODO · **Depends on:** 02, 05 · **Blocks:** 07, 11, 16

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
- [ ] the five decoders cover all 17 models and return `n_tags` names + canonical category ids + rating indices — evidence: `tests/test_decoders.py`
- [ ] sigmoid policy: WD v3 ×5 and danbooru `model_prob.onnx` are `probs` (no second sigmoid); the other 11 are `logits` → sigmoid — evidence: test with a known logit vector
- [ ] rating indices come from the metadata: 0–3 / 20–23 / 30873–30876 / scattered / none — evidence: test
- [ ] threshold artifacts parsed: animetimm per-category + per-tag; pixai per-category; danbooru 0.38/0.73; camie 0.4918/0.6143; cl-tagger-v2 `best_thr` — evidence: test
- [ ] `thresholds.resolve()` implements the D-030 chain (per-tag layer → user value → per-category → operating point → 0.5) — evidence: test covers all five levels
- [ ] cl-tagger-v2's calibration table is parsed and exposed but not applied (D-029) — evidence: test
- [ ] embeddings: 13/17 have a capability; the 4 ONNX-only Group B models report *no embeddings* — evidence: test
- [ ] `adapters.py` matches findings §4 row for row for all 17 models — evidence: `tests/test_adapters.py`
- [ ] `scripts/capability_check.py` output matches `docs/model_matrix.md` — evidence: output in `tracking.md`

## Artifacts
`core/decoders.py`, `core/thresholds.py`, `core/embeddings.py`, `core/adapters.py`, `scripts/capability_check.py`, tests.

## Gotchas
- n_tags mismatches are `invalid` models, not crashes.
- camie's main output is `refined_predictions` (outputs[1]).
- danbooru `model_prob.onnx` = probs, `model.onnx` = logits; the spec card names `model_prob.onnx` as primary.
- WD v3 embeddings load torch lazily — do not load it for inference.
- cl-tagger-v2's `model_tag_metrics.npz` `tag_names` must match the vocabulary order.
