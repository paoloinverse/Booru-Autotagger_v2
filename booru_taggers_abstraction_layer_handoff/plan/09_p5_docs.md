# 09 — P5: documentation deliverables

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 05–08 (all spec cards exist or are blocked).

## Steps
1. Write `scripts/make_reports.py`: reads `models.yaml` + `reports/specs/*.json` -> generates `docs/model_matrix.md` and `docs/model_cards/<slug>.md` (single source of truth = JSON; never hand-edit generated docs).
2. `docs/model_matrix.md` columns: slug | repo | final group | license | gated | size GB | weights file | loader (framework + arch) | preprocess (mode/size/channel/scale) | input layout | output (sigmoid? n_classes) | tag metadata (file/n) | embeddings dim | CPU s/img | ONNX/torch parity | notes.
3. `docs/model_cards/<slug>.md` template: requirements (files, pip, custom code) · minimal run snippet · preprocessing spec · output semantics (what it returns) · observed top-10 per fixture · gotchas / open questions.
4. `docs/abstraction_layer_findings.md`:
   - final grouping (A/B/C) with corrections vs the guide (cl-tagger-v2 -> B; pixai pipeline; thresholds.csv; categories.json; extra artifacts)
   - capability matrix per model (embeddings? batching? thresholds? ratings?)
   - interface proposal derived from measurements: `TaggerBackend`, `Preprocessor`, `TagDecoder`, `LayoutAdapter`, `EmbeddingCapability`; per-model adapter assignment
   - what the guide got right/wrong.
5. `docs/test_log.md`: chronological anomalies (if not already maintained).
6. Keep `docs/environment.md` updated (versions actually used).

## Acceptance
- [ ] matrix has 17 rows
- [ ] 17 model cards (blocked ones say so)
- [ ] abstraction findings doc lists every adapter decision + every deviation from the guide
- [ ] STATUS: 09 DONE appended + §6 table flipped
