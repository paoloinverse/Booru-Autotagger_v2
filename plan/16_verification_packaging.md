# 16 — Verification and packaging

**Status:** TODO · **Depends on:** all subplans · **Blocks:** —

## Goal
Prove the build against the handoff's recorded outputs and ship it as an installable package.

## Inputs
- `reports/outputs/<slug>.json` + `.npy` (17 models × 6 fixtures), `fixtures/fixtures.json`, `reports/batching_check.json`
- D-024 (tolerance), D-026 (packaging)
- `SPEC.md` §1.2 *Exports*, *MCP HTTP server*

## Steps
1. `tests/test_parity.py` — per model: run the 6 fixtures through the app pipeline; compare the top-50 set and the probability matrix.
2. Batching parity (batch 2 vs two singles) within the recorded values.
3. End-to-end: batch run → captions, embeddings, raw; MCP request → the same caption; config round-trip.
4. Clean-venv install, `booru-tagger --version`, offscreen start.
5. `README.md` (how to run, how to download models, the no-auth warning).

## Checklist
- [ ] `tests/test_parity.py` passes for every model whose weights are present: top-50 tag set identical, `max |Δp| ≤ 1e-4` (D-024) — evidence: pytest output
- [ ] batching parity within the recorded values (ONNX 0.0, cl-tagger-v2 1.9e-6, torch ≤ 1.8e-5) — evidence: test
- [ ] an end-to-end batch run on the 6 fixtures produces captions, embeddings JSON and raw npz that validate against the schemas — evidence: test
- [ ] an MCP request returns the same `tags_csv` as the batch caption — evidence: test
- [ ] a config save → load round-trip through the UI path — evidence: test
- [ ] `pip install .` in a clean venv, `booru-tagger --version`, offscreen start — evidence: command output
- [ ] `cd booru_taggers_abstraction_layer_handoff && python scripts/make_reports.py --check` still prints `OK` (handoff untouched) — evidence: command output
- [ ] the acceptance run is recorded in `tracking.md`; all subplan boxes are ticked; the `PLAN.md` table is all DONE — evidence: `tracking.md`

## Artifacts
`tests/test_parity.py`, `tests/test_e2e.py`, `README.md`

## Gotchas
- The parity run needs all 17 models (~65 GB); if the disk cannot hold them, run in groups and record which models were verified.
- The recorded outputs were produced with the handoff's exact preprocessing — any drift shows up as `max |Δp|` above 1e-4.
- Do not modify the handoff to make a test pass.
