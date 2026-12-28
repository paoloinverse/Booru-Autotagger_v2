# PLAN.md — Booru Dataset Tagger build plan

**Status:** phase 2 written 2026-12-25 (documents only, no code); the five open decisions were approved by the user on 2026-12-26. **10 `DONE`; 6 subplans `TODO` — next up: 11.**

This is the single master plan. `plan/NN_<name>.md` holds one work package per subplan — there is no second master (D-012).

- *What* the application must do: `SPEC.md`.
- *How* it is built: `DESIGN.md`.
- *Why* a choice was made: `DECISION_LOG.md`.
- *What was learned*: `LEARNINGS.md`.
- *What happened*: `tracking.md` (append-only, read the tail) and `SESSIONS.md` (one entry per chat).

## 0. How to use this plan

1. Pick the next `TODO` subplan whose dependencies are `DONE` (see §3). Read `PLAN.md`, `plan/NN_*.md`, the `DESIGN.md` sections it names, and the tail of `tracking.md`.
2. Execute the steps. Append to `tracking.md` at the start and the end of the session.
3. **The checklist rule:** the `## Checklist` of a subplan *is* the definition of the finished part. Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. Never tick without evidence.
4. A subplan is `DONE` only when **every** box in its own checklist is ticked and the evidence is linked. Update this file's status table in the same session, and the `Status:` line at the top of the subplan.
5. `WIP` must say what is left (in the status table's *note* column).
6. If the spec and the handoff disagree, or something is ambiguous: stop, add a `DECISION_LOG.md` entry (`proposed` if it needs the user), and raise it — do not choose silently.

## 0.1 Scope

**In scope:** the desktop application of `SPEC.md` — 17 models, ensemble, thresholds/MCut, promotion/negatives/immunity, dataset tree + per-image tag view, batch and MCP execution, exports, config persistence.

**Out of scope (settled):** HTML/CSS/JS shell (PySide6 only); MCP authentication (none, D-010); per-node tag lists (global lists + immunity only, D-001); an OS installer / PyInstaller bundle (pip wheel only, D-026); model training or conversion (the 17 repos are used as measured); GPU timings (no GPU here, D-025).

## 1. Definition of done (whole build)

- [ ] 16/16 subplans `DONE` with every checklist box ticked and evidenced
- [ ] `tests/test_parity.py` passes for every model whose weights are present (top-50 identical, `max |Δp| ≤ 1e-4`, D-024)
- [ ] end-to-end: dataset → captions, embeddings JSON, raw `.npz`; MCP request returns the same caption
- [ ] `pip install .` in a clean venv → `booru-tagger --version`, offscreen start
- [ ] `booru_taggers_abstraction_layer_handoff/` unmodified (`make_reports.py --check` prints `OK`)
- [ ] `DESIGN.md` mirrors the code; `DECISION_LOG.md` has no `proposed` entry left unresolved

## 2. Master checklist — deliverables

### Phase 2 documents (this chat)

- [x] `SPEC.md` — the living specification, promoted from `classifier_specifications_proposal.md` (original in `old/`), status block added
- [x] `DECISION_LOG.md` — D-001…D-010 seeded from `SPEC.md` Appendix B, D-011…D-030 from the planning session; the 5 `proposed` entries were approved by the user on 2026-12-26
- [x] `LEARNINGS.md` — seeded from the handoff measurements and the Appendix-A contradictions
- [x] `DESIGN.md` — modules, interfaces, data flow, threading, formats, persistence schema, error handling
- [x] `PLAN.md` — this file: master checklist, status table, coverage matrix, milestones
- [x] `plan/01…16_*.md` — 16 work packages, each with a `## Checklist` of acceptance items
- [x] `SESSIONS.md` — session 1 entry
- [x] `tracking.md` — start and end entries for this session

### Build deliverables — one line per subplan (the finished parts)

**M1 — foundation**
- [x] `plan/01_project_skeleton.md` — installable package, deps, entry point, logging, pytest harness — evidence: `plan/01_project_skeleton.md` checklist; commit `c38eacc` pushed to `main`
- [x] `plan/02_model_spec_registry.md` — 17 bundled spec cards → typed registry, canonical categories, placement rule — evidence: `plan/02_model_spec_registry.md` checklist; `pytest` 44 passed; commit `a2a64c1`

**M2 — models**
- [x] `plan/03_model_library.md` — storage dir, smart inspection, validation states, HF cache layout — evidence: `plan/03_model_library.md` checklist (all boxes); `core/model_store.py`; `tests/test_model_store.py`; pytest 106 passed
- [x] `plan/04_model_downloads.md` — gated / resumable / verified downloads, token never logged — evidence: `plan/04_model_downloads.md` checklist (all boxes); `pytest` 154 passed; `--all` 17/17 `ok`, 65,431,954,576 bytes; commit `subplan 04: model downloads`
- [x] `plan/05_abstraction_preprocess_backends.md` — 7 preprocessing recipes, layout adapter, 3 backends — evidence: `plan/05_abstraction_preprocess_backends.md` checklist (all 11 boxes); `pytest` 278 passed + 6 weight tests (`BDT_WEIGHT_TESTS=1`) passed; `scripts/load_check.py --all` 17/17 loaded; commit `subplan 05: abstraction layer`
- [x] `plan/06_abstraction_decoders_embeddings.md` — 5 decoders, sigmoid policy, threshold artifacts, embeddings, adapter registry — evidence: `plan/06_abstraction_decoders_embeddings.md` checklist (all 9 boxes); `core/{decoders,thresholds,embeddings,adapters}.py`; `scripts/capability_check.py` 17/17; `pytest` 364 passed + 9 weight tests (`BDT_WEIGHT_TESTS=1 pytest tests/test_embeddings.py` → 13 passed); commit `subplan 06: abstraction layer — decoders, thresholds, embeddings, adapters`

**M3 — core**
- [x] `plan/07_inference_core.md` — thresholds, MCut, ensemble, promotion, negatives, immunity, categories, ordering, max count — evidence: `plan/07_inference_core.md` checklist (all 12 boxes); `core/pipeline.py`, `scripts/pipeline_check.py`; `tests/test_{mcut,ensemble,promotion,order,pipeline,immunity,thresholds}.py`; `pytest` 441 passed + 9 weight tests; `pipeline_check.py` 17/17 models × 6 fixtures; commit `subplan 07: inference core`
- [x] `plan/08_hardware_devices.md` — detection, placement, budgets, batch size, scheduling, experimental AMD — evidence: `plan/08_hardware_devices.md` checklist (all 9 boxes); `core/devices.py`, `scripts/device_check.py`; `tests/test_devices.py` (43 tests) + `device` pass-through tests in `tests/{test_factory,test_backends,test_adapters}.py`; `pytest` 488 passed (+9 skipped); `device_check.py` → 12 logical / 6 physical cores, 93.9 GB RAM, no GPU, ORT `AzureExecutionProvider, CPUExecutionProvider`; commit `subplan 08: hardware — device probe, placement, budgets, batching, scheduling`
- [x] `plan/09_engine_worker.md` — `InferenceEngine`, `TaggerWorker`, cancellation, progress, device locks — evidence: `plan/09_engine_worker.md` checklist (all 8 boxes); `core/{engine,worker}.py`; `tests/{test_engine,test_worker}.py` (47 tests) + `tests/engine_helpers.py`; `pytest` 542 passed (+9 skipped); commit `subplan 09: engine and worker`
- [x] `plan/10_configuration.md` — one versioned JSON, validation on load, immunity storage, negatives `.txt` — evidence: `plan/10_configuration.md` checklist (all 10 boxes); `core/config.py`, `tests/test_config.py` (109 tests); `pytest` 651 passed (+9 skipped); commit `subplan 10: configuration — versioned JSON config, validation, immunity map, negatives .txt`

**M4 — surfaces**
- [ ] `plan/11_exports.md` — captions `.txt`, embeddings `.json`, raw `.npz`
- [ ] `plan/12_mcp_server.md` — bind list, request/response schema, concurrency, exports in MCP mode

**M5 — GUI**
- [ ] `plan/13_gui_shell_dataset_tree.md` — main window, lazy dataset tree, multi-select, immunity checkboxes, preview
- [ ] `plan/14_gui_tag_view_undo.md` — per-image tag view, undo/redo, pinning, CSV-as-view
- [ ] `plan/15_gui_controls_panels.md` — thresholds, categories, positives/negatives, models, devices, run, MCP panels

**M6 — verification**
- [ ] `plan/16_verification_packaging.md` — 6-fixture parity, end-to-end, clean install

## 3. Status table

| # | subplan | state | depends on | note / evidence |
|---|---|---|---|---|
| 01 | [Project skeleton](plan/01_project_skeleton.md) | DONE | — | evidence: `plan/01_project_skeleton.md` checklist (all boxes); pytest 23 passed; commit `c38eacc` pushed to `main` |
| 02 | [Model spec registry](plan/02_model_spec_registry.md) | DONE | 01 | evidence: `plan/02_model_spec_registry.md` checklist (all boxes); `sync_model_specs.py --check` OK; pytest 44 passed; commit `a2a64c1` |
| 03 | [Model library](plan/03_model_library.md) | DONE | 01, 02 | evidence: `plan/03_model_library.md` checklist (all boxes); `sync_model_specs.py --check` OK (22 files); pytest 106 passed; commit `5ddbd16` pushed to `main` |
| 04 | [Model downloads](plan/04_model_downloads.md) | DONE | 01, 02, 03 | evidence: `plan/04_model_downloads.md` checklist (all boxes); `core/download.py`, `scripts/download_models.py`, `tests/test_token.py`, `tests/test_download_verify.py`; `--all` 17/17 `ok` (65,431,954,576 bytes); pytest 154 passed |
| 05 | [Abstraction: preprocess, layout, backends](plan/05_abstraction_preprocess_backends.md) | DONE | 01, 02 (04 for acceptance) | evidence: `plan/05_abstraction_preprocess_backends.md` checklist (all 11 boxes); `core/interfaces.py`, `core/preprocess.py`, `core/layout.py`, `core/backends/*`, `scripts/load_check.py`; `tests/test_{interfaces,preprocess,layout,backends,factory}.py`; `pytest` 278 passed (+6 weight tests with `BDT_WEIGHT_TESTS=1`); `load_check.py --all` 17/17 |
| 06 | [Abstraction: decoders, thresholds, embeddings](plan/06_abstraction_decoders_embeddings.md) | DONE | 02, 05 | evidence: `plan/06_abstraction_decoders_embeddings.md` checklist (all 9 boxes); `core/{decoders,thresholds,embeddings,adapters}.py`, `scripts/capability_check.py`; `tests/test_{decoders,thresholds,embeddings,adapters}.py` + `tests/synth_metadata.py`; `capability_check.py` 17/17; `pytest` 364 passed (+9 weight tests) |
| 07 | [Inference core](plan/07_inference_core.md) | DONE | 02, 06 | evidence: `plan/07_inference_core.md` checklist (all 12 boxes); `core/pipeline.py`, `scripts/pipeline_check.py`; `tests/test_{mcut,ensemble,promotion,order,pipeline,immunity,thresholds}.py`; `pipeline_check.py` 17/17 models, 102/102 fixtures; `pytest` 441 passed (+9 weight tests); D-033 accepted (merged-tag category rule) |
| 08 | [Hardware: devices, placement, batching](plan/08_hardware_devices.md) | DONE | 02 | evidence: `plan/08_hardware_devices.md` checklist (all 9 boxes); `core/devices.py`, `scripts/device_check.py`; `tests/test_devices.py` (50 tests) + `device` pass-through tests in `tests/{test_factory,test_backends,test_adapters}.py`; `pytest` 495 passed (+9 skipped); `device_check.py` → 12 logical / 6 physical cores, 93.9 GB RAM, no GPU, ORT `AzureExecutionProvider, CPUExecutionProvider`; GPU paths marked untested here (D-025), manual GPU check in `DESIGN.md` §6; D-034 accepted (the `either` placement list shape); CPU-thread default approved (physical cores) |
| 09 | [InferenceEngine + TaggerWorker](plan/09_engine_worker.md) | DONE | 05, 06, 07, 08 | evidence: `plan/09_engine_worker.md` checklist (all 8 boxes); `core/engine.py` (`LoadedModel`, `ResultStore`, `InferenceEngine`), `core/worker.py` (`TaggerWorker`); `tests/test_engine.py` (41 tests), `tests/test_worker.py` (6 tests), `tests/engine_helpers.py`; `pytest` 542 passed (+9 skipped); no weights loaded; no Qt in `core/engine.py` (subprocess import guard) |
| 10 | [Configuration persistence](plan/10_configuration.md) | DONE | 02, 07, 08 | evidence: `plan/10_configuration.md` checklist (all 10 boxes); `core/config.py` (`AppConfig` + 5 section dataclasses, `load`/`save`, `ValidationIssue`, `ConfigVersionError`/`ConfigReadError`, `device_list` with injectable probe, `compact_immunity`, `load_negatives`/`save_negatives`, `last_config_path`/`set_last_config_path` with lazy `QSettings`), `tests/test_config.py` (109 tests); `pytest` 651 passed (+9 skipped); no weights, no Qt at `core.config` import (subprocess guard) |
| 11 | [Exports](plan/11_exports.md) | TODO | 06, 07, 09 | |
| 12 | [MCP server](plan/12_mcp_server.md) | TODO | 09, 10, 11 | |
| 13 | [GUI: shell, dataset tree](plan/13_gui_shell_dataset_tree.md) | TODO | 09, 10 | |
| 14 | [GUI: tag view, undo](plan/14_gui_tag_view_undo.md) | TODO | 09, 13 | |
| 15 | [GUI: controls and panels](plan/15_gui_controls_panels.md) | TODO | 03, 04, 07, 08, 10, 12, 13, 14 | |
| 16 | [Verification and packaging](plan/16_verification_packaging.md) | TODO | all | |

States: `TODO` · `WIP` (must say what is left in *note*) · `DONE` (every box ticked, evidence linked).

## 4. Coverage matrix — every `SPEC.md` item has a home

### §1.1 — user capabilities (5 groups, 19 bullets)

| # | capability | subplans |
|---|---|---|
| 1 | Multi-Model Ensemble Autotagging | 07, 09 |
| 2 | Built-In & Custom Model Support with Explicit Preprocessing Controls | 02, 05, 06, 15 |
| 3 | Local Model Storage with Smart Inspection | 03, 04, 15 |
| 4 | CPU / GPU Selection and Configuration | 08, 15 |
| 5 | Dataset Tree Navigation | 13 |
| 6 | Flexible Multi-Selection | 13 |
| 7 | Per-Image Tag Views with Undo/Redo | 14 |
| 8 | Safe Image Handling | 05 |
| 9 | Granular Thresholding & Refined Dynamic MCut | 07, 15 |
| 10 | Category Filtering & Tag Topology | 07, 15 |
| 11 | Negative Substring Filtering | 07, 15 |
| 12 | Positive Tag Promotion | 07, 15 |
| 13 | Per-Node List Immunity (file / folder) | 07, 10, 13 |
| 14 | Dual Execution Modes with Cancellation & Concurrency | 09, 12, 15 |
| 15 | Configurable Batch Inference | 08 |
| 16 | Multi-Model / Multi-Device Scheduling | 08, 09 |
| 17 | Embedding Export | 06, 11 |
| 18 | Raw Score Export (opt-in, off by default) | 11 |
| 19 | Complete Configuration Persistence | 10, 15 |

### §1.2 — technical implementation (11 sub-sections; see the note below)

| sub-section | subplans |
|---|---|
| Models: fetching, storage, inspection | 02, 03, 04 |
| Preprocessing and layout | 05 |
| Decoding, thresholds and MCut | 06, 07 |
| Positive tag promotion | 07 |
| List immunity (file / folder checkboxes) | 07, 10, 13 |
| GUI (PySide6 / Qt 6) | 13, 14, 15 |
| Devices, placement and batching | 08 |
| Exports | 11 |
| MCP HTTP server | 12 |
| Asynchronous batching & cancellation (`TaggerWorker`) | 09 |
| Configuration persistence | 10 |

**Count note (2026-12-25):** the phase-2 prompt says §1.2 has 10 sub-sections / 39 bullets; the file has **11 sub-sections / 48 top-level bullets** — *List immunity* and the two MCP decisions were added in phase-1 entries 02–04. The matrix follows the file's actual headings, so nothing is left without a home. §1.1 has 5 groups / 19 bullets as stated.

### Appendices

- Appendix A (legacy preprocessing, superseded) → not a build item; its four contradictions are recorded in `LEARNINGS.md` and guarded by subplan 05.
- Appendix B (10 confirmed decisions) → `DECISION_LOG.md` D-001…D-010.

## 5. Milestones and order

| milestone | subplans | exit criterion |
|---|---|---|
| M0 — plan | this document set | user review done 2026-12-26 — decisions approved, no open `proposed` entry |
| M1 — foundation | 01, 02 | `pytest` green; the 17 models are in the registry |
| M2 — models | 03, 04, 05, 06 | a model can be found, downloaded, loaded and decoded; weights available |
| M3 — core | 07, 08, 09, 10 | `InferenceEngine.predict` on the 6 fixtures; config round-trip |
| M4 — surfaces | 11, 12 | captions / embeddings / raw written; MCP answers a request |
| M5 — GUI | 13, 14, 15 | the app is usable end to end offscreen |
| M6 — verification | 16 | parity vs `reports/outputs/`, clean install |

**Next up:** 11 (Exports) — configuration persistence (10) is complete; the subplan 11 prompt is in `NEXT_CHAT_PROMPT.md` (to be written for the next chat).

## 6. Resolved questions (approved 2026-12-26)

**All five were approved by the user on 2026-12-26; the `DECISION_LOG.md` entries are `accepted`.**

| id | question | answer (approved) |
|---|---|---|
| Q-01 / D-017 | which threshold compares with the ensemble mean when several models are loaded? | each model applies its own threshold to its own probability; the reported score is the mean over the models that contain the tag |
| Q-02 / D-028 | what does an `unknown` model folder become as a "custom model"? | a user-registered model: backend family + preprocessing recipe + tag file + rating/category map, stored as `custom:<folder>` |
| Q-03 / D-018 | MCP transport framing | MCP Streamable HTTP (JSON-RPC 2.0, one tool `tag_image`) **and** a plain `POST /tag` with the spec's body |
| Q-04 / D-016 | order of the categories after *Characters* | General → Quality → Characters → Copyright/Series → Content Ratings → Meta → Model Specs → extras |
| Q-05 / D-020 | raw `.npz` file name and keys | `<stem>.raw.npz`, `scores_<slug>` / `tags_<slug>` |

Also confirmed 2026-12-26: the threshold precedence of D-030 stays as written — the `best_threshold` layer wins over a user-set category value (the user will judge its effect during testing). Also confirmed 2026-12-26 (raised during subplan 03): D-031 — ashen's family signature is `model.safetensors` + `selected_tags.csv`, an 8th signature alongside the 7 in SPEC §1.2.
