<!-- Paste everything below the line into the next chat. -->

---

# Booru Dataset Tagger — phase 2: from specification to build plan

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) is finished and archived. **This chat opens phase 2: turn the specification into an executable build plan.** Do not write application code in this chat — the deliverable is the plan document set described below, for the user to review.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `classifier_specifications_proposal.md` | the merged specification. §1.1 user capabilities (5 groups, 19 bullets), §1.2 technical implementation (10 sub-sections, 39 bullets), Appendix A (superseded legacy preprocessing, kept for reference), Appendix B (10 confirmed design decisions). **Source of truth for behaviour.** |
| `booru_taggers_abstraction_layer_handoff/` | measured documentation for the 17 models: `README.md`, `docs/abstraction_layer_findings.md` (design + interface proposal), `docs/model_matrix.md`, `docs/model_cards/<slug>.md` ×17, `reports/specs/*.json` (machine-readable spec cards), `reports/outputs/<slug>.json` + `.npy` (recorded results on 6 fixtures), `reports/cpu_profile.json`, `reports/batching_check.json`, `models.yaml`, `scripts/`, `examples/`. **Source of truth for everything model-specific. No weights are included** (~65 GB to download). |
| `old/` | phase-1 archive: `old/tracking.md` (phase-1 work log), `old/classifier_additional_functions_and_skills.md` (original requirement notes), `old/_archive/` (pre-merge copy of the proposal + render preview). |
| `tracking.md` | the work log, reset for phase 2. Newest entries at the bottom; read the tail only. |
| `NEXT_CHAT_PROMPT.md` | this prompt. |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM · ~100 GB free disk · **no GPU** (`nvidia-smi` exists but there is no driver; `torch.cuda.is_available() == False`) · `onnxruntime` and `PySide6` are **not installed yet** · torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2 present · no model weights on disk.

## What this chat must produce

The standard document set for the build phase, in the workspace root — documents only, no code:

| file | role | how to use it |
|---|---|---|
| **SPEC.md** | what the application must do: capabilities, behaviours, formats, limits, numbers | Promote `classifier_specifications_proposal.md` to `SPEC.md` (copy it, move the original into `old/`). It is the living spec from now on: change it only together with a DECISION_LOG entry. Model-specific facts stay in the handoff — link, do not copy. |
| **PLAN.md** | the build plan: scope, milestones, ordered subplans, status | Master checklist of every deliverable (the *finished parts*) plus a status table — one row per subplan with state `TODO / WIP / DONE`. A subplan is `DONE` only when **every box in its own checklist is ticked** and the evidence (file, command output, test) is linked. Update the table whenever a subplan starts or ends. |
| **plan/NN_<name>.md** | one work package per subplan, separate files | Each subplan: goal, inputs, steps, **`## Checklist` with `- [ ]` items = the acceptance criteria for the finished part**, artifacts, gotchas, `Status:` line at the top. Tick boxes as the work lands; never tick without evidence. |
| **DESIGN.md** | how it is built: modules, interfaces, data flow, threading, file formats, persistence schema, error handling | Mirrors the code and is updated in the same session as the change. Start it now from §1.2 (the five abstraction-layer parts, `InferenceEngine`, `TaggerWorker`, the GUI models/views, the MCP server). |
| **LEARNINGS.md** | durable, reusable findings and gotchas — what would cost time to rediscover | One dated bullet per lesson, with a pointer to the evidence. Seed it from the handoff (per-model sigmoid policy, alpha dropped by 2 models, rating-index layouts, external-data ONNX, threshold sources, batching 17/17, CPU cost spread 6–155 s/img) and from the phase-1 contradictions in Appendix A. |
| **DECISION_LOG.md** | every non-obvious decision and its why | ADR style: `D-0NN`, date, decision, context, alternatives considered, consequences, status (`accepted` / `superseded`). **Seed rows 1–10 from Appendix B of the spec**, then append as new decisions come up. Never delete a superseded entry — mark it. |
| **SESSIONS.md** | one short entry per chat session | Date, goal, what was asked, what was done, files touched, open questions, first step for the next session. |
| **tracking.md** | fine-grained, append-only work log | `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` then `did / result / artifacts / next`. Newest at the bottom, read the tail only, never edit an old entry. Append at the start and end of every session. |

### The checklist rule

- Every subplan carries a `## Checklist` of `- [ ]` acceptance items — that list *is* the definition of the finished part.
- The tick is the claim, the linked evidence is the proof: no box is ticked without a file, command output or test behind it.
- `PLAN.md` mirrors the state in its status table: a `DONE` row must have a fully ticked subplan behind it, and a `WIP` row must say what is left.
- `PLAN.md` is the single master plan — `plan/` holds only the subplans (01…N), not a second master (the phase-1 handoff used `plan/00_master_plan.md`; do not repeat that pattern).

## Order of work in this chat

1. **Read first:** `classifier_specifications_proposal.md`, the tail of `old/tracking.md`, `booru_taggers_abstraction_layer_handoff/README.md`, `docs/abstraction_layer_findings.md`, `docs/model_matrix.md`, `docs/environment.md`, `old/classifier_additional_functions_and_skills.md`.
2. **Create the set in this order:** SPEC.md → DECISION_LOG.md (seed 10 rows) → LEARNINGS.md (seed) → DESIGN.md → PLAN.md + `plan/NN_*.md` → SESSIONS.md. Append to `tracking.md` as you go.
3. **Decompose the build and get the checklists right** — that is the part the user reviews. Every capability in §1.1 and every component in §1.2 must land in at least one subplan.
4. **Stop and ask for review.** No implementation until the user says so.

## Already settled — do not re-open

- **PySide6 / Qt 6** desktop GUI, no HTML/CSS/JS shell (rationale: §1.2 *GUI*).
- **MCP has no authentication** — no OAuth/OAuth2; a warning on network exposure, operator's responsibility. Bind list: localhost, the localnet address of each physical interface, `0.0.0.0` / `::`; one port each; loopback only by default.
- **Positive promotion:** knee 0.9, asymptote 1.0, never reaches 1.0; `c = 1` doubles the score; a promoted tag beats a negative entry and removes it from the list.
- **Lists are global;** per-file/folder immunity is two checkboxes inherited downwards; no per-node lists.
- **Thresholds:** per model and per category; the model's own artifacts first (per-category → else one operating point → per-tag layer optional), else the value acts in post-processing.
- **Undo pins only the edited tag;** tags are elements of the list, not substrings of the comma-separated text.
- **Exports:** captions `.txt`, embeddings `.json` (one per image), raw scores `.npz` (off by default).
- Full list: Appendix B of the spec and `DECISION_LOG.md`.

## What the plan has to cover

A starting decomposition — adjust as you see fit, but nothing in §1.1 / §1.2 may be left without a home:

1. **skeleton** — project layout, dependencies (PySide6, onnxruntime, torch/timm/transformers), entry point, settings.
2. **abstraction-layer adapter** — `TaggerBackend`, `Preprocessor`, `LayoutAdapter`, `TagDecoder`, `EmbeddingCapability` over the 17 measured models (groups A/B/C).
3. **inference core** — sigmoid policy, per-category thresholds, MCut, ensemble averaging, positive promotion, negative filter, category bins, max tag count.
4. **model library** — storage directory, smart inspection/validation, gated downloads, HF-cache layout.
5. **hardware** — device detection, placement, RAM/VRAM budgets, experimental AMD, batch size, concurrent/serial scheduling.
6. **GUI** — dataset tree + multi-select + immunity checkboxes, per-image tag view + undo/redo pinning, threshold controls, preview.
7. **exports** — captions, embeddings JSON, raw `.npz`.
8. **MCP server** — request/response schema, bind list, concurrency, exports in MCP mode.
9. **configuration persistence** — one versioned `.json`, validation on load.
10. **verification** — the 6 handoff fixtures, parity against `reports/outputs/`, packaging.

## Reality checks to bake into the plan

- **No GPU here.** GPU paths cannot be tested in this sandbox — plan them behind the device abstraction and mark them *untested here*.
- **No weights.** The 17 repos (~65 GB) are not on disk; the plan needs a download subplan (7 repos are gated; token via `HF_token.txt` / `HF_TOKEN`, never logged).
- `onnxruntime` and `PySide6` are not installed yet.
- The handoff's recorded outputs (`reports/outputs/<slug>.json` + `.npy`, 6 fixtures) are the regression baseline: a correct reimplementation reproduces the top-50 tags and the probabilities.
- `booru_taggers_abstraction_layer_handoff/` is read-only evidence — its docs are generated (`scripts/make_reports.py --check`); do not edit them.
- If the spec and the handoff disagree, or something is ambiguous, raise it and record a DECISION_LOG entry instead of choosing silently.

## Definition of done for this chat

- `SPEC.md`, `DESIGN.md`, `PLAN.md`, `plan/NN_*.md`, `DECISION_LOG.md`, `LEARNINGS.md`, `SESSIONS.md` exist and are consistent with each other;
- every §1.1 capability and §1.2 component maps to at least one subplan;
- every subplan carries an acceptance checklist with `- [ ]` items, and PLAN.md carries the master checklist and status table;
- `tracking.md` has the session entries;
- the user has been asked to review, and no code has been written.
