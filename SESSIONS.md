# SESSIONS.md — one entry per chat session

Short entries: date · goal · what was asked · what was done · files touched · open questions · first step for the next session. Newest at the bottom.

---

## Session 1 — 2026-12-25 — phase 2 opens: specification → build plan (documents only)

**Goal.** Turn `classifier_specifications_proposal.md` into the standard build-phase document set (`SPEC.md`, `DESIGN.md`, `PLAN.md` + `plan/NN_*.md`, `DECISION_LOG.md`, `LEARNINGS.md`, `SESSIONS.md`), with no application code, and stop for the user's review.

**What was asked.** Read the spec, the phase-1 log tail, the handoff README/findings/model matrix/environment and the old requirement notes; create the set in order (SPEC → DECISION_LOG → LEARNINGS → DESIGN → PLAN + subplans → SESSIONS), appending to `tracking.md`; decompose the build so that every §1.1 capability and every §1.2 component lands in at least one subplan; bake in the reality checks (no GPU, no weights, onnxruntime/PySide6 missing, the recorded outputs are the regression baseline, the handoff is read-only); raise ambiguities instead of choosing silently.

**What was done.**
- Promoted the spec: `SPEC.md` (status block added; body verbatim) and archived the original at `old/classifier_specifications_proposal.md` (D-011).
- `DECISION_LOG.md`: D-001…D-010 seeded from Appendix B, D-011…D-030 added from this session (5 `proposed`: D-016 category order, D-017 ensemble × threshold, D-018 MCP framing, D-020 raw-file naming, D-028 custom model).
- `LEARNINGS.md`: 29 dated bullets — per-model sigmoid policy, alpha dropped by 2 models, rating-index layouts, external-data ONNX, threshold sources, batching 17/17, CPU cost spread 6.18–154.67 s/img, the 4 Appendix-A contradictions, plus the process facts.
- `DESIGN.md`: module map, the five abstraction-layer parts, the inference pipeline, `InferenceEngine` / `TaggerWorker`, devices, model library, config schema, file formats, MCP server, GUI models/views, error handling, testing.
- `PLAN.md` + `plan/01…16_*.md`: 16 subplans (01 skeleton · 02 spec registry · 03 model library · 04 downloads · 05 preprocess/backends · 06 decoders/embeddings · 07 inference core · 08 hardware · 09 engine/worker · 10 config · 11 exports · 12 MCP · 13 GUI shell/tree · 14 GUI tag view/undo · 15 GUI panels · 16 verification), each with a `## Checklist`, plus the master checklist, the status table (all TODO) and the §1.1 / §1.2 coverage matrix.
- `tracking.md`: start and end entries.

**Files touched.** `SPEC.md` (new), `old/classifier_specifications_proposal.md` (moved), `DECISION_LOG.md`, `LEARNINGS.md`, `DESIGN.md`, `PLAN.md`, `plan/*.md` (16), `SESSIONS.md`, `tracking.md` (appended). Nothing in `booru_taggers_abstraction_layer_handoff/` was touched.

**Open questions raised (all resolved 2026-12-26 — see the follow-up).**
- Q-01 / D-017 — how a per-model threshold combines with the ensemble mean when several models are loaded → **approved**.
- Q-02 / D-028 — what an `unknown` model folder becomes ("custom model") → **approved**.
- Q-03 / D-018 — MCP transport framing: JSON-RPC 2.0 (MCP Streamable HTTP) vs the plain JSON of the spec's example → **approved** (both, one handler).
- Q-04 / D-016 — the category order after *Characters* → **approved** (Copyright/Series → Content Ratings → Meta → Model Specs → extras).
- Q-05 / D-020 — raw `.npz` file name and keys → **approved**.
- D-030 (per-tag layer above a user-set category value) → **confirmed as written**.
- Count drift: the prompt says §1.2 = 10 sub-sections / 39 bullets; the file has 11 / 48 (the matrix uses the file).

**Follow-up (2026-12-26, same chat).** The user approved all five `proposed` decisions (D-016, D-017, D-018, D-020, D-028) and confirmed D-030 as written — the `best_threshold` layer stays above a user-set category value (its effect will be judged during the user's own testing). Documentation updated: `DECISION_LOG.md` (statuses → accepted, D-030 confirmation), `PLAN.md` §6 (resolved questions), `DESIGN.md` and the subplans (dropped the *proposed* markers), `LEARNINGS.md` (ambiguities resolved; two token files + the new repo recorded), `plan/01_project_skeleton.md` (git + `.gitignore` + `tests/test_no_secrets.py` steps and checklist items). The phase-2 prompt was archived to `old/NEXT_CHAT_PROMPT_phase2.md` and the next-chat prompt written to `NEXT_CHAT_PROMPT.md`. **No code written; the next session has not started.**

**First step for the next session.** Start subplan 01 (`plan/01_project_skeleton.md`) — package skeleton, install PySide6 + onnxruntime, `scripts/check_env.py`, pytest harness, `git init` + first push to `paoloinverse/Booru-Autotagger_v2` (see `NEXT_CHAT_PROMPT.md`). Do not start 04 (`--all`, 65.4 GB) without checking disk and the gated token.
