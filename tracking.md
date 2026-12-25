# Booru Dataset Tagger — project tracking

Append-only work log. **Newest entries at the bottom — read the tail, not the whole file.**
Entry format: `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` followed by `- did:`, `- result:`, `- artifacts:`, `- next:` lines.

**Phase 1 (specification, 2026-12-23 → 2026-12-24) is archived in `old/tracking.md`.** This file starts with phase 2 (build planning). The phase-2 opening prompt and the standard document set (SPEC.md, PLAN.md + `plan/NN_*.md`, DESIGN.md, LEARNINGS.md, DECISION_LOG.md, SESSIONS.md) are described in `NEXT_CHAT_PROMPT.md`.

## [2026-12-25 23:50 UTC] 00/handoff — phase 1 closed, phase 2 opened
- did: archived the phase-1 log to `old/tracking.md` and the merge artifacts to `old/_archive/`; reset this file for phase 2
- state at handoff: `classifier_specifications_proposal.md` (33.1 KB / 264 lines) — §1.1 capabilities (5 groups, 19 bullets), §1.2 implementation (10 sub-sections, 39 bullets), Appendix A (superseded legacy preprocessing), Appendix B (10 confirmed decisions); `booru_taggers_abstraction_layer_handoff/` holds the measured docs, spec cards and recorded outputs for the 17 models (no weights); `old/classifier_additional_functions_and_skills.md` = the original requirement notes
- environment: Python 3.13.12 · 12 cores · 93 GB RAM · ~100 GB free disk · **no GPU** (CPU-only) · torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2 present · `onnxruntime` and `PySide6` NOT installed · no model weights on disk
- next: first phase-2 session — SPEC.md, DECISION_LOG.md, LEARNINGS.md, DESIGN.md, PLAN.md + `plan/NN_*.md`, SESSIONS.md (see `NEXT_CHAT_PROMPT.md`)

## [2026-12-25 23:55 UTC] 01/start — phase 2 planning session: read sources, open the document set
- did: read `classifier_specifications_proposal.md` (264 lines; §1.1 = 5 groups / 19 bullets, §1.2 = 11 sub-sections / 48 top-level bullets, Appendix A, Appendix B), `old/tracking.md` tail, `booru_taggers_abstraction_layer_handoff/README.md`, `docs/abstraction_layer_findings.md`, `docs/model_matrix.md`, `docs/environment.md`, `old/classifier_additional_functions_and_skills.md`; spot-read spec cards (animetimm, cl-tagger-v2, pixai, camie, danbooru, cl-tagger, wd-vit-v3) and `models.yaml` / `download_manifest.json` / `cpu_profile.json` / `fixtures.json`
- note: the prompt says §1.2 has 10 sub-sections / 39 bullets; the file now has 11 sub-sections / 48 top-level bullets (list immunity + MCP bind/auth were added in phase-1 entries 02/03/04) — the coverage matrix uses the file's actual headings
- next: SPEC.md → DECISION_LOG.md → LEARNINGS.md → DESIGN.md → PLAN.md + plan/NN_*.md → SESSIONS.md

## [2026-12-26 00:20 UTC] 01/docs — document set written: SPEC, DECISION_LOG, LEARNINGS, DESIGN, PLAN + 16 subplans, SESSIONS
- did: promoted `SPEC.md` (status block added, body verbatim) and moved the proposal to `old/classifier_specifications_proposal.md`; wrote `DECISION_LOG.md` (D-001…D-010 seeded from Appendix B + D-011…D-030 from this session, 5 `proposed`), `LEARNINGS.md` (seeded from the handoff + Appendix A), `DESIGN.md` (modules, 5 abstraction parts, pipeline, engine/worker, devices, model library, config schema, formats, MCP, GUI, error handling, tests), `PLAN.md` (master checklist, status table, §1.1/§1.2 coverage matrix, milestones), `plan/01…16_*.md` (16 work packages, each with a `## Checklist`), `SESSIONS.md`
- result: 16 subplans all TODO; every §1.1 bullet (19/19) and §1.2 sub-section (11/11) mapped; 4 open questions for review (Q-01 ensemble×threshold, Q-02 custom model, Q-03 MCP framing, Q-04 category order) + Q-05 raw file naming
- artifacts: `SPEC.md`, `DECISION_LOG.md`, `LEARNINGS.md`, `DESIGN.md`, `PLAN.md`, `plan/*.md` ×16, `SESSIONS.md`; original proposal in `old/`; handoff untouched
- next: user review; on approval start subplan 01 (`plan/01_project_skeleton.md`)

## [2026-12-26 00:40 UTC] 02/answers — user approved D-016/017/018/020/028, confirmed D-030; next-chat prompt written
- did: flipped the five `proposed` decisions to `accepted` in `DECISION_LOG.md` (table + entries; D-030 gets a confirmation line), updated `PLAN.md` §6 (resolved questions), removed the *proposed* markers from `DESIGN.md` and `plan/03,07,11,12`, updated `LEARNINGS.md` (ambiguities resolved; token files + repo recorded), added git/`.gitignore`/`tests/test_no_secrets.py` steps + 2 checklist items to `plan/01_project_skeleton.md`
- did: found the new repo via the GitHub API (token read from file, never printed): `paoloinverse/Booru-Autotagger_v2`, created 2026-12-25, empty, default branch `main`; workspace has no `.git` yet; `HF_token.txt` + `GITHUB_token.txt` present in the root
- did: archived the phase-2 prompt to `old/NEXT_CHAT_PROMPT_phase2.md`, wrote `NEXT_CHAT_PROMPT.md` for session 2 (subplan 01 + first push); no code written, next session NOT started
- artifacts: `DECISION_LOG.md`, `PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `plan/01_project_skeleton.md`, `old/NEXT_CHAT_PROMPT_phase2.md`, `NEXT_CHAT_PROMPT.md`, `tracking.md`
- next: session 2 — read `NEXT_CHAT_PROMPT.md`, execute subplan 01

## [2026-12-25 23:24 UTC] 03/start — subplan 01: project skeleton + first push
- did: started session 2; read `PLAN.md` §0/§0.1/§3/§5, `plan/01_project_skeleton.md`, `DESIGN.md` §1–§2 and §8, `DECISION_LOG.md` D-011…D-014 / D-021 / D-022 / D-026, `LEARNINGS.md`, the tail of `tracking.md`, `SESSIONS.md` and the handoff `docs/environment.md`
- result: workspace has no `.git`, no `pyproject.toml`, no `src/`; `PySide6` and `onnxruntime` still missing; no token value read or printed
- artifacts: none yet
- next: write `pyproject.toml` + package tree; `pip install -e .` and the two missing packages; helpers, scripts, tests; git init/commit/push; tick checklist with evidence
