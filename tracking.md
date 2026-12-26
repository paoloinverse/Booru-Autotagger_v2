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

## [2026-12-25 23:50 UTC] 03/end — subplan 01 DONE: skeleton, tests, first push
- did: wrote `pyproject.toml` (name `booru-dataset-tagger`, `src/` layout, measured-version bounds, console script `booru-tagger`, pytest config, `data/` package-data), the package tree (`core/`, `core/backends/`, `mcp/`, `gui/`, `gui/panels/`, `data/`), `__version__ = "0.1.0"`, `paths.py`, `logsetup.py` (`RedactionFilter` + `register_secret`, stderr + rotating file), `app.py` / `__main__.py` (`--version`, offscreen `QApplication`), `scripts/check_env.py`, and `tests/{conftest,test_smoke,test_logging,test_paths,test_no_secrets}.py`
- did: installed the two missing packages (`PySide6 6.12.1`, `onnxruntime 1.32.0`) and the editable package. **Sandbox pip gotcha:** `PIP_IGNORE_INSTALLED=1` + `PIP_PREFIX=.unsloth-packages` made a bare `pip install -e .` pull newer shadowing versions (torch 2.16.0, transformers 5.27.1, timm 1.0.32, numpy 2.5.5, ...); removed the shadowing distributions from `.unsloth-packages`, restored and verified the measured environment (torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0), then ran `PIP_IGNORE_INSTALLED=0 python -m pip install -e .` → `Successfully installed booru-dataset-tagger-0.1.0` with all dependencies already satisfied. Recorded in `LEARNINGS.md`
- result: `python -m booru_dataset_tagger --version` → `booru-tagger 0.1.0` (exit 0); `python scripts/check_env.py` → package versions (PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, ...), providers `AzureExecutionProvider, CPUExecutionProvider`, `torch.cuda.is_available(): False`, 12 CPUs, 93.9 GB RAM, 160.3 GB free; `pytest` → `23 passed, 1 warning`; `tests/test_no_secrets.py` 2 passed; `git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` no match (exit 1) and `git log --all -p | grep -q -F -f ...` no match (exit 1)
- result: git `main` initialised; `.gitignore` excludes tokens/models/caches/zips/build/logs (handoff logs kept as evidence); first commit `c38eacc` `phase 2: build plan + docs; phase 3: project skeleton (subplan 01)`; `git ls-remote origin` → `c38eaccc51c7faf99b22dad702ae57c79982154c refs/heads/main`; remote URL has no credentials, token used through a transient credential helper
- artifacts: `pyproject.toml`, `.gitignore`, `src/booru_dataset_tagger/{__init__,__main__,app,paths,logsetup}.py`, package `__init__.py` files, `scripts/check_env.py`, `tests/{conftest,test_smoke,test_logging,test_paths,test_no_secrets}.py`, `plan/01_project_skeleton.md` (all boxes ticked), `PLAN.md` row 01 DONE, `DESIGN.md` §14 row DONE, `LEARNINGS.md` pip gotcha, `SESSIONS.md` session 2; handoff untouched
- next: subplan 02 (`plan/02_model_spec_registry.md`) — 17 bundled spec cards → typed registry, canonical categories, placement rule. Do not start 04 (downloads) yet

## [2026-12-25 23:52 UTC] 03/verify — final tree checks before stopping
- did: committed the `.gitignore` runtime-dir ignores (`9a82413`) and pushed; reran `pytest` and the token greps on the final tree
- result: `pytest` → `23 passed, 1 warning`; `git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` no match (exit 1); `git log --all -p | grep -q -F -f ...` no match (exit 1); `git diff --stat c38eacc..HEAD -- booru_taggers_abstraction_layer_handoff` empty; `git status` clean; `git ls-remote origin` (before this log commit) → `9a82413987cd4c32b3afd1fb7540e5070b76687c refs/heads/main`
- artifacts: `.gitignore`, `tracking.md`
- next: stop and report for review; next subplan is 02

## [2026-12-26 09:43 UTC] 03/prompt — NEXT_CHAT_PROMPT for subplan 02
- did: archived the subplan 01 prompt to `old/NEXT_CHAT_PROMPT_subplan01.md` and wrote `NEXT_CHAT_PROMPT.md` for session 3 (subplan 02, model spec registry): context, workspace state, read-first list, deliverables, traps (final group vs `group_guide`, category shapes, `gated` normalisation, `INDEX.json` drift guard), rules, push notes and definition of done
- result: prompt ready to hand to the next chat; no subplan 02 code written, no handoff edit, no token read or printed
- artifacts: `NEXT_CHAT_PROMPT.md`, `old/NEXT_CHAT_PROMPT_subplan01.md`, `tracking.md`
- next: user hands `NEXT_CHAT_PROMPT.md` to the next chat; that chat executes subplan 02 (`plan/02_model_spec_registry.md`)

## [2026-12-26 12:19 UTC] 04/start — subplan 02: model spec registry
- did: started session 3; read `PLAN.md` §0/§0.1/§3/§5, `plan/02_model_spec_registry.md`, `DESIGN.md` §2/§3.1/§14, `DECISION_LOG.md` D-015/D-016, `LEARNINGS.md`, the tail of `tracking.md`, `SESSIONS.md` and the handoff spec cards/manifests
- result: subplan 01 DONE and pushed; workspace clean; `data/` currently has only `__init__.py`; no token value read or printed
- artifacts: none yet
- next: `scripts/sync_model_specs.py` + bundled data/INDEX; `core/{model_specs,categories,registry}.py`; tests; checklist + status; commit/push

## [2026-12-26 12:22 UTC] 04/end — subplan 02 DONE: model spec registry
- did: wrote `scripts/sync_model_specs.py` (17 spec cards + `models.yaml` + `cpu_profile.json` + `download_manifest.json` + `batching_check.json` → `data/`, deterministic `INDEX.json`, `--check` drift guard); `core/model_specs.py` (typed dataclasses + validation, `output_kind`/`input_layout` derivation, final group from card facts); `core/categories.py` (D-016 canonical ids/order, both category shapes, extras, unknown raises); `core/registry.py` (`MODEL_REGISTRY` 17, `get`, `all_slugs`, `MODELS_YAML`, capability flags, `suggested_device`)
- result: `python scripts/sync_model_specs.py` → synced 21 files + wrote `INDEX.json`; `python scripts/sync_model_specs.py --check` → `OK: 21 bundled files match INDEX.json and their handoff sources`; `pytest` → `44 passed, 1 warning`; `cl-tagger-v2` final group B (card gotcha) vs `group_guide` C; category labels all map, extras `artist`/`style`/`year`; placement table matches all 17; negative tests reject missing `output.sigmoid_included` and unknown category labels
- result: token checks `git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` no match (exit 1) and `git log --all -p | grep -q -F -f ...` no match (exit 1); handoff diff empty; commit `a2a64c1` (`subplan 02: model spec registry`); docs follow-up committed and pushed
- artifacts: `scripts/sync_model_specs.py`, `src/booru_dataset_tagger/data/{specs/*.json,models.yaml,cpu_profile.json,download_manifest.json,batching_check.json,INDEX.json}`, `core/{model_specs,categories,registry}.py`, `tests/{test_model_specs,test_registry,test_categories,test_placement_rule,test_spec_drift}.py`, `plan/02_model_spec_registry.md` (all boxes ticked), `PLAN.md` row 02 DONE, `DESIGN.md` §14 row DONE, `LEARNINGS.md` final-group/category bullets, `SESSIONS.md` session 3; handoff untouched
- next: subplan 03 (`plan/03_model_library.md`) — model storage, smart inspection, validation states, HF cache layout; do not start 04 (downloads) yet

## [2026-12-26 12:30 UTC] 04/prompt — NEXT_CHAT_PROMPT for subplan 03
- did: archived the subplan 02 prompt to `old/NEXT_CHAT_PROMPT_subplan02.md` and wrote `NEXT_CHAT_PROMPT.md` for session 4 (subplan 03, model library): context, workspace state, read-first list, deliverables, traps (aggregate-only `download_manifest.json` vs per-file sizes in `recon/hf_inventory.json`, cl-tagger-v2 `.data`/split files, heterogeneous tag metadata formats, read-only inspection, tolerance constant), rules, push notes and definition of done
- result: prompt ready to hand to the next chat; no subplan 03 code written, no handoff edit, no token read or printed
- artifacts: `NEXT_CHAT_PROMPT.md`, `old/NEXT_CHAT_PROMPT_subplan02.md`, `tracking.md`
- next: user hands `NEXT_CHAT_PROMPT.md` to the next chat; that chat executes subplan 03 (`plan/03_model_library.md`)

## [2026-12-26 12:41 UTC] 05/start — subplan 03: model library (storage, smart inspection, validation)
- did: started session 4; read `PLAN.md` §0/§0.1/§3/§5, `plan/03_model_library.md`, `DESIGN.md` §2/§7.1/§7.2/§14, `DECISION_LOG.md` D-028, `LEARNINGS.md`, the tail of `tracking.md`, `SESSIONS.md`, `SPEC.md` §1.1–§1.2, the handoff `reports/download_manifest.json`, `recon/hf_inventory.json`, `reports/specs/*.json` (`files`/`tags`/`loader`), `models.yaml`, `docs/model_matrix.md` and the model cards
- result: subplans 01–02 DONE, working tree clean, 44 tests pass; no weights on disk; `download_manifest.json` is aggregate-only while per-file sizes are in `recon/hf_inventory.json` (17 repos, 336 files); SPEC lists 7 signatures but 8 n_tags values (ashen has no signature entry — to handle + record)
- artifacts: none yet
- next: bundle `hf_inventory.json` via `scripts/sync_model_specs.py`; write `core/model_store.py`, `tests/test_model_store.py`; CLI output; checklist + status; commit/push

## [2026-12-26 12:46 UTC] 05/end — subplan 03 DONE: model library inspection
- did: bundled `recon/hf_inventory.json` via `scripts/sync_model_specs.py` → `data/hf_inventory.json` (INDEX.json 22 entries; `tests/test_spec_drift.py` updated to 22 files); wrote `core/model_store.py` — `ModelStore(root)` (default `paths.default_model_dir()`), `inspect() -> dict[str, ModelState]`, `ModelState(status, path, missing, reason, n_tags_found, size_bytes)`, `ModelStatus`, 8 `FAMILIES` (the 7 SPEC §1.2 signatures + ashen, D-031), `detect_family`, `read_n_tags` for the 5 tag metadata formats, per-file size check against `hf_inventory.json` with `SIZE_TOLERANCE_RATIO = 1e-6` / `SIZE_TOLERANCE_BYTES = 0`, HF cache `models--<org>--<repo>/snapshots/<rev>/` returned in place, `unknown` folders → `custom:<folder>` + `CustomModelSpec` + `custom_candidates()`, CLI `--inspect DIR`; wrote `tests/test_model_store.py` (62 tests: all 17 slugs ready from synthetic sparse trees, 8 signatures, incomplete/invalid, tolerance, HF cache with blobs+symlinks, unknown/empty, read-only snapshot, tag parsers, CLI)
- result: `pytest` → 106 passed (44 existing + 62 new); `python scripts/sync_model_specs.py --check` → `OK: 22 bundled files match INDEX.json and their handoff sources`; CLI on a demo root (`unsloth-tmp/model_store_demo`, gitignored — ready wd-vit-v3, cl-tagger-v2 missing `.data`, `mystery-model/model.onnx`, empty folder) → 17 known rows + `custom:mystery-model`, empty folder ignored:
```text
slug                               status      path                                        reason / missing                                                                             n_tags  size     
---------------------------------  ----------  ------------------------------------------  -------------------------------------------------------------------------------------------  ------  ---------
animetimm-caformer-b36             incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
animetimm-convnextv2-huge          incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
animetimm-eva-giant-560            incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
animetimm-eva02-large-448          incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
animetimm-swinv2-base-256          incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
animetimm-vit-giantopt-siglip-384  incomplete  -                                           model folder not found; missing: model.safetensors, preprocess.json, selected_tags.csv       -       0 B
ashen-wd-eva02-2026-canary         incomplete  -                                           model folder not found; missing: model.safetensors, selected_tags.csv                        -       0 B
camie-tagger-v2                    incomplete  -                                           model folder not found; missing: camie-tagger-v2-metadata.json, camie-tagger-v2.onnx         -       0 B
cl-tagger                          incomplete  -                                           model folder not found; missing: cl_tagger_1_02/tag_mapping.json, cl_tagger_1_02/model.onnx  -       0 B
cl-tagger-v2                       incomplete  unsloth-tmp/model_store_demo/cl-tagger-v2   missing 1 required file(s); missing: v2_01a/model.onnx.data                                  108139  2.08 GB
danbooru-tagger-v1                 incomplete  -                                           model folder not found; missing: onnx/model_prob.onnx, selected_tags.csv                     -       0 B
pixai-tagger-v1                    incomplete  -                                           model folder not found; missing: config.json, tagger_pipeline.py, model.safetensors          -       0 B
wd-convnext-v3                     incomplete  -                                           model folder not found; missing: model.onnx, selected_tags.csv                               -       0 B
wd-eva02-large-v3                  incomplete  -                                           model folder not found; missing: model.onnx, selected_tags.csv                               -       0 B
wd-swinv2-v3                       incomplete  -                                           model folder not found; missing: model.onnx, selected_tags.csv                               -       0 B
wd-vit-large-v3                    incomplete  -                                           model folder not found; missing: model.onnx, selected_tags.csv                               -       0 B
wd-vit-v3                          ready       unsloth-tmp/model_store_demo/wd-vit-v3      all checks passed                                                                            10861   361.29 MB
custom:mystery-model               unknown     unsloth-tmp/model_store_demo/mystery-model  no known model signature; offered as a custom model (weights: model.onnx)                    -       4.00 KB
```
- result: token greps clean on the staged tree (`git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` exit 1); handoff diff empty; commit `5ddbd16` (`subplan 03: model library inspection`) pushed to `main` via the transient credential helper; `git ls-remote origin` → `5ddbd16009929d60bcb52fbc044cc3910cc0a3fd refs/heads/main`
- artifacts: `src/booru_dataset_tagger/core/model_store.py`, `tests/test_model_store.py`, `src/booru_dataset_tagger/data/{hf_inventory.json,INDEX.json}`, `scripts/sync_model_specs.py`, `tests/test_spec_drift.py`, `plan/03_model_library.md` (all boxes ticked), `PLAN.md` row 03 DONE, `DESIGN.md` §2/§7.1/§7.2/§14, `LEARNINGS.md` (6 bullets), `DECISION_LOG.md` D-031 (`proposed`), `SESSIONS.md` session 4; handoff untouched
- next: user review — confirm/amend D-031 (ashen signature); then subplan 04 (model downloads, needs disk + the gated token)

## [2026-12-26 12:47 UTC] 05/verify — final tree checks before stopping
- did: re-ran the full suite and the drift guard on the final tree; checked the token greps (tracked files + history), the handoff diff and `git status`; removed the temporary demo root from `unsloth-tmp/`
- result: `pytest` → 106 passed (44 existing + 62 new); `python scripts/sync_model_specs.py --check` → `OK: 22 bundled files match INDEX.json and their handoff sources`; `git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` HEAD → exit 1; `git log --all -p | grep -q -F -f ...` → exit 1; `git diff 99bcd26..HEAD -- booru_taggers_abstraction_layer_handoff` empty; `git status` clean; commits `5ddbd16` (code + docs), `d8d6b67` (checklist/session log), `dfae523` (docstring/DESIGN note) pushed; `git ls-remote origin` (before this log commit) → `dfae523c2561108197a4fa8bf134cf1e88b9a914 refs/heads/main`
- artifacts: `tracking.md`
- next: stop and report for review — confirm/amend D-031 (ashen signature); next subplan is 04 (model downloads, needs disk + the gated token), do not start it in this chat

## [2026-12-26 14:12 UTC] 06/answers — D-031 confirmed; NEXT_CHAT_PROMPT for subplan 04
- did: flipped D-031 to `accepted` in `DECISION_LOG.md` (table row, entry status + confirmation line, header note), updated `LEARNINGS.md` and `PLAN.md` §6, added the session 4 follow-up to `SESSIONS.md`; archived the subplan 03 prompt to `old/NEXT_CHAT_PROMPT_subplan03.md`; wrote `NEXT_CHAT_PROMPT.md` for session 5 (subplan 04, model downloads): context, workspace state (incl. the `HF_HOME`/`.cache` trap, 160 GB free disk), read-first list, deliverables (`core/download.py`, `scripts/download_models.py`, `tests/test_token.py`, `tests/test_download_verify.py`), traps (per-file sizes from bundled `hf_inventory.json`, 7 gated repos + `HF_token.txt`, token redaction, resumability, `HF_HOME`/cache, status naming), rules, push notes and definition of done
- result: D-031 accepted (no `proposed` entry left); prompt ready for the next chat; no subplan 04 code written, no handoff edit, no token read or printed
- artifacts: `DECISION_LOG.md`, `LEARNINGS.md`, `PLAN.md`, `SESSIONS.md`, `NEXT_CHAT_PROMPT.md`, `old/NEXT_CHAT_PROMPT_subplan03.md`, `tracking.md`
- next: user hands `NEXT_CHAT_PROMPT.md` to the next chat; that chat executes subplan 04 (`plan/04_model_downloads.md`)
