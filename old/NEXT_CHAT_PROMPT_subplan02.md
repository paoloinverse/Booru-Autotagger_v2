# Booru Dataset Tagger — session 3: execute subplan 02 (model spec registry)

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. Subplan 01 (project skeleton) is **DONE** and pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`). This chat executes **subplan 02** of the build plan: the model spec registry. Nothing else — subplans 03…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). §1.1 capabilities, §1.2 implementation, Appendix A (superseded), Appendix B (10 decisions) |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (01 `DONE`, 15 `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/02_model_spec_registry.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/01_project_skeleton.md` | the finished skeleton (reference; all boxes ticked) |
| `plan/03…16_*.md` | the other 14 work packages (later chats) |
| `DESIGN.md` | how it is built: package layout (§2), model facts (§3.1), interfaces, pipeline, threading, formats, config schema (§8), error handling; §14 implementation status |
| `DECISION_LOG.md` | ADR log — D-001…D-030, all `accepted`; read **D-015** (bundled copies of the spec cards) and **D-016** (canonical categories and output order) |
| `LEARNINGS.md` | durable findings + gotchas, including the model traps and the sandbox pip gotcha |
| `SESSIONS.md` | one entry per chat |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive, phase-2 prompt, archived subplan 01 prompt |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation — **read-only evidence, never edit**. Read `reports/specs/*.json` (17 cards), `models.yaml`, `reports/cpu_profile.json`, `reports/download_manifest.json`, `reports/batching_check.json`, `docs/model_matrix.md`, `docs/abstraction_layer_findings.md` §1–§4 |
| `HF_token.txt` | HuggingFace token — **not needed in this chat** (no downloads) |
| `GITHUB_token.txt` | GitHub token for pushing the repo — used at the end of this chat only |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM · no GPU (`torch.cuda.is_available() == False`) · no model weights on disk. Installed and verified: PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0. The workspace is a git repository on `main` with remote `origin`; subplan 01 is committed and pushed, and the working tree is clean at the start.

**Sandbox pip gotcha:** this environment sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`. Do **not** run a bare `pip install -e .` — it ignores the measured studio packages and shadows them with newer versions (see `LEARNINGS.md`). Subplan 02 needs no new packages; do not reinstall torch. If an install is unavoidable, use `PIP_IGNORE_INSTALLED=0` and `--no-deps` as appropriate, and verify the measured versions afterwards.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/02_model_spec_registry.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §2 (package layout), §3.1 (model facts, `ModelSpec` and registry), §14 (implementation status).
4. `DECISION_LOG.md` D-015 (bundled copy of the spec cards + `INDEX.json` drift guard) and D-016 (canonical category ids, extras, output order).
5. The tail of `tracking.md` (last ~60 lines), `SESSIONS.md`, and `LEARNINGS.md` (model traps + sandbox pip gotcha).
6. The handoff evidence: `docs/model_matrix.md`, `docs/abstraction_layer_findings.md` §1–§4, `reports/specs/*.json`, `models.yaml`, `reports/cpu_profile.json`, `reports/download_manifest.json`, `reports/batching_check.json`. Read-only.

## What this chat must produce

Subplan 02, end to end:

- `scripts/sync_model_specs.py` — copy the 17 `reports/specs/*.json` cards to `src/booru_dataset_tagger/data/specs/` and copy `models.yaml`, `cpu_profile.json`, `download_manifest.json`, `batching_check.json` to `src/booru_dataset_tagger/data/`; write `src/booru_dataset_tagger/data/INDEX.json` with a sha256 per file and its handoff source path. `--check` re-hashes and exits non-zero on drift; it must never write into `booru_taggers_abstraction_layer_handoff/`. Keep `INDEX.json` deterministic (sorted keys, no volatile timestamps that would make a rerun fail).
- `core/model_specs.py` — typed dataclasses `ModelSpec`, `LoaderSpec`, `PreprocessSpec`, `TagSpec`, `ThresholdSpec`, `EmbeddingSpec`, `BatchingSpec`, `RuntimeSpec`; `load_spec(path) -> ModelSpec`; validation errors name the slug and the field. Derive `output_kind` from `output.sigmoid_included` (`probs` when true, `logits` when false), `input_layout` from `input_tensor.layout`, and carry the measured facts later subplans need (loader, preprocessing, tags/ratings/thresholds, embeddings, batching, runtime). Reject a card missing `output.sigmoid_included` or carrying an unknown category label.
- `core/categories.py` — canonical ids and order from D-016 (`general`, `quality`, `character`, `copyright`, `rating`, `meta`, `model`; extras `artist`, `year`, `style`, alphabetical after the fixed seven); `map_category(label)`; per-model category map. Normalise both category shapes found in the cards: `{code: name}` (WD v3, animetimm) and `{name: count}` (camie, cl-tagger, pixai, cl-tagger-v2). An unknown label raises, never silently drops.
- `core/registry.py` — `MODEL_REGISTRY` (exactly 17), `get(slug)`, `all_slugs()`, capability flags (`has_embeddings`, `has_threshold_artifacts`, `is_gated`, `suggested_device`), and `suggested_device(slug)` from the measured `runtime.cpu_seconds_per_image`: `< 20` → CPU default, `20–30` → either (CPU preselected), `>= 30` → GPU first. Normalise `gated` (`bool` in the cards, `auto` in `models.yaml`). Build from the bundled `data/` copy, never from the handoff at runtime.
- Tests: `tests/test_model_specs.py`, `tests/test_registry.py`, `tests/test_categories.py`, `tests/test_placement_rule.py`, `tests/test_spec_drift.py` (plus the negative tests required by the checklist). The bundled copies must be byte-identical to the handoff sources and the handoff tree must be unmodified.

## Traps to handle explicitly

- **Final group:** the cards carry `group_guide`, but the final group is not always `group_guide`. `cl-tagger-v2` is **B** (its card `gotchas` says `GROUP CHANGE C->B CONFIRMED`; `models.yaml` notes `EXPECTED TO MOVE TO GROUP B`; `docs/model_matrix.md` final grouping is B). Do not blindly use `group_guide`; derive/encode the final group from the card facts and document how you did it.
- **Category shapes:** `{code: name}` vs `{name: count}`; labels are case-varied (`General`, `general`, `Rating`, `rating`, `year`, `artist`, `style`). Normalise case and map to canonical ids.
- **`gated`:** bool in the spec cards, `auto` in `models.yaml` — normalise to a bool.
- **`n_classes` / `n_tags`:** trust the measured card values (e.g. `cl-tagger-v2` 108,139, not the README's 108,036); the checklist spot checks include `wd-vit-v3` 10,861, `cl-tagger-v2` 108,139, pixai ratings 30873–30876, camie ratings 20–23, danbooru no ratings, and the 5 WD v3 cards with `output_kind == "probs"`.
- **`INDEX.json`:** hashes are the drift guard; regenerate with the script, never by hand. Never edit the handoff docs or spec cards.

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 02 → `WIP` at the start, `DONE` at the end), the master checklist line for 02, and the `Status:` line at the top of `plan/02_model_spec_registry.md` in the same session. Add a `SESSIONS.md` entry for this chat. Update `DESIGN.md` §14 row for the model facts registry and any implementation detail that deviates from `DESIGN.md`.
- If something is ambiguous, add a `DECISION_LOG.md` entry (`proposed`) and ask — do not choose silently. If a durable finding emerges, add it to `LEARNINGS.md`.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence). The sync script only reads from it.
- **No network, no model downloads, no weights** in this chat. Do not start subplan 03, 04 or any other subplan.
- **Tokens:** `GITHUB_token.txt` is for the push at the end; `HF_token.txt` is not needed. Never echo, print, log, commit or paste either one; never put a token in `.git/config`, in a remote URL or in a commit message. `.gitignore` lists `*_token.txt`; `tests/test_no_secrets.py` proves no tracked file contains a token value. Use the token through a transient credential helper (e.g. `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push -u origin main`) — the file is read at push time, the token is not stored anywhere.
- Keep all subplan 01 tests passing; do not modify the handoff tree; do not commit `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `.unsloth-packages/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.

## Commit / push notes

- Commit the new data copies, `INDEX.json`, `scripts/sync_model_specs.py`, `core/model_specs.py`, `core/categories.py`, `core/registry.py`, the new tests, and the updated docs (`PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/02_model_spec_registry.md`).
- The repo is **public**: check `git status` / `git ls-files` before pushing that no token and no large unrelated file is staged. The handoff directory is already tracked and must stay unchanged.
- Suggested commit message: `subplan 02: model spec registry` (add a follow-up commit for checklist/status updates if you keep them separate).
- Push to `origin main` with the transient credential helper; verify with `git ls-remote origin`.

## Definition of done for this chat

- every `- [ ]` in `plan/02_model_spec_registry.md` ticked with evidence;
- `PLAN.md` row 02 = `DONE` (and master checklist line for 02 ticked), subplan `Status: DONE`;
- `scripts/sync_model_specs.py --check` passes; all tests pass (subplan 01 + new subplan 02 tests);
- `tracking.md` start + end entries, `SESSIONS.md` session 3 entry, `DESIGN.md` §14 row updated;
- the new commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 02; stop and report for the user's review.