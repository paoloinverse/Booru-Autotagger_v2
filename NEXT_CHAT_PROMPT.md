# Booru Dataset Tagger — session 5: execute subplan 04 (model downloads: gated, resumable, verified)

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. Subplans 01 (project skeleton), 02 (model spec registry) and 03 (model library: storage, smart inspection, validation) are **DONE** and pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`). This chat executes **subplan 04** of the build plan: model downloads — gated, resumable, verified. Nothing else — subplans 05…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). Read §1.1 *Local Model Storage with Smart Inspection* and §1.2 *Models: fetching, storage, inspection* |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (01–03 `DONE`, 13 `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/04_model_downloads.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/01…03_*.md` | finished subplans (reference; all boxes ticked) |
| `plan/05…16_*.md` | the other 12 work packages (later chats) |
| `DESIGN.md` | how it is built: package layout (§2), model facts (§3.1), model library (§7.1), **downloads (§7.2)**, config schema (§8), error handling, §14 implementation status |
| `DECISION_LOG.md` | ADR log — D-001…D-031, all `accepted`; read **D-022** (token order), **D-023** (`snapshot_download`, cache dir, verification) and **D-021** (config — the token is never persisted) |
| `LEARNINGS.md` | durable findings + gotchas (per-file sizes in `hf_inventory.json`, tag formats, sandbox pip gotcha, …) |
| `SESSIONS.md` | one entry per chat (session 4 = subplan 03) |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive, phase-2 prompt, archived subplan 01–03 prompts |
| `src/booru_dataset_tagger/core/model_store.py` | subplan 03: `ModelStore`, `expected_file_sizes()`, `size_within_tolerance`, `SIZE_TOLERANCE_RATIO` / `SIZE_TOLERANCE_BYTES` — reuse, don't duplicate |
| `src/booru_dataset_tagger/data/hf_inventory.json` | bundled per-file HF sizes (copy of the handoff's `recon/hf_inventory.json`; INDEX.json has 22 entries) |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation — **read-only evidence, never edit**. Read `scripts/download_models.py`, `reports/download_manifest.json`, `recon/hf_inventory.json`, `models.yaml`, `docs/environment.md`, `docs/test_log.md` |
| `HF_token.txt` | HuggingFace token — **needed in this chat** for the 7 gated repos. Never echo, print, log or commit it |
| `GITHUB_token.txt` | GitHub token for pushing the repo — used at the end of this chat only |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM · no GPU (`torch.cuda.is_available() == False`) · **no model weights on disk** (`models/` does not exist yet). Installed and verified: PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, **huggingface_hub 1.33.0**, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0. The workspace is a git repository on `main` with remote `origin`; subplans 01–03 are committed and pushed, and the working tree is clean at the start. **Disk: 160 GB free** on the workspace filesystem (the 17 repos need 65.4 GB); `.cache/` holds 265 GB of unrelated models — never touch it.

**`HF_HOME` trap:** this sandbox sets `HF_HOME=<workspace>/.cache/huggingface`, and `huggingface_hub.constants.HF_HUB_CACHE` is computed at import time from it. The app must derive its cache from the configured model storage directory (D-023) and must never write into `<workspace>/.cache/`. In huggingface_hub 1.33.0, `snapshot_download(local_dir=…)` replicates the repo into `local_dir` and creates `<local_dir>/.cache/huggingface/` metadata (the docstring says `cache_dir` is not used with `local_dir`) — verify the real behaviour and document it (see Traps).

**Sandbox pip gotcha:** this environment sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`. Do **not** run a bare `pip install -e .` — it ignores the measured studio packages and shadows them with newer versions (see `LEARNINGS.md`). Subplan 04 needs no new packages (`huggingface_hub` 1.33.0 is installed); do not reinstall torch.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/04_model_downloads.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §7.2 (`core/download.py`), §7.1 (`ModelStore` — `expected_file_sizes()`, `size_within_tolerance`, the tolerance constants), §2 (package layout), §8 (config schema — the token is never stored), §14 (implementation status).
4. `DECISION_LOG.md` D-022 (token resolution), D-023 (`snapshot_download(local_dir=…)`, cache under `<store>/.hf_cache`, verification), D-021 (config), D-028 (custom model, context only).
5. The tail of `tracking.md` (last ~60 lines), `SESSIONS.md` (session 4), and `LEARNINGS.md`.
6. The handoff evidence: `scripts/download_models.py` (the reference: verification model, manifest fields, retry/stall/disk checks, token handling), `reports/download_manifest.json` (the status model and field names), `recon/hf_inventory.json` (per-file sizes — already bundled), `models.yaml` (`repo`, `gated`, `total_bytes`, `max_file_bytes`, `primary_weights`), `docs/environment.md`, `docs/test_log.md`. Read-only.

## What this chat must produce

Subplan 04, end to end:

- `core/download.py`:
  - `TokenSource.resolve()` — GUI field (session only) → `HF_TOKEN` → `HF_token.txt` (workspace root or next to the config); register the token with `logsetup.register_secret()`; the token never reaches logs, config or error messages.
  - `download_model(slug, store, token, progress, cancel)` via `huggingface_hub.snapshot_download(repo_id, local_dir=<store>/<slug>, allow_patterns=…, token=…)`; cache dir derived from the model storage directory (D-023: `<store>/.hf_cache`); progress callback `(bytes_done, bytes_total)`; `cancel()` hook; a `gated_denied` outcome with an actionable message on 401/403.
  - Verification per file against the **bundled `hf_inventory.json`** (per-file sizes; `download_manifest.json` is aggregate-only): status `ok` / `incomplete` / `error` with `missing`, `size_mismatches`, `extra` and the manifest's field shape (`files_expected`, `files_present`, `files_ok`, `bytes_expected`, `bytes_on_disk`, `error`, `excluded_patterns`). `extra` is informational (never fails a download).
  - Reuse `core/model_store.py` (`expected_file_sizes()`, `size_within_tolerance`, `ModelStore(store).inspect()`) rather than re-implementing size checks. Note: `ModelStore` validates only the required files; download verification compares the **full** inventory file list (minus `exclude_patterns`, currently empty) like the handoff's `verify_repo`.
- `scripts/download_models.py` CLI: `--all`, `--group A|B|C`, `--slug` (repeatable), `--verify-only`; `--verify-only` prints the per-repo table; writes/updates the app's manifest **outside** the handoff (e.g. `<store>/download_manifest.json` or the config dir — choose and document it in `DESIGN.md` §7.2).
- Tests: `tests/test_token.py` (resolution order GUI → env → file; the token never appears in logs, config or error messages), `tests/test_download_verify.py` (verification `missing` / `size_mismatches` / `extra` against a temporary fake repo/tree; `progress(bytes_done, bytes_total)` and `cancel()` hooks; the cache dir is derived from the model storage directory and the workspace `.cache/` is never touched; `gated_denied` mapping).
- The checklist's live evidence runs: `--slug wd-vit-v3` download into `<store>/wd-vit-v3` + verify; `--verify-only` table; a gated repo without/with a token (or `blocked` recorded); a resumable interrupted → resumed run; `--all` 17/17 `ok` (65.4 GB) if disk and token allow — if disk or token blocks it, record the blocker in `tracking.md` and leave the subplan `WIP`.

## Traps to handle explicitly

- **Disk:** 65.4 GB total (65,431,954,576 bytes) against 160 GB free now; the largest single file is 4.73 GB (`animetimm-vit-giantopt-siglip-384` `model.safetensors`). Check `df` before `--all`; never fill the disk. The 265 GB `<workspace>/.cache/` is unrelated — never read, write or delete it.
- **Gated repos:** 7 of 17 are `gated: auto` — animetimm ×6 + cl-tagger-v2 (`registry.is_gated(slug)`). `HF_token.txt` **is** in the workspace root (gitignored by `*_token.txt`); read it at run time, pass `token=` explicitly to `snapshot_download`, never echo/print/log/commit it. If the token lacks access → `gated_denied` + actionable message (not a crash); record `blocked` in `tracking.md` if a gated repo cannot be fetched.
- **Per-file sizes:** `reports/download_manifest.json` is aggregate-only (`bytes_expected`, `files_expected`, `missing`, `size_mismatches`, `status`); per-file sizes live in the bundled `src/booru_dataset_tagger/data/hf_inventory.json` (336 files across 17 repos). Do not compare only aggregate repo bytes; `missing` / `size_mismatches` / `extra` must be reported per file exactly like the manifest model.
- **`HF_HOME` / cache:** the sandbox sets `HF_HOME=<workspace>/.cache/huggingface`; the app's cache must come from the model storage directory (D-023) and `<workspace>/.cache/` must stay untouched (prove it with a test that snapshots or checks that tree). Verify how huggingface_hub 1.33.0 behaves with `local_dir` + `cache_dir` (docstring: `cache_dir` unused with `local_dir`, metadata under `<local_dir>/.cache/huggingface/`); if D-023's `<store>/.hf_cache` wording needs amending, add a `DECISION_LOG.md` entry (`proposed`) and document the actual layout in `DESIGN.md` §7.2. `ModelStore` already ignores `.cache/` inside a model dir.
- **Token safety:** `logsetup.register_secret(token)` is the second line of defence; never put the token in `.git/config`, a remote URL, a commit message, the config file or an error dialog; `tests/test_no_secrets.py` guards tracked files; `.gitignore` lists `*_token.txt`.
- **Resumability:** `snapshot_download` resumes; an interrupted download leaves `.incomplete` files. Demonstrate an interrupted → resumed download without re-fetching finished files (e.g. cancel/`--time-budget` on a small repo then resume, or a local fake repo / patched transport) and record the evidence.
- **Status naming:** `DESIGN.md` §7.2 / `plan/04` use `ok` / `incomplete` / `error` (+ `gated_denied`); the handoff manifest uses `ok` / `partial` / `blocked`. Follow the plan/DESIGN names for the app's status and keep the manifest field shape; document the mapping in `DESIGN.md` §7.2.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** — including its `reports/download_manifest.json` and `logs/`. The app's manifest and logs live outside it (and `models/`, `*.log` are gitignored).
- **`models/` is gitignored** — do not commit weights, download manifests or logs. Don't add bundled data files unless needed (if you do, extend `scripts/sync_model_specs.py` + `INDEX.json` + `tests/test_spec_drift.py`).

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 04 → `WIP` at the start, `DONE` at the end — or keep `WIP` with the recorded blocker), the master checklist line for 04, and the `Status:` line at the top of `plan/04_model_downloads.md` in the same session. Add a `SESSIONS.md` entry for this chat. Update `DESIGN.md` §14 row for downloads and §7.2 with the actual cache/manifest/verification behaviour.
- If something is ambiguous, add a `DECISION_LOG.md` entry (`proposed`) and ask — do not choose silently. If a durable finding emerges, add it to `LEARNINGS.md`.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence).
- **Network:** this chat needs huggingface.co for the downloads; no other network use. Do not start subplan 05 or any other subplan.
- **Tokens:** `HF_token.txt` is needed for the gated repos; `GITHUB_token.txt` for the push at the end. Never echo, print, log, commit or paste either one; never put a token in `.git/config`, in a remote URL or in a commit message. `.gitignore` lists `*_token.txt`; `tests/test_no_secrets.py` proves no tracked file contains a token value. Use the GitHub token through a transient credential helper (e.g. `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push -u origin main`) — the file is read at push time, the token is not stored anywhere.
- Keep all existing tests passing; do not modify the handoff tree; do not commit `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `.unsloth-packages/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.

## Commit / push notes

- Commit `core/download.py`, `scripts/download_models.py`, `tests/test_token.py`, `tests/test_download_verify.py`, and the updated docs (`PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/04_model_downloads.md`).
- The repo is **public**: check `git status` / `git ls-files` before pushing that no token and no large unrelated file is staged (no weights, no `models/`). The handoff directory is already tracked and must stay unchanged.
- Suggested commit message: `subplan 04: model downloads` (add a follow-up commit for checklist/status updates if you keep them separate).
- Push to `origin main` with the transient credential helper; verify with `git ls-remote origin`.

## Definition of done for this chat

- every `- [ ]` in `plan/04_model_downloads.md` ticked with evidence (if disk or token blocks `--all`, record the blocker in `tracking.md` and leave the subplan `WIP` with the remaining box(es) unticked);
- `PLAN.md` row 04 = `DONE` (or `WIP` with the blocker note), master checklist line for 04 ticked when `DONE`, subplan `Status:` line updated;
- all tests pass (subplan 01–03 + new subplan 04 tests);
- `tracking.md` start + end entries, `SESSIONS.md` session 5 entry, `DESIGN.md` §14 row updated and §7.2 documenting the cache dir, manifest location and verification;
- the new commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 04; stop and report for the user's review.
