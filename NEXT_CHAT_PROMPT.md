# Booru Dataset Tagger — session 4: execute subplan 03 (model library: storage, smart inspection, validation)

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. Subplans 01 (project skeleton) and 02 (model spec registry) are **DONE** and pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`). This chat executes **subplan 03** of the build plan: the model library — storage, smart inspection and validation. Nothing else — subplans 04…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). Read §1.1 *Local Model Storage with Smart Inspection* and §1.2 *Models: fetching, storage, inspection* (the 7 signatures, states and expected `n_tags` list) |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (01–02 `DONE`, 14 `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/03_model_library.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/01_project_skeleton.md`, `plan/02_model_spec_registry.md` | finished subplans (reference; all boxes ticked) |
| `plan/04…16_*.md` | the other 13 work packages (later chats) |
| `DESIGN.md` | how it is built: package layout (§2), model facts (§3.1), **model library (§7.1)**, downloads (§7.2), config schema (§8), error handling, §14 implementation status |
| `DECISION_LOG.md` | ADR log — D-001…D-030, all `accepted`; read **D-028** (an `unknown` folder becomes a custom model, stored as `custom:<folder>`) |
| `LEARNINGS.md` | durable findings + gotchas (final-group trap, category shapes, sandbox pip gotcha) |
| `SESSIONS.md` | one entry per chat |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive, phase-2 prompt, archived subplan 01/02 prompts |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation — **read-only evidence, never edit**. Read `reports/download_manifest.json`, `recon/hf_inventory.json`, `reports/specs/*.json`, `models.yaml`, `docs/model_matrix.md`, `docs/test_log.md`, `docs/model_cards/*` |
| `HF_token.txt` | HuggingFace token — **not needed in this chat** (no downloads) |
| `GITHUB_token.txt` | GitHub token for pushing the repo — used at the end of this chat only |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM · no GPU (`torch.cuda.is_available() == False`) · no model weights on disk. Installed and verified: PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0. The workspace is a git repository on `main` with remote `origin`; subplans 01–02 are committed and pushed, and the working tree is clean at the start.

**Sandbox pip gotcha:** this environment sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`. Do **not** run a bare `pip install -e .` — it ignores the measured studio packages and shadows them with newer versions (see `LEARNINGS.md`). Subplan 03 needs no new packages; do not reinstall torch. If an install is unavoidable, use `PIP_IGNORE_INSTALLED=0` and `--no-deps` as appropriate, and verify the measured versions afterwards.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/03_model_library.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §7.1 (`ModelStore`), §7.2 (downloads/verification model), §2 (package layout), §14 (implementation status).
4. `DECISION_LOG.md` D-028 (custom model from an `unknown` folder).
5. The tail of `tracking.md` (last ~60 lines), `SESSIONS.md`, and `LEARNINGS.md`.
6. The handoff evidence: `reports/download_manifest.json`, `recon/hf_inventory.json`, `reports/specs/*.json` (`files` and `tags` blocks), `models.yaml` (`primary_weights`, `total_bytes`, `max_file_bytes`), `docs/model_matrix.md`, `docs/test_log.md`, `docs/model_cards/*`. Read-only.

## What this chat must produce

Subplan 03, end to end:

- `core/model_store.py` — `ModelStore(root)`, `inspect() -> dict[str, ModelState]`, and `ModelState(status, path, missing, reason, n_tags_found, size_bytes)` with `status ∈ {ready, incomplete, invalid}` for known models (and `unknown` for unknown folders). `root` should default to `paths.default_model_dir()` when omitted. Family signature detection for all 7 families exactly as `SPEC.md` §1.2: animetimm (`model.safetensors` + `preprocess.json` + `selected_tags.csv`), WD v3 (`model.onnx` + `selected_tags.csv`), cl-tagger (`cl_tagger_1_02/tag_mapping.json`), camie (`camie-tagger-v2-metadata.json`), pixai (`config.json` + `tagger_pipeline.py`), danbooru (`onnx/model_prob.onnx`), cl-tagger-v2 (`v2_01a/model_vocabulary.json` + `model.onnx.data`).
- Validation: primary weights present; file sizes within a named tolerance of the expected per-file sizes; tag metadata parses to the expected `n_tags` (10,861 WD v3 · 12,476 animetimm · 16,473 ashen · 24,000 danbooru · 30,877 pixai · 51,213 cl-tagger · 70,527 camie · 108,139 cl-tagger-v2). `incomplete` lists missing files; `invalid` names the mismatch (n_tags expected vs found, or size mismatch); `ready` requires all three checks. Never move, delete or rename anything — inspection is strictly read-only.
- HF cache layout: recognise `models--<org>--<repo>/snapshots/<rev>/` using the repo name from the registry and return that snapshot path in place (no copy).
- `unknown` detection: a folder containing a weights file but no known signature is `unknown` and offered as a custom model (D-028, stored as `custom:<folder>`); an empty folder is ignored. Implement the inspection hook / `CustomModelSpec` placeholder, not the GUI dialog (subplan 15).
- CLI: `python -m booru_dataset_tagger.core.model_store --inspect DIR` prints a readable table (slug, status, path, reason/missing, n_tags, size). Record the command output in `tracking.md`.
- Tests: `tests/test_model_store.py` with synthetic directory trees for all 7 signatures, `ready` / `incomplete` / `invalid` / `unknown` / empty folder, HF cache layout, read-only snapshot (paths, sizes, mtimes unchanged), size tolerance, and the CLI.

## Traps to handle explicitly

- **Per-file sizes:** `reports/download_manifest.json` is aggregate-only (`bytes_expected`, `files_expected`, `missing`, `size_mismatches`, `status`); it does **not** contain per-file sizes. The per-file sizes live in `booru_taggers_abstraction_layer_handoff/recon/hf_inventory.json` (`repos[].siblings[].rfilename` + `size`, 336 files, 40 KB). The app must not read the handoff at runtime. Extend `scripts/sync_model_specs.py` to bundle `recon/hf_inventory.json` into `src/booru_dataset_tagger/data/` (update `INDEX.json`, `tests/test_spec_drift.py`, and `DESIGN.md` §7.1 as needed), or document an equivalent bundled source — do not silently ignore the missing per-file sizes.
- **cl-tagger-v2:** the card `files.weights` lists 6 files per version (`model.onnx`, `model.onnx.data`, and the 4 split parts); `models.yaml` `primary_weights` only lists `v2_01a/model.onnx` and `v2_00/model.onnx`. A missing `.data` must be reported as `incomplete`, not ignored. The signature also needs `v2_01a/model_vocabulary.json` + `model.onnx.data`.
- **Tag metadata formats differ:** `selected_tags.csv` (CSV; count data rows), cl-tagger `tag_mapping.json` (`idx -> {tag, category}`), camie `camie-tagger-v2-metadata.json` (`dataset_info.tag_mapping: idx_to_tag + tag_to_category`), pixai `config.json` (`tags[]` + `tags_split`), cl-tagger-v2 `v2_01a/model_vocabulary.json` (`idx_to_tag` + `tag_to_category`). No weights/metadata are on disk — build minimal synthetic files in tests that match these shapes. Read `tags.format` in the spec cards.
- **Duplicates/junk:** repos contain `pytorch_model.bin`, tfevents, `model.msgpack`; extra files must not make a valid model `invalid` (the manifest `extra` list is informational), while missing expected files and size mismatches must. The manifest `exclude_patterns` is currently empty; do not delete anything.
- **Tolerance:** define a named constant (e.g. `SIZE_TOLERANCE_BYTES` / `SIZE_TOLERANCE_RATIO`), comment why it cannot mask a truncated download, and document it in `DESIGN.md` §7.1. Prefer exact sizes from `hf_inventory.json`; do not compare only aggregate repo bytes.
- **Read-only:** take a tree snapshot (relative path, size, mtime) before and after `inspect()` in a test; it must be identical. No cache writes, no copies, no renames.

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 03 → `WIP` at the start, `DONE` at the end), the master checklist line for 03, and the `Status:` line at the top of `plan/03_model_library.md` in the same session. Add a `SESSIONS.md` entry for this chat. Update `DESIGN.md` §14 row for the model library and any implementation detail that deviates from `DESIGN.md` (especially the tolerance constant in §7.1 and any bundled `hf_inventory.json`).
- If something is ambiguous, add a `DECISION_LOG.md` entry (`proposed`) and ask — do not choose silently. If a durable finding emerges, add it to `LEARNINGS.md`.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence). The sync script only reads from it.
- **No network, no model downloads, no weights** in this chat. Do not start subplan 04 or any other subplan.
- **Tokens:** `GITHUB_token.txt` is for the push at the end; `HF_token.txt` is not needed. Never echo, print, log, commit or paste either one; never put a token in `.git/config`, in a remote URL or in a commit message. `.gitignore` lists `*_token.txt`; `tests/test_no_secrets.py` proves no tracked file contains a token value. Use the token through a transient credential helper (e.g. `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push -u origin main`) — the file is read at push time, the token is not stored anywhere.
- Keep all existing tests passing; do not modify the handoff tree; do not commit `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `.unsloth-packages/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.

## Commit / push notes

- Commit `core/model_store.py`, `tests/test_model_store.py`, any `scripts/sync_model_specs.py` / `data/` / `INDEX.json` / `tests/test_spec_drift.py` updates, and the updated docs (`PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/03_model_library.md`).
- The repo is **public**: check `git status` / `git ls-files` before pushing that no token and no large unrelated file is staged. The handoff directory is already tracked and must stay unchanged.
- Suggested commit message: `subplan 03: model library inspection` (add a follow-up commit for checklist/status updates if you keep them separate).
- Push to `origin main` with the transient credential helper; verify with `git ls-remote origin`.

## Definition of done for this chat

- every `- [ ]` in `plan/03_model_library.md` ticked with evidence;
- `PLAN.md` row 03 = `DONE` (and master checklist line for 03 ticked), subplan `Status: DONE`;
- all tests pass (subplan 01 + 02 + new subplan 03 tests); `python -m booru_dataset_tagger.core.model_store --inspect DIR` output recorded;
- `tracking.md` start + end entries, `SESSIONS.md` session 4 entry, `DESIGN.md` §14 row updated and the tolerance constant documented in §7.1;
- the new commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 03; stop and report for the user's review.