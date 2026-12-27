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

---

## Session 2 — 2026-12-26 — subplan 01: project skeleton + first push

**Goal.** Execute `plan/01_project_skeleton.md` end to end: an installable `booru_dataset_tagger` package, the two missing runtime packages (`PySide6`, `onnxruntime`), entry point, logging with secret redaction, path helpers, pytest harness, git repository and first push to `https://github.com/paoloinverse/Booru-Autotagger_v2` (`main`).

**What was asked.** Follow the subplan checklist and the session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, never commit or echo tokens, never edit `booru_taggers_abstraction_layer_handoff/`, do not reinstall torch, do not start subplan 04.

**What was done.**
- `pyproject.toml`: distribution `booru-dataset-tagger` 0.1.0, `src/` layout, measured-version dependency bounds, console script `booru-tagger`, pytest config, `data/` package-data declaration.
- Package tree of `DESIGN.md` §2: `core/` (+ `backends/`), `mcp/`, `gui/` (+ `panels/`), `data/` with `__init__.py`; `__version__ = "0.1.0"`.
- Installed `PySide6 6.12.1` and `onnxruntime 1.32.0`; kept the measured environment: torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0.
- **Environment gotcha:** this sandbox sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`; a bare `pip install -e .` installed newer shadowing packages (torch 2.16.0, transformers 5.27.1, timm 1.0.32, numpy 2.5.5, …). The shadowing distributions were removed from `.unsloth-packages`; the measured versions were restored and verified. The working command is `PIP_IGNORE_INSTALLED=0 python -m pip install -e .` (all dependencies already satisfied). Recorded in `LEARNINGS.md`.
- `scripts/check_env.py`; `paths.py` (workspace/config/log/model dirs with env overrides); `logsetup.py` (`RedactionFilter` + `register_secret`, stderr + rotating file); `app.py` / `__main__.py` (`--version`, offscreen `QApplication` bootstrap, no window yet).
- Tests: `tests/conftest.py` (`QT_QPA_PLATFORM=offscreen`), `test_smoke.py`, `test_logging.py`, `test_paths.py`, `test_no_secrets.py`; `pytest` → **23 passed**.
- Git: `git init -b main`, `.gitignore` (tokens, models, caches, zips, build artefacts, logs; handoff logs kept as evidence), commit `c38eacc` (`phase 2: build plan + docs; phase 3: project skeleton (subplan 01)`), remote `origin` without credentials, push via transient credential helper, `git ls-remote` shows `c38eacc… refs/heads/main`.
- Token check: `tests/test_no_secrets.py` passed; `git grep -I -F -q -f HF_token.txt` / `GITHUB_token.txt` and the history grep found no match.

**Files touched.** `pyproject.toml`, `.gitignore`, `src/booru_dataset_tagger/{__init__,__main__,app,paths,logsetup}.py`, package `__init__.py` files, `scripts/check_env.py`, `tests/{conftest,test_smoke,test_logging,test_paths,test_no_secrets}.py`, `plan/01_project_skeleton.md`, `PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched.

**Open questions.** None. No spec ambiguity arose; no new `DECISION_LOG.md` entry was needed.

**First step for the next session.** Start subplan 02 (`plan/02_model_spec_registry.md`): the 17 bundled spec cards → typed registry, canonical categories, placement rule.

---

## Session 3 — 2026-12-26 — subplan 02: model spec registry

**Goal.** Execute `plan/02_model_spec_registry.md` end to end: copy the 17 measured spec cards and four manifests into the package with a sha256 drift guard, load them into typed dataclasses, map every category label to the D-016 canonical ids, and build the 17-model registry with capability flags and placement suggestions.

**What was asked.** Follow the subplan checklist and session rules: tick every box with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no network/downloads, no code outside subplan 02.

**What was done.**
- `scripts/sync_model_specs.py`: copied 17 spec cards + `models.yaml`, `cpu_profile.json`, `download_manifest.json`, `batching_check.json` into `src/booru_dataset_tagger/data/`; wrote deterministic `INDEX.json` (relative path → sha256 → handoff source path); `--check` verifies copies and sources and exits non-zero on drift; never writes to the handoff.
- `core/model_specs.py`: frozen dataclasses `ModelSpec`, `LoaderSpec`, `PreprocessSpec`, `TagSpec`, `ThresholdSpec`, `EmbeddingSpec`, `BatchingSpec`, `RuntimeSpec` (plus `RatingTag`, `CategoryThreshold`); `load_spec()` validates every card, derives `output_kind` from `output.sigmoid_included` and `input_layout` from `input_tensor.layout`, and rejects missing `output.sigmoid_included` or unknown category labels with slug + field errors.
- `core/categories.py`: D-016 canonical ids/order, `map_category()`, per-model category maps, both `{code: name}` and `{name: count}` shapes, extras `artist` / `style` / `year`, unknown labels raise.
- `core/registry.py`: `MODEL_REGISTRY` (17), `get()`, `all_slugs()`, `MODELS_YAML` (normalised `gated: auto`), capability flags, `suggested_device()` reproducing the <20 / 20–30 / ≥30 CPU-s/img placement table. `cl-tagger-v2` final group is B from its card gotcha, not `group_guide` C.
- Tests: `test_spec_drift.py`, `test_model_specs.py`, `test_registry.py`, `test_categories.py`, `test_placement_rule.py`; `pytest` → **44 passed**; `sync_model_specs.py --check` → `OK: 21 bundled files match INDEX.json and their handoff sources`.
- Commit `a2a64c1` (`subplan 02: model spec registry`); checklist/status/session docs follow in the next commit and are pushed to `main`.

**Files touched.** `scripts/sync_model_specs.py`, `src/booru_dataset_tagger/core/{model_specs,categories,registry}.py`, `src/booru_dataset_tagger/data/{specs/*.json,models.yaml,cpu_profile.json,download_manifest.json,batching_check.json,INDEX.json}`, `tests/{test_model_specs,test_registry,test_categories,test_placement_rule,test_spec_drift}.py`, `plan/02_model_spec_registry.md`, `PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched.

**Open questions.** None. No spec ambiguity arose; no new `DECISION_LOG.md` entry was needed.

**First step for the next session.** Start subplan 03 (`plan/03_model_library.md`): model storage directory, smart inspection, validation states, HF cache layout.

---

## Session 4 — 2026-12-26 — subplan 03: model library (storage, smart inspection, validation)

**Goal.** Execute `plan/03_model_library.md` end to end: a read-only `ModelStore(root)` that finds the 17 known models in a storage directory (slug dir, repo-name dir, HF cache snapshot), validates them (`ready` / `incomplete` / `invalid`), reports unknown folders with a weights file as `custom:<folder>` custom-model candidates (D-028), and prints the table from a CLI.

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no network/downloads, no code outside subplan 03.

**What was done.**
- Bundled per-file sizes: `scripts/sync_model_specs.py` now copies `recon/hf_inventory.json` → `data/hf_inventory.json` (the manifest `download_manifest.json` is aggregate-only); `INDEX.json` has 22 entries; `tests/test_spec_drift.py` updated (22 files, minimal handoff copy includes `recon/`).
- `core/model_store.py`: `ModelStore(root)` (default `paths.default_model_dir()`), `inspect() -> dict[str, ModelState]`, `ModelState(status, path, missing, reason, n_tags_found, size_bytes)`, `ModelStatus`, 8 `FAMILIES` (the 7 SPEC §1.2 signatures + ashen, D-031) in most-specific-first order, `detect_family`, `read_n_tags` for the 5 tag metadata formats (CSV rows; cl-tagger `idx -> {tag, category}`; camie `dataset_info.tag_mapping.idx_to_tag`; pixai `tags[]`; cl-tagger-v2 `idx_to_tag`), per-file size check against `hf_inventory.json` with `SIZE_TOLERANCE_RATIO = 1e-6` / `SIZE_TOLERANCE_BYTES = 0`, HF cache `models--<org>--<repo>/snapshots/<rev>/` used in place (card revision preferred), `unknown` folders → `custom:<folder>` + `CustomModelSpec` + `custom_candidates()`, CLI `python -m booru_dataset_tagger.core.model_store --inspect DIR`.
- `tests/test_model_store.py`: 62 tests — synthetic sparse trees for all 17 slugs, all 8 signatures + priority overlaps, incomplete/invalid reasons, tolerance, HF cache (blobs + symlinks, revision preference), unknown/empty folders, read-only snapshot, tag parsers, CLI.
- `pytest` → **106 passed** (44 existing + 62 new); `sync_model_specs.py --check` → `OK: 22 bundled files match INDEX.json and their handoff sources`; CLI output recorded in `tracking.md` (17 known rows + `custom:mystery-model`; empty folder ignored).
- **D-031 (proposed):** SPEC §1.2 lists 7 signatures but 8 `n_tags` values; ashen's card has `model.safetensors` + `selected_tags.csv` (no `preprocess.json`, no `model.onnx`) → added as an 8th family signature; the user should confirm or amend.
- Commit `5ddbd16` (`subplan 03: model library inspection`) pushed to `main`; `git ls-remote` shows `5ddbd16… refs/heads/main`.

**Files touched.** `src/booru_dataset_tagger/core/model_store.py`, `src/booru_dataset_tagger/data/{hf_inventory.json,INDEX.json}`, `scripts/sync_model_specs.py`, `tests/{test_model_store,test_spec_drift}.py`, `plan/03_model_library.md`, `PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `DECISION_LOG.md`, `SESSIONS.md`, `tracking.md`; handoff untouched.

**Open questions.** D-031 (`proposed`) — ashen's family signature (omitted from SPEC §1.2's 7-signature list). Everything else follows the SPEC and the handoff evidence.

**First step for the next session.** Review/confirm D-031, then start subplan 04 (`plan/04_model_downloads.md`): gated, resumable, verified downloads into the model storage directory (needs disk + the HF token).

**Follow-up (2026-12-26, same chat).** The user confirmed D-031 (ashen's 8th family signature) — `DECISION_LOG.md` is now `accepted` and `PLAN.md` §6 records it. The subplan 03 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan03.md` and the next-chat prompt for session 5 (subplan 04, model downloads) was written to `NEXT_CHAT_PROMPT.md`. No code changed.

---

## Session 5 — 2026-12-26 — subplan 04: model downloads (gated, resumable, verified)

**Goal.** Execute `plan/04_model_downloads.md` end to end: `TokenSource` (D-022), `download_model` via `snapshot_download(local_dir=…)` with the cache derived from the store (D-023/D-032), per-file verification against the bundled `hf_inventory.json` with the handoff manifest's record shape, a `scripts/download_models.py` CLI, tests, and the live evidence runs — including `--all` 17/17.

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no code outside subplan 04.

**What was done.**
- `core/download.py`: `TokenSource` (GUI → `HF_TOKEN` → workspace `HF_token.txt` → config-dir `HF_token.txt`, blanks skipped, `logsetup.register_secret`, `redact()` on error text); `verify_model()` per file against `data/hf_inventory.json` via `model_store.expected_file_sizes()` / `size_within_tolerance()` → `files_expected/files_present/files_ok/bytes_expected/bytes_on_disk/missing/size_mismatches/extra/error/excluded_patterns` + `log: null`; `download_model()` runs `snapshot_download(repo_id, local_dir=<store>/<slug>, allow_patterns=<inventory files>, cache_dir=<store>/.hf_cache, token=…)` in a worker thread with `progress(bytes_done, bytes_total)`, `cancel()` (xet: `abort_xet_session()`; HTTP: the tqdm hook raises `DownloadCancelled`), `gated_denied` on 401/403 with an actionable message; manifest helpers (`<store>/download_manifest.json`, atomic, repos in `DOWNLOAD_ORDER`, `status_counts`); `download_environment()` redirects `HF_XET_CACHE` and `AGENT_HARNESSES_PATH` and disables telemetry so nothing writes into `$HF_HOME` (`<workspace>/.cache/huggingface`).
- `scripts/download_models.py`: `--all`, `--group A|B|C`, `--slug` (repeatable), `--verify-only` (per-repo table + `ModelStore` summary), `--store`, `--exclude`, `--time-budget` (cancels through the `cancel()` hook; exit 2, resumable), disk pre-flight (refuses below 10 GB kept).
- Tests: `tests/test_token.py` (15) and `tests/test_download_verify.py` (33) — resolution order, redaction in logs/errors/manifest, sparse-file verification against the real inventory, missing/mismatch/extra, tolerance, record shape vs the handoff manifest, progress/cancel hooks, cache derivation and untouched `HF_HOME`, gated mapping, manifest round-trip, CLI. `pytest` → **154 passed**.
- Live evidence: `--slug wd-vit-v3` → `ok 8/8 1.06 GB`; `--verify-only` table; gated `animetimm-swinv2-base-256` without a token → `gated_denied` + message, with the token → `16/16 ok`; `wd-vit-large-v3` interrupted at 6/9 (`--time-budget 8`) then resumed 9/9 with the finished files' mtimes unchanged; `--all` → 17/17 `ok`, 65,431,954,576 bytes, 336/336 files, `--verify-only` → `model store: ready=17 incomplete=0 invalid=0 unknown=0`.
- **D-032 (proposed):** the cache layout with `local_dir` in huggingface_hub 1.33.0 (metadata under `<store>/<slug>/.cache/huggingface/`, `refs/` under `<store>/.hf_cache`, xet cache via `HF_XET_CACHE`, agent-harness cache redirected) — amends D-023's wording; awaits the user's review.
- Note: the sandbox's xet path stalled during the bulk run (`connection struggling`), so `--all` ran with `HF_HUB_DISABLE_XET=1` (HTTP path) — an environment workaround, no code change.
- Commit `subplan 04: model downloads` pushed to `main`.

**Files touched.** `src/booru_dataset_tagger/core/download.py`, `scripts/download_models.py`, `tests/{test_token,test_download_verify}.py`, `plan/04_model_downloads.md`, `PLAN.md`, `DESIGN.md`, `DECISION_LOG.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched; `models/` downloaded (gitignored).

**Open questions.** D-032 (`proposed`) — cache layout with `local_dir`; everything else follows the SPEC/DESIGN.

**First step for the next session.** Review D-032, then start subplan 05 (`plan/05_abstraction_preprocess_backends.md`) — the 17 models are on disk in `models/` (`ready=17`).

**Follow-up (2026-12-26, same chat).** The user approved D-032 with the premise that xet has never worked for them (any app, environment or machine; cause not investigated) and asked that **HTTP be the default download transport** with xet still supported. `DECISION_LOG.md` D-032 is now `accepted`; `core/download.py` has `DEFAULT_USE_XET = False` and `download_environment()` patches `constants.HF_HUB_DISABLE_XET` to True (env `HF_HUB_DISABLE_XET=1`) unless `download_model(..., use_xet=True)` / CLI `--xet`; `DESIGN.md` §7.2, `LEARNINGS.md` and `tests/test_download_verify.py` updated (`test_xet_transport_is_opt_in`). The subplan 04 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan04.md` and the subplan 05 prompt written to `NEXT_CHAT_PROMPT.md`. No other code changed.

---

## Session 6 — 2026-12-26 — subplan 05: abstraction layer (preprocessing, layout, backends)

**Goal.** Execute `plan/05_abstraction_preprocess_backends.md` end to end: `core/interfaces.py` (TaggerBackend / Preprocessor / LayoutAdapter), `core/preprocess.py` (Unicode-safe loader, per-recipe alpha, the five resize modes covering the seven measured recipes, `PreprocessJsonAdapter` for the animetimm `preprocess.json`), `core/layout.py` (channel order, scale, mean/std, NCHW/NHWC), the three backends (`OnnxBackend`, `TimmBackend`, `TransformersTrustRemoteCodeBackend`) + `factory.py`, `scripts/load_check.py`, tests, and the live `--all` evidence.

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no network, no code outside subplan 05.

**What was done.**
- `core/layout.py`: frozen `LayoutAdapter(layout, channel_order, scale, mean, std)` + `apply()` (BGR reversal, `(x/255 - mean)/std` when mean/std present else the card scale, NCHW/NHWC transpose, single image or batch, C-contiguous float32) + `from_spec()`.
- `core/interfaces.py`: runtime-checkable `TaggerBackend` (slug, output_kind, n_classes, load, predict_batch, close) and `Preprocessor` (target_size, `__call__`) protocols; `LayoutAdapter` re-exported from `core/layout.py`.
- `core/preprocess.py`: `load_image` (`read_bytes()` → `PIL.Image.open(io.BytesIO(...))`), alpha policies (`composite_on_white` 15 recipes / `drop` for camie + cl-tagger-v2, parsed from the card text), the five resize modes — `PadToSquarePreprocessor` (WD v3 ×5, danbooru, cl-tagger, ashen), `LetterboxPreprocessor` (camie, pad (124,116,104), LANCZOS, int truncation), `StretchPreprocessor` (cl-tagger-v2), `ResizeThenCenterPadPreprocessor` (pixai, zero pad) and `PreprocessJsonAdapter` (animetimm: parses the repo's `preprocess.json` ops pad_to_size/resize/center_crop/convert_rgb/to_tensor/normalize/rescale, validates target size/interpolation/pad colour/mean-std against the card) — plus `build_preprocessor(spec, local_dir)`. All return raw `float32` HWC in `[0, 255]`; layout is the LayoutAdapter's job. Pixai's bilinear resize is a float32 numpy port of torchvision's antialias bilinear filter (`resize_bilinear_antialias`) because PIL's `Image.BILINEAR` differs by up to 2 grey levels (Δp up to 4.2e-3).
- `core/backends/`: `onnx_backend.py` (`ort.InferenceSession(<local_dir>/<weights>)` → external data resolves; main output from `main_output`/`output_names`; `intra_op_num_threads`; `[B, n_classes]` float32 guard), `timm_backend.py` (`timm.create_model(arch, pretrained=False, num_classes=n, **config.model_args)` + `safetensors.torch.load_file` + `load_state_dict(strict=True)`, `torch.inference_mode()`), `transformers_backend.py` (pixai: `AutoModel` + `AutoImageProcessor` with `trust_remote_code=True, local_files_only=True`), `common.py` (`weights_relative_path` strips cl-tagger-v2's `(+ model.onnx.data)` card note), `factory.py` (`loader.framework` → class; `create_backend(slug|spec)`; lazy runtime imports).
- `scripts/load_check.py`: `--slug` / `--group` / `--all` (one subprocess per model, 600 s timeout, 1800 s for ≥ 80 CPU-s/img slugs), preprocessor → layout → backend → fixture 01, prints shape + top-1 + timings; minimal tag-name reader for the 5 metadata formats.
- Tests: `tests/test_interfaces.py` (9), `tests/test_preprocess.py` (golden pixels, Unicode path, RGBA alpha, five modes, preprocess.json parsed/validated, 17/17 builder), `tests/test_layout.py` (17/17 from card, numeric scale/channel/layout checks, errors), `tests/test_backends.py` (fake backend, not-loaded/missing-weights, 6 opt-in weight tests), `tests/test_factory.py` (17/17, lazy imports); `tests/conftest.py` skips `@pytest.mark.weights` unless `BDT_WEIGHT_TESTS=1`.
- Live evidence: `python scripts/load_check.py --all` → **17/17 loaded and ran fixture 01** (3m39s wall; every top-1 equals the recorded handoff value); `--group B` → 4/4.
- Findings recorded in `LEARNINGS.md` (6 bullets): torchvision-vs-PIL bilinear for pixai, exact pixel parity of the other 16 recipes, cl-tagger-v2's weights_file note, the 5-vs-1 NHWC arithmetic slip in SPEC §1.2, preprocess.json == card for the 6 animetimm models, lazy runtime imports, opt-in weight tests.

**Files touched.** `src/booru_dataset_tagger/core/{interfaces,preprocess,layout}.py`, `src/booru_dataset_tagger/core/backends/{__init__,common,onnx_backend,timm_backend,transformers_backend,factory}.py`, `scripts/load_check.py`, `tests/{conftest,test_interfaces,test_preprocess,test_layout,test_backends,test_factory}.py`, `plan/05_abstraction_preprocess_backends.md` (all 11 boxes ticked, DONE), `PLAN.md`, `DESIGN.md` §3.2/§3.3/§13/§14, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched; `models/` untouched.

**Open questions.** None that need a decision. One spec-text slip noted (not a behaviour choice): SPEC §1.2 says "only WD v3 is NHWC; the other 16 are NCHW", but there are 5 WD v3 repos — the cards have 5 NHWC and 12 NCHW, and the code follows the cards (recorded in `LEARNINGS.md`).

**First step for the next session.** Start subplan 06 (`plan/06_abstraction_decoders_embeddings.md`): 5 decoders, sigmoid policy, threshold artifacts, embeddings, adapter registry.

**Follow-up (2026-12-26, same chat).** The subplan 05 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan05.md` and the subplan 06 prompt written to `NEXT_CHAT_PROMPT.md` (decoders, thresholds, embeddings, adapters — session 7). No code changed.

---

## Session 7 — 2026-12-26 — subplan 06: abstraction layer (decoders, thresholds, embeddings, adapters)

**Goal.** Execute `plan/06_abstraction_decoders_embeddings.md` end to end: the five tag decoders + sigmoid policy, the five threshold artifacts + the D-030 `resolve()` chain, the four embedding paths, the 17-row adapter registry, `scripts/capability_check.py`, tests, and the live capability-matrix evidence.

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no network, no code outside subplan 06.

**What was done.**
- `core/thresholds.py`: `ThresholdArtifacts` (kind `per_category+per_tag` / `per_category` / `operating_point` / `per_tag` / `none`; `per_category`, `operating_point`, `profiles`, `per_tag` float32 with NaN, `per_tag_column`, `per_tag_enabled_by_default`, cl-tagger-v2 `calibration_table`/`calibration_method`, `tag_names_verified`) + parsers for the five artifact kinds (`parse_animetimm_thresholds`, `parse_pixai_thresholds`, `operating_point_artifacts`, `parse_camie_thresholds`, `parse_cl_tagger_v2_metrics`) + `verify_against_card` + `resolve(model, tag_index, user_values, per_tag_layer)` implementing D-030 (per-tag layer → user value → per-category → operating point → 0.5; `user_values` keyed by category or `(slug, category)`; `per_tag_layer=None` = artifact default: on only for cl-tagger-v2).
- `core/decoders.py`: runtime-checkable `TagDecoder` protocol (`slug`, `names`, `categories` object array of canonical ids, `rating_indices`, `decode(raw, *, apply_sigmoid)`, `threshold_artifacts()`), `BaseTagDecoder` (float64 sigmoid cast to float32, shape guard), the five decoders — `SelectedTagsCsvDecoder` (animetimm ×6, WD v3 ×5, ashen, danbooru; stdlib `csv`; `categories.json`/card code map; animetimm `best_threshold`), `TagMappingJsonDecoder` (cl-tagger), `CamieMetadataDecoder`, `PixaiConfigDecoder` (tags + tags_split + `category_best_threshold`), `ModelVocabularyJsonDecoder` (cl-tagger-v2 + npz) — plus `TagCountMismatchError` / `RatingTagMismatchError` / `DecoderError`, `sigmoid_policy(spec)` and `build_decoder(spec, local_dir)` dispatched on the card's tag metadata file. `scripts/load_check.py::read_tag_names` switched to the decoder.
- `core/embeddings.py`: `EmbeddingCapability` protocol + `TimmEmbedding`, `OnnxEmbedding` (the graph's `embedding` output via `OnnxBackend.run_output`), `WdV3TorchEmbedding` (lazy timm + `model.safetensors` strict, NHWC BGR → NCHW `/255` `(x−mean)/std`, `close()`/context manager), `HeadHookEmbedding` (hook on `model.head` input), `build_embedding(spec, backend, local_dir)`, `has_onnx_alt(spec)`; 13/17 capabilities, 4 none. Backends gained read-only accessors (`model`; `session`, `input_name`, `output_names()`, `run_output()`).
- `core/adapters.py`: `AdapterBundle(slug, spec, backend, preprocessor, layout, decoder, embedding)`, `build_adapter(slug, local_dir=None, *, backend=None)`, `build_all(...)`, `describe_bundle(...)`, `preprocessor_recipe(...)`, `resolve_model_dir(...)` — no weights loaded; embedding attaches to the same backend instance the caller loads.
- `scripts/capability_check.py`: prints the 17-row capability matrix (slug, group, backend, n_classes, output_kind, layout, rating indices, threshold kind, embeddings dim, batching) and compares it row by row with the handoff `docs/model_matrix.md` (read-only, split on `" | "` because of `max|Δ|`) plus the findings §2 batching column; exit 0 iff 17/17 match.
- Tests: `tests/synth_metadata.py` (valid full-size synthetic metadata for all 17 slugs) + `tests/test_decoders.py` (36), `tests/test_thresholds.py` (26), `tests/test_embeddings.py` (10 + 3 opt-in), `tests/test_adapters.py` (12) — synthetic metadata in `tmp_path` for the default run, real-metadata checks skip when `models/<slug>/` is absent, weight tests `@pytest.mark.weights`.
- Live evidence: `python scripts/capability_check.py` → 17/17 matched, exit 0; tampered-matrix run → exit 1 with `wd-vit-v3: embedding_dim: ours=768 matrix=1024`; embedding checks: wd-vit-v3 `WdV3TorchEmbedding` (1,768) L2 24.9072 (29.3 CPU-s), animetimm-swinv2-base-256 ONNX `embedding` vs timm `pre_logits` max|Δ| 1.311e-06 (77 CPU-s), pixai `HeadHookEmbedding` (1,1024) L2 **73.6176** (163.4 CPU-s, matches the card).
- `pytest` → **364 passed, 9 skipped** in ~20 s (no weights loaded); `BDT_WEIGHT_TESTS=1 pytest tests/test_embeddings.py` → 13 passed in 28 s (~208 CPU-s); `sync_model_specs.py --check` → OK (22 files); `load_check.py --slug wd-vit-v3` still works with the new decoder.
- Findings recorded in `LEARNINGS.md` (7 bullets): metadata family shapes + decoder dispatch, the findings §4 shorthand (ashen scale, CLIP rounding, WD v3 class name), animetimm ONNX alt `weights_file`, pixai hook L2 73.6176, cl-tagger-v2 npz details, threshold resolution details, `model_matrix.md` pipe splitting + capability_check behaviour, synthetic metadata + test timings.

**Files touched.** `src/booru_dataset_tagger/core/{decoders,thresholds,embeddings,adapters}.py`, `src/booru_dataset_tagger/core/backends/{onnx_backend,timm_backend,transformers_backend}.py` (accessors only), `scripts/capability_check.py`, `scripts/load_check.py`, `tests/{conftest,synth_metadata,test_decoders,test_thresholds,test_embeddings,test_adapters}.py`, `plan/06_abstraction_decoders_embeddings.md` (all 9 boxes ticked, DONE), `PLAN.md`, `DESIGN.md` §2/§3.4/§3.5/§4.3/§13/§14, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched; `models/` untouched.

**Open questions.** None that need a decision. No new `DECISION_LOG.md` entry: the D-030 chain, the per-tag-layer defaults (on only for cl-tagger-v2), D-029 (calibration not applied) and D-019 (embedding paths) were already settled and are implemented as written.

**First step for the next session.** Start subplan 07 (`plan/07_inference_core.md`): the pure decision pipeline — thresholds, MCut, ensemble, promotion, negatives, immunity, categories, ordering, max count.

**Follow-up (2026-12-26, same chat).** The subplan 06 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan06.md` and the subplan 07 prompt written to `NEXT_CHAT_PROMPT.md` (inference core: thresholds, MCut, ensemble, promotion, filters, ordering — session 8). No code changed.

---

## Session 8 — 2026-12-26 — subplan 07: inference core (thresholds, MCut, ensemble, promotion, filters, ordering)

**Goal.** Execute `plan/07_inference_core.md` end to end: the pure decision pipeline of `DESIGN.md` §4 — dense probabilities in, ordered `TagResult` list out — threshold resolution (D-030), MCut, the ensemble average (D-017), positive promotion (D-003), negative substrings, immunity (D-001), category filtering and ordering (D-016), max tag count, positive-entry validation, and `scripts/pipeline_check.py` on the recorded handoff matrices (no weights).

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, never edit the handoff, never echo tokens, no network, no code outside subplan 07, and add a `DECISION_LOG.md` (`proposed`) entry if the merged-tag category is ambiguous.

**What was done.**
- `core/pipeline.py` (pure numpy + stdlib, no Qt, no model objects): result/request dataclasses — `ModelOutput(slug, probs, names, categories, embedding=None, artifacts=None)`, `TagResult(tag, score, category, promoted, sources)`, `ImageResult(path, tags, per_model, mcut_threshold=None, errors=[])`, `PredictOptions` (user_thresholds, per_tag_layers, mcut, enabled_categories, max_tags, positives, negatives, immune_negatives, immune_positives, static_threshold), `EnsembleEntry`, `PipelineOutcome`, `ImmunityFlags`, `PositiveValidation` / `RejectedPositive`; functions — `resolve_threshold` / `resolve_thresholds` (wrap `core.thresholds.resolve`, D-030, per-tag layer → user value → per-category → operating point → 0.5; clearing restores the artifact), `mcut` (filter ≥ 0.05, descending, midpoint of the largest gap, 0.5 fallback, first/highest gap on ties, common value when all equal), `ensemble_average` (arithmetic mean per tag over the models containing it, ascending-slug accumulation in float64, sources per tag, order-independent), `promote` (D-003 curve, c=0 identity, c=1 doubles below the knee, clamp to nextafter(1.0, 0.0) so never ≥ 1.0), `filter_negatives` (case-insensitive substring, `immune` skip), `apply_categories` (collection / mapping / None, extras included, unknown id raises), `order_and_cap` (D-016 bins, descending score, tie by tag name, cap; `max_tags=None` internal no cap, `clamp_max_tags` 10–300), `normalize_positives` / `validate_positives` (case-insensitive vocabulary spelling, rejected entries with messages + warnings), `effective_flags` (D-001 nearest ancestor-or-self per flag, POSIX relative paths, optional `root`), `evaluate_pipeline` (returns tags + recorded MCut cutoff) and `run_pipeline` (returns `list[TagResult]`). `ModelOutput` gained the optional `artifacts` field so re-filtering an `ImageResult` needs no decoder lookup.
- `scripts/pipeline_check.py`: for all 17 slugs, build the decoder from `models/<slug>/` metadata (no weights), decode the 6 recorded `.npy` rows with `apply_sigmoid=False`, run `run_pipeline` with a neutral request (`static_threshold=0.0`, all categories, `max_tags=None`, no lists), sort by `(-score, vocabulary index)` and compare the top-50 names + scores with the recorded `.json` (`|Δ| ≤ 1e-4`, same set); one line per model, exit 0 iff all 17 × 6 match; reports/skips a model whose metadata is absent; `--models`, `--handoff`, `--slug`.
- Tests: `tests/test_mcut.py` (8), `tests/test_ensemble.py` (12), `tests/test_promotion.py` (15), `tests/test_order.py` (10), `tests/test_pipeline.py` (16), `tests/test_immunity.py` (12), `tests/pipeline_helpers.py`, plus 4 new tests in `tests/test_thresholds.py` (30 total; user override / clearing, `resolve_thresholds` vector, ModelOutput artifacts). All use tiny hand-made vectors; the default run never loads weights.
- **D-033 (proposed):** the merged `TagResult.category` (and vocabulary spelling) comes from the first active model in ascending slug order whose vocabulary contains the tag, with `sources` in the same order — the 17 vocabularies disagree for 4,470 shared tags (`asian` general vs meta, `chocobo` general vs character, `doctor_(arknights)` character vs general). The rule is independent of `per_model` insertion order so concurrent/serial schedules cannot change a row; awaits the user's review.
- Live evidence: `python scripts/pipeline_check.py` → **17/17 models, 102/102 fixtures reproduced, max |Δ| 5.00e-07, exit 0** (12.6 s, metadata only — no weights); `pytest` → **441 passed, 9 skipped** in ~17 s (no weights; the 9 skips are the opt-in weight tests); `python scripts/sync_model_specs.py --check` → OK (22 files); `git diff -- booru_taggers_abstraction_layer_handoff` → 0 lines.
- Findings recorded in `LEARNINGS.md` (5 bullets): the 4,470 differing categories + D-033, the promotion cap/c=0/float64 asymptote, MCut float tie-breaks, the 17/17 recorded-top-50 replay, and the `ModelOutput.artifacts` field.

**Files touched.** `src/booru_dataset_tagger/core/pipeline.py`, `scripts/pipeline_check.py`, `tests/{pipeline_helpers,test_mcut,test_ensemble,test_promotion,test_order,test_pipeline,test_immunity,test_thresholds}.py`, `plan/07_inference_core.md` (all 12 boxes ticked, DONE), `PLAN.md`, `DESIGN.md` §4.2–§4.8/§5/§13/§14, `DECISION_LOG.md` (D-033 proposed), `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched; `models/` untouched.

**Open questions.** D-033 (`proposed`) — the merged-tag category rule when model vocabularies disagree; everything else follows the SPEC/DESIGN/D-001/D-003/D-005/D-016/D-017/D-030.

**First step for the next session.** Review/confirm D-033, then start subplan 08 (`plan/08_hardware_devices.md`) — device detection, placement, budgets, batching, scheduling.

**Follow-up (2026-12-27, same chat).** The user approved D-033 (merged-tag category rule: first active model in ascending slug order). `DECISION_LOG.md` D-033 is now `accepted`; the *proposed* markers were dropped in `DESIGN.md` §4.2, `LEARNINGS.md`, `PLAN.md` and `plan/07_inference_core.md`. The subplan 07 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan07.md` and the subplan 08 prompt written to `NEXT_CHAT_PROMPT.md`. No code changed.

---

## Session 9 — 2026-12-27 — subplan 08: hardware (device probe, placement, budgets, batching, scheduling)

**Goal.** Execute `plan/08_hardware_devices.md` end to end: the hardware layer of `DESIGN.md` §6 — an injectable device probe (D-025), the ordered device list and its D-021 config shape, the 20/30 placement suggestions, the ONNX Runtime provider list and torch `.to(device)`, the RAM/VRAM budget checks and the activation-share formula, the per-model batch-size clamp (D-008), concurrent vs serial schedules (data only; locks are subplan 09), experimental AMD behind a flag (D-004), `scripts/device_check.py`, and `tests/test_devices.py` — with the GPU paths marked **untested here**.

**What was asked.** Follow the subplan checklist and session rules: tick every box only with evidence, append start/end entries to `tracking.md`, update `PLAN.md` and the subplan `Status:` lines, add a `SESSIONS.md` entry, update `DESIGN.md` §6/§14 and `LEARNINGS.md`, never edit the handoff, never echo tokens, no network, no code outside subplan 08, and add a `DECISION_LOG.md` (`proposed`) entry if something is ambiguous.

**What was done.**
- `core/devices.py` (pure Python; no Qt, no weights; torch / onnxruntime / psutil imported lazily inside `SystemDeviceProbe`, guarded by a subprocess import test):
  - Probe: `GpuInfo(index, name, vram_total_mb, vram_free_mb, kind)`, `ProbeResult(cpu_logical, cpu_physical, ram_total_mb, ram_available_mb, gpus, ort_providers)`, `DeviceProbe` protocol, `SystemDeviceProbe` / `probe_system()`. NVIDIA GPUs via `torch.cuda` → `pynvml` → `nvidia-smi` (5 s subprocess timeout, `parse_nvidia_smi_output`); AMD as their own kinds — ROCm from `torch.version.hip` / `ROCMExecutionProvider`, DirectML from `DmlExecutionProvider`; ORT providers via `onnxruntime.get_available_providers()`; every failure degrades to empty/zero, never raises or hangs. `cpu_threads_default` = physical cores, falling back to logical (SPEC §1.2).
  - Device list: `DeviceEntry(id, kind, name, vram_mb, vram_free_mb, enabled, priority, available, experimental, index)` + `DeviceList`; `cpu` always present, `cuda:N` / `rocm:N` / `directml:N` entries; `to_config()` emits the D-021 shape `[{"id", "enabled", "priority"}, ...]` in list order; `from_config(entries, probe, experimental_amd=False)` keeps configured-but-undetected ids with `available=False` (never dropped), appends detected-but-unconfigured devices, hides AMD entries while the flag is off.
  - Placement: `suggest_placement(slug, device_list)` reuses `registry.suggested_device` (20/30 rule): `cpu` → `["cpu"]`; `either` → `["cpu", *enabled GPUs]`; `gpu` → `[*enabled GPUs, "cpu"]`; no enabled GPU → `["cpu"]`. `resolve_device(preference, device_list)` picks the first enabled + available device, falling back to `"cpu"`.
  - ORT providers: `build_ort_providers(device_id, probe, experimental_amd=False)` → list of `(name, options)` tuples with `{"device_id": n}` per GPU provider, always ending in `("CPUExecutionProvider", {})`; CUDA maps TensorRT (when available) → CUDA → CPU; CPU → `[("CPUExecutionProvider", {})]`; AMD providers only with the flag; unknown providers (Azure) ignored.
  - Budgets: `estimated_peak_mb(slug, batch)` = `runtime.peak_rss_mb + max(0, runtime.peak_rss_mb − loader.peak_rss_mb) × (batch − 1)` (weights share = measured `loader.peak_rss_mb`, not `size_gb × 1024`); `activation_share_mb`, `weights_estimate_mb`; `budget_check(slug, device_id, batch, *, ram_budget_mb, device_list, probe)` → `BudgetCheck(slug, device_id, batch_size, estimated_mb, limit_mb, available_mb, status, message)`; CPU: budget = `ram_budget_mb` (warn), available RAM = ceiling (refuse); GPU: budget = free VRAM (warn), total VRAM = ceiling (refuse); unavailable/disabled/unknown device refused; unknown RAM/VRAM warns.
  - Batch size: `clamp_batch_size(slug, device_id, requested, ...)` — largest size ≤ requested whose `budget_check` is `ok` (binary search), never below 1; `batching.supported == False` → 1.
  - Scheduling: `schedule(placement_map, device_list, mode="concurrent"|"serial")` → `SchedulePlan(mode, groups)` of `ScheduleGroup(device_id, models)` / `ScheduledModel(slug, device_id)`; concurrent = one group per device (device-list order, models by slug), serial = one queue in slug order with pins; no locks (subplan 09).
  - Experimental AMD: `AmdBugReport`, `ExperimentalAmdLoadError`, `default_amd_bug_report_hook`, `handle_load_failure(slug, device_id, error, *, device_list, hook=None)` — calls the hook and raises on an experimental AMD device (no silent CPU fallback); re-raises unchanged for other devices.
- Torch `.to(device)` pass-through: `TimmBackend` / `TransformersTrustRemoteCodeBackend` gained `device: str = "cpu"` (`model.to(device)` at `load()`, input `.to(device)` in `predict_batch()`, output back on CPU); `create_backend(..., device=...)`, `build_adapter(..., device=...)`, `build_all(..., device=...)`; `OnnxBackend` accepts the `(name, options)` provider tuples unchanged.
- `scripts/device_check.py`: live probe report — CPU logical/physical, RAM, GPUs, ORT providers, device list with `experimental_amd` off and on, placement for all 17 models; exit 0.
- Tests: `tests/test_devices.py` (43 tests: fake probes CPU-only / two CUDA / ROCm / DirectML; config shape and round-trip; placement table; ORT mapping; budgets; clamp; schedule + identical merged results with fake backends; experimental AMD; lazy-import guard) + `tests/test_factory.py` (device pass-through), `tests/test_backends.py` (default device + fake torch/timm/transformers `.to(device)` test), `tests/test_adapters.py` (`build_adapter(..., device=...)`).
- Live evidence: `python scripts/device_check.py` → `cpu_logical: 12`, `cpu_physical: 6`, `default_cpu_threads: 6`, `ram_total: 96135 MB (93.9 GB)`, `ort_providers: AzureExecutionProvider, CPUExecutionProvider`, `gpus: none`, device lists identical with `experimental_amd` off/on, all 17 placements `['cpu']`, exit 0; `pytest` → **488 passed, 9 skipped** in ~17 s (no weights; 441 + 47 new); `sync_model_specs.py --check` → OK (22 files); `git diff -- booru_taggers_abstraction_layer_handoff` → 0 lines.
- **D-034 (proposed):** the `either` placement list shape — `["cpu", *enabled GPUs]` (CPU preselected, one `"cpu"`), `gpu` → `[*enabled GPUs, "cpu"]`; the prompt's "every list ends in `"cpu"`" cannot hold for a CPU-first list without duplicating `"cpu"`. Awaits the user's review.
- Findings recorded in `LEARNINGS.md` (7 bullets): the CPU-thread default discrepancy (SPEC physical 6 vs 12 threads measured / `os.cpu_count()`), the quiet probe degradation on this box, the `loader.peak_rss_mb` budget formula and activation-share range, the provider tuple shape/order, the device-list config semantics, the `either` list shape (D-034), the additive torch `.to(device)` pass-through.

**Files touched.** `src/booru_dataset_tagger/core/devices.py`, `src/booru_dataset_tagger/core/backends/{onnx_backend,timm_backend,transformers_backend,factory}.py`, `src/booru_dataset_tagger/core/adapters.py`, `scripts/device_check.py`, `tests/{test_devices,test_factory,test_backends,test_adapters}.py`, `plan/08_hardware_devices.md` (all 9 boxes ticked, DONE), `PLAN.md`, `DESIGN.md` §3.2/§6/§8/§14, `DECISION_LOG.md` (D-034 proposed), `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`; handoff untouched; `models/` untouched.

**Open questions.** D-034 (`proposed`) — the `either` placement list shape; everything else follows SPEC/DESIGN/D-004/D-008/D-021/D-025/D-027.

**First step for the next session.** Review/confirm D-034, then start subplan 09 (`plan/09_engine_worker.md`) — `InferenceEngine` + `TaggerWorker`, per-device locks, progress and cancellation.

**Follow-up (2026-12-27, same chat).** The user confirmed **D-034** (`either` placement list shape: `["cpu", *enabled GPUs]`, CPU preselected, one `"cpu"`; `gpu` → `[*enabled GPUs, "cpu"]`), **approved the CPU-thread default** (physical cores — leaves spare CPU for the rest of the system to stay responsive; the default adapts to any core count: physical from `psutil.cpu_count(logical=False)` when reported, logical fallback, never below 1 — a parametrized test now covers 12/6, 16/8, 8/4, 4/2, 2/1, 1/1, 8/None, 12/0), and **will do the manual GPU testing personally** (to report back). `DECISION_LOG.md` D-034 is now `accepted`; the *proposed* markers were dropped in `DESIGN.md` §6, `LEARNINGS.md`, `PLAN.md` and `plan/08_hardware_devices.md`. The subplan 08 prompt was archived to `old/NEXT_CHAT_PROMPT_subplan08.md` and the subplan 09 prompt written to `NEXT_CHAT_PROMPT.md`. `pytest` → **495 passed, 9 skipped** (the parametrized core-count test added 7 cases to `tests/test_devices.py`: 50 tests there). No code change outside the test.
