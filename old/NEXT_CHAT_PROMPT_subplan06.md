# Booru Dataset Tagger — session 7: execute subplan 06 (abstraction layer: decoders, thresholds, embeddings, adapters)

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. Subplans 01 (project skeleton), 02 (model spec registry), 03 (model library: storage, smart inspection, validation), 04 (model downloads: gated, resumable, verified) and 05 (abstraction layer: preprocessing, layout, backends) are **DONE** and pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`). This chat executes **subplan 06** of the build plan: the raw-output → probabilities half of the abstraction layer — the five decoders, the threshold artifacts and their resolution, embeddings, and the 17-row adapter registry. Nothing else — subplans 07…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). Read §1.2 *Decoding, thresholds and MCut*, *Exports* (the embeddings schema), *Positive tag promotion* (context: thresholds apply after ensemble + promotion; MCut itself is subplan 07) |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (01–05 `DONE`, 11 `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/06_abstraction_decoders_embeddings.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/01…05_*.md` | finished subplans (reference; all boxes ticked) |
| `plan/07…16_*.md` | the other 10 work packages (later chats) |
| `DESIGN.md` | how it is built: package layout (§2), model facts (§3.1), **`TagDecoder` (§3.4), `EmbeddingCapability` (§3.5)**, the ensemble average (§4.2), **threshold resolution (§4.3)**, result objects (§4.8), §14 implementation status |
| `DECISION_LOG.md` | ADR log — D-001…D-032, all `accepted`; read **D-005** (calibrated thresholds per model × category), **D-016** (canonical category ids/order), **D-017** (ensemble mean), **D-019** (embeddings strategy), **D-024** (parity tolerance), **D-029** (cl-tagger-v2 calibration table: parsed, not applied), **D-030** (threshold precedence), **D-014** (stdlib `csv`, no pandas) |
| `LEARNINGS.md` | durable findings + gotchas (the per-model sigmoid policy, rating indices, threshold artifacts, cl-tagger-v2 calibration, embeddings per model, the subplan-05 bullets) |
| `SESSIONS.md` | one entry per chat (session 6 = subplan 05) |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive, phase-2 prompt, archived subplan 01–05 prompts (`NEXT_CHAT_PROMPT_subplan05.md` is the previous prompt) |
| `src/booru_dataset_tagger/core/interfaces.py` | subplan 05: runtime-checkable `TaggerBackend` (slug, output_kind, n_classes, `load(local_dir, spec)`, `predict_batch(batch)` → `[B, n_classes]` float32, `close()`) and `Preprocessor` protocols; re-exports `LayoutAdapter` |
| `core/preprocess.py` | subplan 05: `load_image`, alpha policies, the five resize modes, `PreprocessJsonAdapter` (animetimm `preprocess.json`), `build_preprocessor(spec, local_dir)` → raw `float32` HWC `(H, W, 3)` in `[0, 255]` |
| `core/layout.py` | subplan 05: `LayoutAdapter.from_spec(spec)`, `apply()` — channel order, scale, mean/std, NCHW/NHWC (the 5 WD v3 slugs are NHWC, the other 12 NCHW) |
| `core/backends/` | subplan 05: `OnnxBackend`, `TimmBackend`, `TransformersTrustRemoteCodeBackend`, `common.weights_path`, `factory.create_backend(slug\|spec, threads=, providers=)`; runtimes imported lazily inside `load()` |
| `core/{model_specs,registry,categories}.py` | subplan 02: `ModelSpec` (typed spec card: `tags` → `TagSpec` with `file`, `format`, `columns`, `n_tags`, `categories`, `category_map`, `category_order`, `rating_tags`, `rating_indices`, `thresholds` → `ThresholdSpec` with `file`, `category_thresholds`, `per_category`, `per_tag_threshold_column`, `per_tag_threshold_range`, `per_tag_threshold_mean`, `macro_f1_optimal`, `micro_f1_optimal`, `profiles`, `recommended_single_threshold`; `embeddings` → `EmbeddingSpec(available, method, dim, verified, l2_norm_per_fixture)`; `output_kind`), `MODEL_REGISTRY` (17), `get(slug)`, `all_slugs()`; `map_category()` / `map_categories()` / `ordered_category_ids()` (D-016) |
| `core/model_store.py`, `core/download.py` | subplans 03/04 — **don't touch**; `ModelStore(root).inspect()` → `ready`/`incomplete`/`invalid`; `read_n_tags(path, tag_format)` exists for the 5 metadata formats |
| `src/booru_dataset_tagger/data/` | bundled spec cards (`specs/*.json`), `models.yaml`, `cpu_profile.json`, `hf_inventory.json`, `download_manifest.json`, `batching_check.json`, `INDEX.json` (22 files; `scripts/sync_model_specs.py --check` must stay OK) |
| `models/` | **the 17 repos are on disk (65.4 GB, `models/<slug>/`, `ModelStore(models).inspect()` → `ready=17`)** — this chat reads the tag/threshold metadata files from here; **gitignored** — never commit weights |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation — **read-only evidence, never edit**. Read `docs/abstraction_layer_findings.md` §2 (capability matrix) and **§4 (the 17-row per-model adapter assignment — the target for `core/adapters.py`)**, `docs/model_matrix.md` (the table `scripts/capability_check.py` compares against), `docs/model_cards/<slug>.md`, `reports/specs/*.json` (`tags`, `embeddings`, `output`), `scripts/probe_model.py` (how tags / thresholds / embeddings were measured: `_read_tags_*`, the embedding blocks, the WD v3 torch path) |
| `scripts/load_check.py` | subplan 05 CLI (has a minimal `read_tag_names` for its top-1 print — the new decoders supersede it; switch it over if you keep it working) |
| `tests/` | 284 collected: **278 passed + 6 skipped** (`@pytest.mark.weights` opt-in via `BDT_WEIGHT_TESTS=1`; `tests/conftest.py` skips them unless set) |
| `GITHUB_token.txt` | GitHub token for the push at the end only. Never echo, print, log or commit it |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM (~73 GB available) · no GPU (`torch.cuda.is_available() == False`) · **weights on disk in `models/`** (`ready=17`) · disk ~97 GB free · `.cache/` holds 265 GB of unrelated models — never touch it. Installed and verified: PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, torchvision 0.25.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0. The workspace is a git repository on `main` with remote `origin`; subplans 01–05 are committed and pushed (`91ff0b7` = subplan 05), and the working tree is clean at the start.

**`RLIMIT_CPU = 600 s` per process (soft = hard, not raisable).** With 12 threads that is ~55–70 s of wall time at full load. From `data/cpu_profile.json`: loading a giant costs 56–59 CPU-s and one image 89–110 CPU-s (eva-giant-560 110.4, vit-giantopt-siglip-384 88.6, pixai 154.7); the cheap models are wd-vit-v3 6.18, wd-swinv2-v3 7.98, camie 8.64, animetimm-caformer-b36 15.77, animetimm-swinv2-base-256 15.78. Consequences:
- the **default `pytest` run must stay fast and pass without weights** — subplan 06's unit tests must use synthetic metadata files in `tmp_path` (or skip when `models/<slug>/` is absent); any test that loads weights is `@pytest.mark.weights` (skipped unless `BDT_WEIGHT_TESTS=1`, as in subplan 05);
- **do not load many models inside one pytest process** — keep the opt-in weight tests to cheap models and a handful of fixtures (a few hundred CPU-s at most).

**Sandbox pip gotcha:** this environment sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`. Do **not** run a bare `pip install -e .` (see `LEARNINGS.md`). Subplan 06 needs no new packages.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/06_abstraction_decoders_embeddings.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §3.1 (model facts), **§3.4 (`TagDecoder`)**, **§3.5 (`EmbeddingCapability`)**, §4.2 (ensemble average), **§4.3 (threshold resolution, D-005/D-030)**, §4.8 (result objects), §2 (package layout), §14 (implementation status).
4. `DECISION_LOG.md` — D-005, D-016, D-017, D-019, D-024, D-029, D-030 (and D-014 for the no-pandas rule).
5. `SPEC.md` §1.2 *Decoding, thresholds and MCut* (the threshold-resolution prose), *Exports* (the embeddings JSON schema and the 13/17 list), *Positive tag promotion* (context only).
6. The tail of `tracking.md` (last ~60 lines), `SESSIONS.md` (session 6), and `LEARNINGS.md` (the model-behaviour and subplan-05 bullets).
7. The handoff evidence (read-only): `docs/abstraction_layer_findings.md` §2 (capability matrix: backend / embeddings / batching / thresholds / ratings per slug) and §4 (the per-model adapter assignment table — `core/adapters.py` must match it row for row), `docs/model_matrix.md`, `docs/model_cards/<slug>.md`, `reports/specs/*.json` (`tags`, `embeddings`, `output`), `scripts/probe_model.py` (`_read_tags_csv`, `_read_tags_cl_tagger`, `_read_tags_camie`, `_read_tags_pixai`, `_read_tags_cl_tagger_v2`; the embedding blocks around lines 649–672, 800–860 and 1205–1230).
8. The spec cards through the registry: `registry.get(slug).tags` (`file`, `format`, `columns`, `n_tags`, `categories`, `category_map`, `category_order`, `rating_tags`, `rating_indices`, `thresholds`, `categories_file`), `.embeddings`, `.output_kind`, `.n_classes`, `.raw`.
9. The real metadata files under `models/<slug>/` (formats differ per family): `selected_tags.csv` (+ `categories.json`, `thresholds.csv`), `cl_tagger_1_02/tag_mapping.json`, `camie-tagger-v2-metadata.json`, `full_validation_results.json`, `config.json`, `v2_01a/model_vocabulary.json`, `v2_01a/model_tag_metrics.npz`.

## What this chat must produce

Subplan 06, end to end:

- `core/decoders.py`: the `TagDecoder` protocol (names, categories, rating_indices, `decode(raw, *, apply_sigmoid)`, `threshold_artifacts()`) and the five implementations + a builder:
  - `SelectedTagsCsvDecoder` — animetimm ×6, WD v3 ×5, ashen, danbooru (13 models): `selected_tags.csv` read with the stdlib `csv` module (no pandas, D-014); the `category` column holds integer codes (0/4/9; danbooru 0 only) mapped to canonical ids via `categories.json` / the card's `categories`; animetimm's extra `best_threshold` column is the per-tag layer.
  - `TagMappingJsonDecoder` — cl-tagger: `cl_tagger_1_02/tag_mapping.json` `{"<idx>": {"tag": ..., "category": ...}}`; labels like `Rating`/`General`/`Meta`/`Character`/`Copyright`/`Artist`/`Model`/`Quality`.
  - `CamieMetadataDecoder` — camie: `camie-tagger-v2-metadata.json` → `dataset_info.tag_mapping.idx_to_tag` + `tag_to_category`; 7 lowercase categories (artist/character/copyright/general/meta/rating/year); ratings 20–23 (`rating_general` … `rating_explicit`).
  - `PixaiConfigDecoder` — pixai: `config.json` `tags[]` + `tags_split` (`[["general", 15043], …]`, 6 categories incl. `style`); ratings 30873–30876 (`rating:s`, `rating:g`, `rating:q`, `rating:e`).
  - `ModelVocabularyJsonDecoder` — cl-tagger-v2: `v2_01a/model_vocabulary.json` (`idx_to_tag`, `tag_to_category`); ratings scattered (explicit 12672, general 15632, questionable 34491, sensitive 37462).
  - `decode(raw, *, apply_sigmoid)` → dense probabilities `[B, n_classes]` float32; sigmoid only when `apply_sigmoid` (the policy is `spec.output_kind == "logits"`; WD v3 ×5 and danbooru `model_prob.onnx` are `probs`).
  - `categories` is an `np.ndarray` of canonical category ids (D-016 via `core/categories.py::map_category`; an unknown label is an error, never a silent drop); `rating_indices` from the card's `tags.rating_tags` (verify the metadata's names at those indices agree).
  - a count mismatch between the metadata and `spec.n_tags` is a typed error naming slug + counts (the caller treats the model as `invalid`; not a crash).
- `core/thresholds.py`: `ThresholdArtifacts` + parsers for the five artifact kinds + `resolve()` implementing the D-030 chain (first match wins: (1) per-tag layer if enabled for the model and the tag has a value; (2) the user value for (model, category); (3) the artifact's per-category value; (4) the artifact's operating point; (5) 0.5; DESIGN §4.3 names the signature `thresholds.resolve(model, tag_index, user_values, per_tag_layer) -> float`):
  - animetimm: `thresholds.csv` (`category,name,alpha,threshold,f1,precision,recall`, category codes 0/4/9) per-category + per-tag `best_threshold` column in `selected_tags.csv`;
  - pixai: `config.json` `category_best_threshold` (general .17, character .27, copyright .24, style .15, meta .17, rating .41);
  - danbooru: no file — 0.38 macro-F1 (default) / 0.73 micro-F1 (preset), from the card;
  - camie: `full_validation_results.json` `results` rows (CATEGORY/PROFILE/THRESHOLD) — `MACRO OPT` 0.4918367 (default), `MICRO OPT` 0.6142857, `BALANCED` 0.6142857 (presets);
  - cl-tagger-v2: `v2_01a/model_tag_metrics.npz` — `best_thr` (108139,) float32, `tag_names` (object array → `allow_pickle=True`), `calibration_table` (108139, 100) float16 → **parsed and exposed, never applied** (D-029); check `tag_names` equals the vocabulary order;
  - no artifact: WD v3 ×5, ashen, cl-tagger → 0.5;
  - the per-tag layer is **on by default only for cl-tagger-v2** (it has no per-category artifact); animetimm's layer is optional (off by default) and when on it overrides the category value.
- `core/embeddings.py`: `EmbeddingCapability` protocol (`dim`, `extract(batch) -> [B, dim] float32`) and the four implementations:
  - `TimmEmbedding` — 6 animetimm + ashen: `forward_head(forward_features(x), pre_logits=True)`; dims 768 (caformer), 2816 (convnextv2-huge), 1024 (eva02-large-448), 1024 (swinv2-base-256), 1536 (vit-giantopt-siglip-384), 1408 (eva-giant-560), 1024 (ashen);
  - ONNX `embedding` output — the 3 animetimm models that ship `model.onnx` (caformer-b36, eva02-large-448, swinv2-base-256; graph outputs `embedding`, `logits`, `prediction`) when the ONNX session is the active backend;
  - lazy WD v3 torch — 5 WD v3: `timm.create_model(config.architecture, pretrained=False, num_classes=n, **config.model_args)` + `model.safetensors` + `strict=True`, loaded **only when embeddings are requested** and released afterwards (D-019); dims 1024 (4 models) / 768 (wd-vit-v3);
  - pixai head hook — forward hook on `model.head` input (1024-d; the recorded L2 norm on fixture 01 is **73.6176**);
  - none — danbooru, cl-tagger, camie, cl-tagger-v2 (4 models) → *no embeddings*, not an error. **13/17 have a capability.**
- `core/adapters.py`: `AdapterBundle` (slug, spec, backend, preprocessor, layout, decoder, embedding) and builders (`build_adapter(slug, local_dir=None)`, `build_all(...)` or similar) mirroring `docs/abstraction_layer_findings.md` §4 row for row for all 17 models (backend class, preprocessor type, layout fields, decoder class, embedding dim / none). Decide and document how an embedding capability attaches to a loaded model (the ONNX embedding output needs the session, the timm ones the model object, pixai the hook). Building a bundle must not load weights.
- `scripts/capability_check.py`: print the 17-row capability matrix (slug, group, backend, n_classes, output_kind, layout, rating indices, threshold kind, embeddings dim, batching) and compare it row by row against the handoff `docs/model_matrix.md` (parse its markdown table read-only); print the mismatches; exit 0 iff all 17 match.
- Tests: `tests/test_decoders.py`, `tests/test_thresholds.py`, `tests/test_embeddings.py`, `tests/test_adapters.py` — synthetic metadata in `tmp_path` for the default run (no weights), plus skip-if-absent checks on the real files; opt-in weight tests (`@pytest.mark.weights`, `BDT_WEIGHT_TESTS=1`) for embedding extraction on a few cheap models.
- Live evidence: `python scripts/capability_check.py` output (17 rows + match result) recorded in `tracking.md`.

## Traps to handle explicitly

- **Sigmoid policy is per model:** WD v3 ×5 ONNX and danbooru `model_prob.onnx` are `probs` — never sigmoid twice; the other 11 emit raw logits → sigmoid. `apply_sigmoid = (spec.output_kind == "logits")`; never infer it from the values.
- **Rating indices are never assumed** — read them from the metadata/card: 0–3 (animetimm, WD v3, ashen, cl-tagger), 20–23 (camie), 30873–30876 in **s/g/q/e** order (pixai), scattered (cl-tagger-v2: explicit 12672, general 15632, questionable 34491, sensitive 37462), none (danbooru).
- **Category labels differ per family** — animetimm/WD v3/ashen: codes 0/4/9 (`categories.json` / the card); cl-tagger: `Rating/General/Meta/Character/Copyright/Artist/Model/Quality`; camie: `artist/character/copyright/general/meta/rating/year`; pixai: `general/character/copyright/style/meta/rating`; cl-tagger-v2: `General/Quality/Rating/Character/Copyright/Meta`; danbooru: general only. Map with `core/categories.py::map_category`; an unknown label raises.
- **`n_tags` mismatch is an `invalid` model, not a crash** — raise a typed error naming the slug, the expected and the found count.
- **The 5 WD v3 slugs are NHWC** (not one model; 12 NCHW) — `LayoutAdapter.from_spec(spec)` already encodes it; the embedding path must respect it (below).
- **WD v3 embeddings need torch and a different tensor than the ONNX batch:** the ONNX input is NHWC BGR raw `[0, 255]`; the timm model needs **NCHW, BGR, `/255`, `(x − 0.5)/0.5`** (the repo `config.json` `pretrained_cfg.mean/std`) — convert from the batch (transpose + affine) and load `model.safetensors` with timm (`config.json` has `architecture`, `num_classes`, `model_args`), `strict=True`; release the torch model after extraction. Do **not** load torch for WD v3 inference.
- **animetimm ONNX embedding output** exists only for caformer-b36, eva02-large-448, swinv2-base-256 (`model.onnx` outputs `embedding`, `logits`, `prediction`); the other 3 have no ONNX at all.
- **pixai's hook**: `model.head` input is the MHAttnPool output (1024-d); the recorded L2 norm on fixture 01 is 73.6176 — a cheap check of the hook.
- **camie's main output is `refined_predictions`** (handled by `OnnxBackend` in subplan 05 — the decoder just decodes the `[B, 70527]` logits).
- **cl-tagger-v2 `model_tag_metrics.npz`**: `tag_names` is an object array → `np.load(..., allow_pickle=True)`; `calibration_table` (float16, [108139, 100]) is parsed/exposed but **not applied** (D-029); `tag_names` must match the vocabulary order.
- **animetimm `thresholds.csv`** category codes are 0/4/9 → map to canonical via `categories.json` / the card's `categories`.
- **pixai `config.json` is both the tag metadata and the threshold artifact** (`tags`, `tags_split`, `category_best_threshold`).
- **D-030 precedence** is per-tag layer → user value → per-category → operating point → 0.5 (first match wins); the per-tag layer default is on only for cl-tagger-v2; animetimm's is optional/off by default.
- **The default `pytest` run must not load weights** — build decoders/thresholds from synthetic metadata files in `tmp_path`; real-file checks skip when `models/<slug>/` is absent; weight-loading tests are `@pytest.mark.weights` + `BDT_WEIGHT_TESTS=1` (conftest already implements the skip).
- **RLIMIT_CPU = 600 s** — keep opt-in embedding tests to cheap models (e.g. animetimm-swinv2-base-256 15.8 CPU-s/img, wd-vit-v3 6.2 + a torch load, pixai 154.7 in its own process); do not load the giants for a check.
- **D-014:** stdlib `csv` for `selected_tags.csv` (21 columns × 12,476 rows for animetimm), no pandas at runtime.
- **Never edit `booru_taggers_abstraction_layer_handoff/`**; never touch `<workspace>/.cache/`; no network.
- Don't add bundled data files; if you do, extend `scripts/sync_model_specs.py` + `INDEX.json` + `tests/test_spec_drift.py` (`--check` must print OK).
- `models/` is gitignored — never commit weights; `scripts/load_check.py`'s `read_tag_names` is superseded by the decoders (switch it over or leave it, but keep `load_check.py` working).

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 06 → `WIP` at the start, `DONE` at the end), the master checklist line for 06, and the `Status:` line at the top of `plan/06_abstraction_decoders_embeddings.md` in the same session. Add a `SESSIONS.md` entry for this chat (session 7). Update `DESIGN.md` §14 row for decoders/thresholds/embeddings/adapters and §3.4/§3.5/§4.3 if the behaviour differs from the design.
- If something is ambiguous, add a `DECISION_LOG.md` entry (`proposed`) and ask — do not choose silently. If a durable finding emerges, add it to `LEARNINGS.md`.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence).
- **No network** — the weights are on disk; do not download anything and do not start subplan 07 or any other subplan.
- **Tokens:** `GITHUB_token.txt` is used for the push at the end only. Never echo, print, log, commit or paste it; never put a token in `.git/config`, in a remote URL or in a commit message. Use the transient credential helper: `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push origin main` — the file is read at push time, the token is not stored anywhere. `tests/test_no_secrets.py` proves no tracked file contains a token value.
- Keep all existing tests passing; do not modify the handoff tree; do not commit `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `.unsloth-packages/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.

## Commit / push notes

- Commit `core/decoders.py`, `core/thresholds.py`, `core/embeddings.py`, `core/adapters.py`, `scripts/capability_check.py`, the tests, and the updated docs (`PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/06_abstraction_decoders_embeddings.md`).
- The repo is **public**: check `git status` / `git ls-files` before pushing that no token and no large unrelated file is staged (no weights, no `models/`). The handoff directory is already tracked and must stay unchanged.
- Suggested commit message: `subplan 06: abstraction layer — decoders, thresholds, embeddings, adapters` (add a follow-up commit for checklist/status updates if you keep them separate).
- Push to `origin main` with the transient credential helper; verify with `git ls-remote origin`.

## Definition of done for this chat

- every `- [ ]` in `plan/06_abstraction_decoders_embeddings.md` ticked with evidence;
- `PLAN.md` row 06 = `DONE`, master checklist line for 06 ticked, subplan `Status:` line updated;
- all tests pass (subplans 01–05 + new subplan 06 tests) and the default `pytest` run does not load weights;
- `tracking.md` start + end entries, `SESSIONS.md` session 7 entry, `DESIGN.md` §14 row updated;
- `scripts/capability_check.py` output (17/17 matched against `docs/model_matrix.md`) recorded in `tracking.md`;
- the new commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 06; stop and report for the user's review.
