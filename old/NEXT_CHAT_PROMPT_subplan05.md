# Booru Dataset Tagger — session 6: execute subplan 05 (abstraction layer: preprocessing, layout, backends)

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. Subplans 01 (project skeleton), 02 (model spec registry), 03 (model library: storage, smart inspection, validation) and 04 (model downloads: gated, resumable, verified) are **DONE** and pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`). This chat executes **subplan 05** of the build plan: the image → tensor half of the abstraction layer and the three backend classes. Nothing else — subplans 06…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). Read §1.2 *Preprocessing and layout* and **Appendix A** (the legacy procedure — what **not** to do) |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (01–04 `DONE`, 12 `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/05_abstraction_preprocess_backends.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/01…04_*.md` | finished subplans (reference; all boxes ticked) |
| `plan/06…16_*.md` | the other 11 work packages (later chats) |
| `DESIGN.md` | how it is built: package layout (§2), model facts (§3.1), **`TaggerBackend` (§3.2), `Preprocessor` + `LayoutAdapter` (§3.3)**, decoders (§3.4), embeddings (§3.5), §14 implementation status |
| `DECISION_LOG.md` | ADR log — D-001…D-032, all `accepted`; read **D-014** (PIL+numpy preprocessing, no imgutils/OpenCV), **D-013** (package layout), **D-019** (embeddings strategy), **D-025** (no GPU here), **D-031** (ashen's signature) |
| `LEARNINGS.md` | durable findings + gotchas (the per-model sigmoid policy, alpha per recipe, NHWC only for WD v3, the seven recipes, `preprocess.json`, cl-tagger-v2 external data, pixai trust_remote_code, RLIMIT_CPU, sandbox pip gotcha, …) |
| `SESSIONS.md` | one entry per chat (session 5 = subplan 04) |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive, phase-2 prompt, archived subplan 01–04 prompts (`NEXT_CHAT_PROMPT_subplan04.md` is the previous prompt) |
| `src/booru_dataset_tagger/core/{model_specs,registry,categories}.py` | subplan 02: `ModelSpec` (typed spec card: `loader`, `preprocess`, `input_layout`, `output_kind`, `tags`, `embeddings`, `batching`, `runtime`), `MODEL_REGISTRY` (17), `get(slug)`, `all_slugs()`; `PreprocessSpec` fields: `resize_mode`, `target_size`, `interpolation`, `pad_color`, `alpha`, `channel_order`, `scale`, `mean`, `std`; `LoaderSpec`: `framework`, `strategy`, `arch`, `weights_file`, `custom_code`, … |
| `src/booru_dataset_tagger/core/model_store.py` | subplan 03: `ModelStore(root).inspect()` → `ready`/`incomplete`/`invalid`; `FAMILIES` (8 signatures), `read_n_tags`, `expected_file_sizes`, `size_within_tolerance` |
| `src/booru_dataset_tagger/core/download.py` | subplan 04: `download_model`, `verify_model`, `TokenSource`, manifest — **don't touch**; HTTP is the default transport (D-032) |
| `src/booru_dataset_tagger/data/` | bundled spec cards (`specs/*.json`), `models.yaml`, `cpu_profile.json`, `hf_inventory.json`, `download_manifest.json`, `batching_check.json`, `INDEX.json` (22 files; `scripts/sync_model_specs.py --check` must stay OK) |
| `models/` | **the 17 repos are on disk (65.4 GB, `models/<slug>/`, `ModelStore(models).inspect()` → `ready=17`)**, `models/download_manifest.json`; **gitignored** — never commit weights |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation — **read-only evidence, never edit**. Read `scripts/preprocess_lib.py`, `scripts/run_all.py`, `examples/smoke_wd-vit-v3.py`, `examples/smoke_animetimm-caformer-b36.py`, `docs/abstraction_layer_findings.md` §3, `docs/model_matrix.md`, `docs/model_cards/<slug>.md`, `reports/specs/*.json`, `docs/environment.md`, `docs/test_log.md` |
| `GITHUB_token.txt` | GitHub token for the push at the end only. Never echo, print, log or commit it (`HF_token.txt` is not needed this chat — no downloads) |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM (~73 GB available) · no GPU (`torch.cuda.is_available() == False`) · **weights on disk in `models/`** (`ready=17`) · disk 97 GB free · `.cache/` holds 265 GB of unrelated models — never touch it. Installed and verified: PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, safetensors 0.8.0, huggingface_hub 1.33.0, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2, pyyaml 6.0.4, pytest 9.2.0. The workspace is a git repository on `main` with remote `origin`; subplans 01–04 are committed and pushed, and the working tree is clean at the start.

**`RLIMIT_CPU = 600 s` per process (soft = hard, not raisable).** `ulimit -t` is 600 in this sandbox too: a process that burns 600 CPU-s is SIGKILLed (exit −9); with 12 threads that is ~55–70 s of wall time at full load. From `data/cpu_profile.json`: loading a giant costs 56–59 CPU-s and one image 89–110 CPU-s (eva-giant-560 110.4, vit-giantopt-siglip-384 88.6, pixai 154.7). Consequences:
- `scripts/load_check.py --all` must run **one model per subprocess** (like the handoff's `scripts/run_all.py`: per-model timeout 600 s, 1800 s for the huge slugs) and `torch.set_num_threads(12)` inside;
- **do not load all 17 models inside one pytest process** — the default `pytest` run must stay fast and pass without weights; weight-loading tests are opt-in (skip when `models/<slug>/` is absent, and/or behind a marker/env var or a subprocess).

**Sandbox pip gotcha:** this environment sets `PIP_IGNORE_INSTALLED=1` and `PIP_PREFIX=<workspace>/.unsloth-packages`. Do **not** run a bare `pip install -e .` — it ignores the measured studio packages and shadows them with newer versions (see `LEARNINGS.md`). Subplan 05 needs no new packages.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/05_abstraction_preprocess_backends.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §3.1 (model facts), §3.2 (`TaggerBackend` — the three backends and their notes), §3.3 (`Preprocessor` + `LayoutAdapter` — the recipes), §2 (package layout), §14 (implementation status).
4. `DECISION_LOG.md` D-014 (runtime dependency policy), D-013 (package layout), D-019 (embeddings — context for later), D-025 (GPU paths untested here), D-031 (ashen).
5. `SPEC.md` §1.2 *Preprocessing and layout* + **Appendix A** (the four contradictions: tensor-shape sniffing, one `/255` switch, always-white alpha, `cv2.resize(..., INTER_AREA)` — only Unicode-safe reading and RGB/BGR handling survive).
6. The tail of `tracking.md` (last ~60 lines), `SESSIONS.md` (session 5), and `LEARNINGS.md` (the preprocessing/model-behaviour bullets).
7. The handoff evidence (read-only): `scripts/preprocess_lib.py` (the reference semantics: `pad_to_size`, `resize`, `center_crop`, `to_tensor`, `normalize`, `convert_rgb`, `rescale`), `examples/smoke_wd-vit-v3.py`, `examples/smoke_animetimm-caformer-b36.py`, `docs/abstraction_layer_findings.md` §3 (interface proposal), `docs/model_matrix.md`, `docs/model_cards/<slug>.md`, `reports/specs/*.json` (`preprocess`, `input_tensor`, `loader`), `docs/environment.md`, `docs/test_log.md` (the RLIMIT/shards notes).
8. The spec cards through the registry: `registry.get(slug).preprocess` / `.input_layout` / `.loader` / `.output_kind` for all 17 slugs.

## What this chat must produce

Subplan 05, end to end:

- `core/interfaces.py`: `TaggerBackend` (slug, output_kind, n_classes, `load(local_dir, spec)`, `predict_batch(batch)`, `close()`), `Preprocessor` protocol (`target_size`, `__call__`), `LayoutAdapter` dataclass (layout, channel_order, scale, mean, std, `apply()`).
- `core/preprocess.py`: Unicode-safe loader (`path.read_bytes()` → `PIL.Image.open(io.BytesIO(...))`); alpha policies (`composite_on_white` for 15 recipes, `drop` for camie-tagger-v2 and cl-tagger-v2 — `convert('RGB')`); the five resize modes covering the seven measured recipes — `letterbox_pad_to_size` (animetimm, via `PreprocessJsonAdapter` from the repo's `preprocess.json`), `pad_to_square_white` (WD v3, danbooru, cl-tagger), `letterbox_aspect_preserve` with pad (124,116,104) (camie), `stretch` (cl-tagger-v2), `resize_then_center_pad` (pixai) — with per-model interpolation and pad colour from the spec card; `PreprocessJsonAdapter` parses the animetimm `preprocess.json` (not hardcoded).
- `core/layout.py`: `LayoutAdapter.apply()` (channel order, scale, mean/std, NCHW/NHWC).
- `core/backends/onnx_backend.py` (`ort.InferenceSession(<local_dir>/<weights_file>)`, external-data aware → cl-tagger-v2; CPU provider here), `timm_backend.py` (`timm.create_model(arch, pretrained=False, num_classes=n, ...)` + `safetensors.torch.load_file` + `load_state_dict(strict=True)`, `torch.inference_mode()`), `transformers_backend.py` (pixai: `AutoModel.from_pretrained(local_dir, trust_remote_code=True)` + `AutoImageProcessor` / the repo's `tagger_pipeline.py`), `factory.py` (`spec.loader.framework` → backend class).
- `scripts/load_check.py`: load each available model, run one fixture (`booru_taggers_abstraction_layer_handoff/fixtures/images/01_portrait.png`), print shape / top-1; `--all` (one subprocess per model), `--slug`, `--group`.
- Tests: `tests/test_interfaces.py`, `tests/test_preprocess.py` (golden pixels, Unicode path, RGBA alpha policy, the five modes), `tests/test_layout.py`, `tests/test_backends.py` (fake backend + weight-loading tests that skip when `models/` is absent / opt-in), `tests/test_factory.py`.
- Live evidence: `scripts/load_check.py --all` → 17/17 loaded and fixture 01 run; log in `tracking.md`.

## Traps to handle explicitly

- **Never infer preprocessing from the graph shape.** The legacy Appendix-A procedure is wrong on four counts; use the spec card's `preprocess` block (`registry.get(slug).preprocess`).
- **Alpha is per recipe:** 15 recipes composite RGBA onto white; camie-tagger-v2 and cl-tagger-v2 call `convert('RGB')` and drop alpha — do not "fix" them.
- **Only WD v3 is NHWC** (`[B,448,448,3]`); the other 16 are NCHW. Layout is independent of resize mode and channel order.
- **animetimm's `preprocess.json` is the source of truth** for its letterbox recipe — parse it (`PreprocessJsonAdapter`), don't hardcode.
- **cl-tagger-v2:** `v2_01a/model.onnx` + `model.onnx.data` (2.21 GB external data) — load from the local dir (`ort.InferenceSession(<local_dir>/<weights_file>)` resolves the data file); copying the graph alone breaks it. Its preprocessing is `stretch` 384 ±0.5 with alpha dropped (BGR).
- **pixai:** `trust_remote_code=True` + `tagger_pipeline.py` in the local dir; **no network** — load from `models/pixai-tagger-v1`; 154.67 CPU-s/img (load + 1 image ≈ 161 CPU-s — fits under 600 only in its own process).
- **RLIMIT_CPU = 600 s** (see above) — one model per subprocess in `load_check.py --all`; don't load all 17 inside one pytest process.
- **torch:** `torch.inference_mode()`, `torch.set_num_threads(12)`; peak RSS up to 9.9 GB (`animetimm-vit-giantopt-siglip-384`).
- **`models/` is gitignored** — never commit weights; tests must **skip** (not fail) when `models/<slug>/` is absent.
- **Weights layout** is `models/<slug>/` (subplan 04); `ModelStore(models).inspect()` → `ready=17`; `models/download_manifest.json` lists the verified files.
- **Never edit `booru_taggers_abstraction_layer_handoff/`**; never touch `<workspace>/.cache/`; no network needed this chat (don't download anything).
- Don't add bundled data files; if you do, extend `scripts/sync_model_specs.py` + `INDEX.json` + `tests/test_spec_drift.py` (`--check` must print OK).

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 05 → `WIP` at the start, `DONE` at the end), the master checklist line for 05, and the `Status:` line at the top of `plan/05_abstraction_preprocess_backends.md` in the same session. Add a `SESSIONS.md` entry for this chat. Update `DESIGN.md` §14 row for preprocessing/layout/backends and §3.2/§3.3 if the behaviour differs from the design.
- If something is ambiguous, add a `DECISION_LOG.md` entry (`proposed`) and ask — do not choose silently. If a durable finding emerges, add it to `LEARNINGS.md`.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence).
- **No network** — the weights are on disk; do not download anything and do not start subplan 06 or any other subplan.
- **Tokens:** `GITHUB_token.txt` is used for the push at the end only. Never echo, print, log, commit or paste it; never put a token in `.git/config`, in a remote URL or in a commit message. Use the transient credential helper: `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push origin main` — the file is read at push time, the token is not stored anywhere. `tests/test_no_secrets.py` proves no tracked file contains a token value.
- Keep all existing tests passing; do not modify the handoff tree; do not commit `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `.unsloth-packages/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.

## Commit / push notes

- Commit `core/interfaces.py`, `core/preprocess.py`, `core/layout.py`, `core/backends/*`, `scripts/load_check.py`, the tests, and the updated docs (`PLAN.md`, `DESIGN.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/05_abstraction_preprocess_backends.md`).
- The repo is **public**: check `git status` / `git ls-files` before pushing that no token and no large unrelated file is staged (no weights, no `models/`). The handoff directory is already tracked and must stay unchanged.
- Suggested commit message: `subplan 05: abstraction layer — preprocessing, layout, backends` (add a follow-up commit for checklist/status updates if you keep them separate).
- Push to `origin main` with the transient credential helper; verify with `git ls-remote origin`.

## Definition of done for this chat

- every `- [ ]` in `plan/05_abstraction_preprocess_backends.md` ticked with evidence;
- `PLAN.md` row 05 = `DONE`, master checklist line for 05 ticked, subplan `Status:` line updated;
- all tests pass (subplans 01–04 + new subplan 05 tests) and the default `pytest` run does not load weights;
- `tracking.md` start + end entries, `SESSIONS.md` session 6 entry, `DESIGN.md` §14 row updated;
- `scripts/load_check.py --all` evidence (17/17 loaded, fixture 01) recorded in `tracking.md`;
- the new commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 05; stop and report for the user's review.
