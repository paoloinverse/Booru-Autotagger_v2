# Booru tagger abstraction layer — handoff package

**What this is.** Measurements and documentation for 17 booru taggers, produced on a CPU-only
sandbox (12 threads), so another project can design the tagger abstraction layer without
re-downloading and re-probing everything first. Every model was downloaded locally, loaded,
preprocessed and run on a 6-image fixture set. The spec cards + recorded outputs are the raw
evidence; the generated docs summarise them.

**Status:** 17/17 repos downloaded and verified · 17/17 spec cards · 17/17 outputs (6 fixtures
each) · 0 blocked · 2-model smoke test re-run from the documented snippets passes · batching
measured on 17/17.

## Where to start

1. **`docs/abstraction_layer_findings.md`** — the design document: final A/B/C grouping (with
   corrections vs the guide), per-model capability matrix, interface proposal (`TaggerBackend`,
   `Preprocessor`, `LayoutAdapter`, `TagDecoder`, `EmbeddingCapability`), per-model adapter
   assignment, what the guide got right/wrong, measurement caveats.
2. **`docs/model_matrix.md`** — 17 models × 16 columns (loader, preprocess, input layout, output,
   tag metadata, embeddings, CPU cost, ONNX/torch parity, notes).
3. **`docs/model_cards/<slug>.md`** — one card per model: requirements (files / pip / custom
   code), copy-paste minimal run snippet, preprocessing spec, output semantics, observed top-10
   per fixture, gotchas / open questions.
4. **`reports/specs/<slug>.json`** — machine-readable spec cards (schema `tagger_spec/v1`,
   24 top-level keys). These are the source of truth the docs are generated from.
5. **`reports/outputs/<slug>.json` + `.npy`** — recorded outputs on the 6-image fixture set:
   top-50 tags + stats per fixture, plus the full probability matrix `[6, n_classes]` float32.

## Key findings at a glance

- **Final grouping:** A = 12 timm-compatible (6 animetimm + 5 WD v3 + ashen canary),
  B = 4 ONNX-only (danbooru-tagger-v1, cl-tagger, camie-tagger-v2, cl-tagger-v2 — the guide
  listed cl-tagger-v2 as C), C = 1 transformers `trust_remote_code` (pixai-tagger-v1).
- **`output_kind` matters:** WD v3 ONNX and danbooru `model_prob.onnx` include sigmoid; all other
  measured paths emit raw logits — the sigmoid policy must be per model.
- **Preprocessing is model-specific:** 7 distinct image→tensor recipes (letterbox+pad; pad-square
  white BGR [0,255]; pad-square BGR [-1,1]; pad-square BGR ±0.5; LANCZOS aspect 512 + pad
  (124,116,104) + ImageNet, alpha dropped; stretch 384 ±0.5, alpha dropped; pad-without-stretch
  1008 zero-pad ±0.5, alpha on white). Only WD v3 is NHWC; the rest are NCHW.
- **Rating tags are not uniform:** idx 0–3 (animetimm / WD v3 / ashen / cl-tagger), 20–23
  (camie), last 4 = 30873–30876 (pixai, order s/g/q/e), scattered (cl-tagger-v2), none
  (danbooru).
- **Thresholds come from 5 different artifacts** (none / 0.5 default; thresholds.csv + per-tag
  best_threshold; per-category config thresholds; global operating points; per-tag best_thr +
  calibration table) — a single global cutoff is wrong for 5 models.
- **Embeddings:** 13/17 expose embeddings (timm/transformers pre-logits; WD v3 only via torch
  weights; 3 animetimm ONNX graphs also expose an `embedding` output). The 4 ONNX-only Group B
  models do not.
- **Batching:** measured on 17/17 (ONNX diff 0.0 except cl-tagger-v2 1.9e-6; torch float32
  5.7e-6–1.8e-5). The two giant animetimm models were verified post-hoc with
  `scripts/check_batching.py` (see `reports/batching_check.json`).
- **CPU cost (12 threads):** 6.18 (wd-vit-v3) … 154.67 (pixai-tagger-v1) CPU-s/img; peak RSS up
  to 9.9 GB (animetimm-vit-giantopt-siglip-384). Full table: `reports/cpu_profile.json`.

## Package layout

```
docs/                       model_matrix.md · model_cards/ (17) · abstraction_layer_findings.md
                            environment.md · test_log.md
reports/specs/              <slug>.json ×17 — measured spec cards (tagger_spec/v1)
reports/outputs/            <slug>.json + <slug>.npy ×17 — recorded outputs on the 6 fixtures
reports/cpu_profile.json    CPU cost / RSS per model (built from the spec cards)
reports/download_manifest.json  per-repo download + verification status
reports/batching_check.json post-hoc batch-2 vs single check for the 2 giant animetimm models
scripts/                    probe_repos.py · download_models.py · build_fixtures.py ·
                            preprocess_lib.py · probe_model.py · run_all.py · merge_shards.py ·
                            check_batching.py · make_cpu_profile.py · make_reports.py
fixtures/                   images/ (6) · sources/ · fixtures.json · provenance.md
examples/                   the 2 card snippets verified in the final smoke test (+ recorded stdout)
plan/                       00_master_plan.md + subplans 01–10 (method + gotchas)
recon/hf_inventory.json     per-file HF API inventory of all 17 repos
logs/                       per-model download / probe logs (evidence)
models.yaml                 manifest of the 17 repos (repo, gated, size, primary weights)
tagger_framework_grouping_abstraction_guide.md   the guide this work verified
tracking.md                 append-only work log across all subplans
```

## Data formats

- **Spec card** (`reports/specs/<slug>.json`, schema `tagger_spec/v1`, 24 top-level keys):
  `schema`, `slug`, `repo`, `group_guide`, `license`, `gated`, `revision`, `local_dir`,
  `size_gb`, `files`, `loader`, `preprocess`, `input_tensor`, `output`, `tags`, `embeddings`,
  `batching`, `runtime`, `outputs`, `parity`, `gotchas`, `open_questions`, `probe_fixtures`,
  `generated`.
- **Outputs** (`reports/outputs/<slug>.json`): `fixtures[<name>]` → `top50` (list of
  `[tag, prob]`), `top1`, `ratings`, `n_above_0.5`, `n_above_0.3`, `max_prob`, `mean_prob`;
  top-level `postprocess`, `array_file`, `array_shape`, `array_dtype`, `array_note`.
- **Probability matrix** (`<slug>.npy`): `[6, n_classes]` float32, values in `[0,1]`; rows
  follow `fixtures/fixtures.json` order, columns follow the model's tag order (see `tags.file`
  in the spec card).
- **Fixtures:** `01_portrait.png` (768×1024 RGB), `02_landscape.png` (1024×768 RGB),
  `03_square.png` (512×512 RGB), `04_rgba.png` (640×640 RGBA), `05_tiny.png` (64×64 RGB),
  `06_grayscale.png` (512×512 L) — provenance + licenses in `fixtures/fixtures.json` /
  `fixtures/provenance.md`.

## Scripts (run from the package root; `ROOT = parent of scripts/`)

| script | what it does |
|---|---|
| `probe_repos.py` | HF API inventory of the 17 repos → `recon/hf_inventory.json` |
| `download_models.py` | `hf download <repo> --local-dir models/<slug>` + verification → `reports/download_manifest.json` (`--all`, `--group A`, `--slug`, `--verify-only`, `--exclude`) |
| `build_fixtures.py` | builds `fixtures/` from `fixtures/sources/` |
| `preprocess_lib.py` | PIL/numpy re-implementation of the preprocessing ops (WD pad/BGR, animetimm `preprocess.json` ops, …); imported by every card snippet; no `dghs-imgutils` needed |
| `probe_model.py` | one-model probe harness: per-family loaders/preprocessors, top-50 + npy, embeddings, batching, ONNX/torch parity, sanity variants; `--light` / `--shard` / `--no-batch` / `--no-sanity` for CPU-budget sharding |
| `run_all.py` | runs `probe_model.py` per model in subprocesses → `logs/<slug>.probe.log` |
| `merge_shards.py` | merges shard outputs into the canonical spec card / outputs |
| `check_batching.py` | post-hoc batch-of-2 vs two-singles check (raw logits) for one timm/animetimm model; used for the 2 giant animetimm models whose shard probes skipped batching |
| `make_cpu_profile.py` | builds `reports/cpu_profile.json` from the spec cards |
| `make_reports.py` | regenerates all 19 docs deterministically (`--check` verifies) |

`examples/smoke_wd-vit-v3.py` and `examples/smoke_animetimm-caformer-b36.py` are the exact
"Minimal run snippet" blocks from the two model cards; they were re-run verbatim from the repo
root in the final verification (ONNX and timm paths) and their stdout is recorded next to them.
They need `models/<slug>/` present plus the packages listed in the card / `docs/environment.md`.

## Environment

CPU-only, 12 cores, 93 GB RAM, Python 3.13.12. Exact package versions and conventions:
`docs/environment.md`. Key packages: `onnxruntime` 1.32.0 (CPUExecutionProvider), `torch`
2.10.0+cu130 (CPU), `timm` 1.0.28, `transformers` 5.5.4, `safetensors` 0.8.0, `pillow` 13.0.0,
`pandas` 2.3.3, `numpy` 2.5.5, `pyyaml` 6.0.4. `RLIMIT_CPU=600 s` per process forced sharding
for the expensive models (`docs/test_log.md`, `scripts/merge_shards.py`).

## Re-downloading models (not included)

Model weights are **not** in this package (~65 GB total). To fetch them again:

```bash
# 7 repos are gated (auto) — put a read token in HF_token.txt (never logged) or export HF_TOKEN
python scripts/probe_repos.py        # optional: refresh recon/hf_inventory.json
python scripts/download_models.py --all
python scripts/download_models.py --verify-only
```

`download_models.py` sets `HF_HOME=$PWD/.hf_home` and downloads to `models/<slug>/` via
`hf download` (resumable). Per-repo status/verification: `reports/download_manifest.json`.
Repos: `animetimm/*` (6, gated), `SmilingWolf/wd-*-tagger-v3` (5),
`ashen-sensored/wd-eva02-tagger-2026-canary`, `Redstonexs/danbooru-tagger-v1`,
`cella110n/cl_tagger`, `Camais03/camie-tagger-v2`, `pixai-labs/pixai-tagger-v1.0`,
`cella110n/cl_tagger_v2` (gated).

## Re-running the doc generation

```bash
python scripts/make_reports.py --check   # should print: OK: 19 generated docs are up to date
python scripts/make_reports.py           # regenerate docs from specs + models.yaml
```

## Not included / caveats

- No model weights, no `HF_token.txt`, no HF caches (`.hf_home/`, `.cache/`).
- Shard intermediates (`reports/{specs,outputs}/.parts/`) are omitted; the merged cards/outputs
  are canonical.
- Open measurement caveats are listed in `docs/abstraction_layer_findings.md` §6 (cl-tagger
  empirical preprocessing, camie alpha dropped, cl-tagger-v2 README/vocab mismatch, pixai weak
  channel/scale sanity, no-ONNX / ONNX-only parity gaps).
- Only 2 of the 17 card snippets were executed end-to-end in the final smoke test (one ONNX, one
  timm); all 17 snippets were syntax-checked and follow the same `preprocess_lib` pattern.
