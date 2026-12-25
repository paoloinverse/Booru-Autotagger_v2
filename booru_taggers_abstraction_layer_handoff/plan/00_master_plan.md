# 00 — MASTER PLAN: verify & document the 17 booru taggers

Created: 2026-12-19 20:13 UTC. Status: COMPLETE (2026-12-20, subplan 10).
Authoritative manifest: `models.yaml` · Authoritative progress log: `tracking.md` (read the TAIL only).

## 0. How to use this plan across chats (handoff protocol)

1. **One chat per subplan.** Start a new chat with exactly this kind of prompt:

   > Read `plan/00_master_plan.md`, `plan/<NN_subplan>.md`, and ONLY the last ~60 lines of `tracking.md`.
   > Then execute the subplan. Append to `tracking.md` as you go (append-only, at the end). When finished,
   > flip the subplan status in the table in §6 of `plan/00_master_plan.md`.

2. Never read `tracking.md` from the top — it is append-only and grows; the tail is the state.
3. Every subplan is self-contained: goal, inputs, steps, outputs, acceptance checks, gotchas.
4. Facts flow one way: **measurements -> `reports/specs/<slug>.json` -> generated docs**. Never hand-edit generated docs; fix the JSON and regenerate.
5. If a step fails: record the exact error + what was tried in `tracking.md`, mark the model `blocked` in the spec card, continue. Do not stall the whole run on one model.

## 1. Goal and definition of done

For each of the 17 candidate booru taggers: (a) download the repo locally (`hf download --local-dir` equivalent,
including accessory files), (b) run inference on a small fixture set, (c) document **what it requires to run** and
**what it returns**, (d) feed the measurements into the framework grouping and the abstraction-layer design.

Done when:
- [x] 17/17 repos downloaded and verified under `models/<slug>/` (or documented blocker)
- [x] 17/17 spec cards `reports/specs/<slug>.json` (or documented blocker)
- [x] inference outputs recorded per loadable model in `reports/outputs/`
- [x] `docs/model_matrix.md` (17 rows), `docs/model_cards/<slug>.md` (17), `docs/abstraction_layer_findings.md`
- [x] `docs/environment.md`, `docs/test_log.md`
- [x] smoke test: 2 models re-run from the documented snippets only (subplan 10)
- [x] closing summary entry in `tracking.md`

## 2. Hard rules (all chats)

- **Token**: read `HF_token.txt` into an env var inside scripts only. Never echo it, never log it, never write it into reports/docs. Token = fine-grained read role (user `inverse2k1`).
- **Sandbox is CPU-only** (no GPU), 12 cores, 93 GB RAM. `torch.set_num_threads(12)`; `torch.inference_mode()`; one model per subprocess; default timeout 600 s, 1800 s for huge models (`animetimm-eva-giant-560`, `animetimm-vit-giantopt-siglip-384`, `animetimm-convnextv2-huge`, `pixai-tagger-v1`, `cl-tagger-v2`, `cl-tagger`).
- **Disk**: keep >= 40 GB free. Do NOT touch `.cache/` (258 GB of unrelated models). Set `HF_HOME=$PWD/.hf_home` for all HF commands so the session is isolated.
- **16 GB single-file cap**: recon max is 4.73 GB -> fine; the download script re-asserts before each repo.
- **Downloads** only via `hf download <repo> --local-dir models/<slug>` (resumable). No manual curl.
- **Don't tune preprocessing until tags look nice.** Record what the repo documents (source of truth), then the empirical check (confidence comparison), and flag discrepancies in `gotchas`.
- Record versions/commands in `docs/environment.md` and anomalies in `docs/test_log.md`.
- Default assumptions (proceed unless the user says otherwise): fixtures are SFW; models are kept after testing; `pip install` is allowed.

## 3. Current state (2026-12-19 20:13 UTC)

Done:
- Guide read (`tagger_framework_grouping_abstraction_guide.md`, 94 lines).
- Env probe: Python 3.13.12; torch 2.10.0+cu130 (cuda False); timm 1.0.28; safetensors 0.8.0; PIL 13.0.0; pandas 2.3.3; numpy 2.5.4; huggingface_hub / `hf` 1.33.0; **onnxruntime NOT installed**; 12 cores; 93 GB RAM; 157 GB free disk.
- `scripts/probe_repos.py` -> `recon/hf_inventory.json`: per-file inventory of all 17 repos + gating + HEAD access check.
- Access: 17/17 reachable (HEAD 200); 7 gated `auto` (6 animetimm + cl-tagger-v2); token works.
- Dirs exist: `models/ reports/ docs/ fixtures/ logs/ recon/ scripts/ plan/`.
- Plan files written (this file + subplans 01–10), `models.yaml`, `tracking.md`.

Not done: everything in subplans 01–10.

## 4. The 17 models (authoritative: `models.yaml`)

| slug | repo | grp | gated | GB | max file GB | primary weights |
|---|---|---|---|---|---|---|
| `animetimm-caformer-b36` | `animetimm/caformer_b36.dbv4-full` | A | auto | 1.61 | 0.54 | `model.safetensors` |
| `animetimm-convnextv2-huge` | `animetimm/convnextv2_huge.dbv4-full` | A | auto | 5.55 | 2.77 | `model.safetensors` |
| `animetimm-eva02-large-448` | `animetimm/eva02_large_patch14_448.dbv4-full` | A | auto | 3.81 | 1.27 | `model.safetensors` |
| `animetimm-swinv2-base-256` | `animetimm/swinv2_base_window8_256.dbv4-full` | A | auto | 1.27 | 0.47 | `model.safetensors` |
| `animetimm-vit-giantopt-siglip-384` | `animetimm/vit_giantopt_patch16_siglip_384.dbv4-full` | A | auto | 9.47 | 4.73 | `model.safetensors` |
| `animetimm-eva-giant-560` | `animetimm/eva_giant_patch14_560.dbv4-full` | A | auto | 8.25 | 4.12 | `model.safetensors` |
| `wd-eva02-large-v3` | `SmilingWolf/wd-eva02-large-tagger-v3` | A | no | 3.78 | 1.26 | `model.onnx` |
| `wd-vit-large-v3` | `SmilingWolf/wd-vit-large-tagger-v3` | A | no | 3.78 | 1.26 | `model.onnx` |
| `wd-swinv2-v3` | `SmilingWolf/wd-swinv2-tagger-v3` | A | no | 1.27 | 0.47 | `model.onnx` |
| `wd-convnext-v3` | `SmilingWolf/wd-convnext-tagger-v3` | A | no | 1.18 | 0.39 | `model.onnx` |
| `wd-vit-v3` | `SmilingWolf/wd-vit-tagger-v3` | A | no | 1.14 | 0.38 | `model.onnx` |
| `ashen-wd-eva02-2026-canary` | `ashen-sensored/wd-eva02-tagger-2026-canary` | A | no | 1.28 | 1.28 | `model.safetensors` |
| `danbooru-tagger-v1` | `Redstonexs/danbooru-tagger-v1` | B | no | 1.98 | 0.66 | `onnx/model.onnx` |
| `cl-tagger` | `cella110n/cl_tagger` | B | no | 8.43 | 1.43 | `cl_tagger_1_02/model.onnx` |
| `camie-tagger-v2` | `Camais03/camie-tagger-v2` | B | no | 1.70 | 0.79 | `camie-tagger-v2.onnx` |
| `pixai-tagger-v1` | `pixai-labs/pixai-tagger-v1.0` | C | no | 1.95 | 1.95 | `model.safetensors` |
| `cl-tagger-v2` | `cella110n/cl_tagger_v2` | C | auto | 8.97 | 2.21 | `v2_01a/model.onnx` |

Totals: 65.4 GB; 7 gated; largest single file 4.73 GB.

## 5. Recon findings that modify / extend the guide

1. **`cl-tagger-v2` is ONNX, not torch.** Repo `library=onnxruntime`; ships `v2_00` and `v2_01a`, each with `model.onnx` + external data `model.onnx.data`, an alternative `model_split_files/` packaging, `model_vocabulary.json`, `model_metadata.json`, `model_tag_metrics.npz`, `model_ood_ref.npz`. -> treat as **Group B** (subplan 07); the guide's "blocked by gate / SigLIP2 torch" note is superseded (verify preprocess: 384, mean=std=0.5).
2. **`pixai-tagger-v1` ships its pipeline in-repo**: `tagger_pipeline.py` + `config.json` (0.7 MB) + `preprocessor_config.json` + `model.safetensors` (1.95 GB); repo `library=transformers`. Subplan 08 must read `tagger_pipeline.py` first.
3. **animetimm** repos ship extra usable artifacts: `thresholds.csv` (per-tag thresholds!), `categories.json` (tag categories), `meta.json`, `metrics.json`, `config.json`, `preprocess.json`, `selected_tags.csv`, `sample.webp`, `README.md`; plus duplicate `pytorch_model.bin` and junk `events.out.tfevents.*`. `model.onnx` exists only for `caformer-b36`, `eva02-large-448`, `swinv2-base-256`.
4. **SmilingWolf WD v3** repos ship `model.onnx` + `model.safetensors` + `model.msgpack` (JAX duplicate, ~same size) + `config.json` + `sw_jax_cv_config.json` + `selected_tags.csv`.
5. **ashen-sensored canary**: `model.safetensors` only (no ONNX, no preprocess.json) + `config.json` + `export.json` + `selected_tags.csv` + `LICENSE`.
6. **danbooru-tagger-v1** ships two ONNX variants (`onnx/model.onnx`, `onnx/model_prob.onnx`) + `weights.fp16.pt` + `predict.py` + `ensemble.py` + `onnx/config.json`; `predict.py` is the preprocessing source of truth; base model = `wd-eva02-large-tagger-v3`.
7. **cl-tagger** ships 3 versions (`1_00`, `1_01`, `1_02`) x {`model.onnx`, `model_optimized.onnx`} + `tag_mapping.json` each -> canonical `1_02`, document all.
8. **camie-tagger-v2** ships `camie-tagger-v2.onnx` + `.safetensors` + `camie-tagger-v2-metadata.json` + `app/utils/{onnx_processing,image_processing,model_loader}.py` + `onnx_inference.py`; 127 files total incl. `game/` assets (ignore) and `training/` (ignore for inference).
9. Duplicate-format savings if disk gets tight (~17.5 GB): `pytorch_model.bin` (where safetensors exists), `model.msgpack`, `events.out.tfevents.*`. Default: download everything; exclude only on disk pressure.

## 6. Subplan index and status

| # | file | scope | depends on | status |
|---|---|---|---|---|
| 01 | `plan/01_p0_setup.md` | env + onnxruntime + manifest validation + `docs/environment.md` | — | DONE |
| 02 | `plan/02_p1_downloads.md` | download all 17 to `models/<slug>/`, verify, manifest | 01 | DONE |
| 03 | `plan/03_p2_fixtures.md` | build 6-image fixture set + provenance | — (parallel with 02) | DONE |
| 04 | `plan/04_p3_probe_harness.md` | spec-card schema + `preprocess_lib.py` + `probe_model.py` + `run_all.py` | 01 | DONE |
| 05 | `plan/05_p4a_animetimm.md` | 6 animetimm models (timm + preprocess.json + ONNX parity) | 02,03,04 | DONE |
| 06 | `plan/06_p4b_wd_v3.md` | 5 WD v3 + ashen canary (ONNX primary, torch parity) | 02,03,04 | DONE |
| 07 | `plan/07_p4c_group_b_onnx.md` | danbooru-tagger-v1, cl-tagger, camie, cl-tagger-v2 (ONNX) | 02,03,04 | DONE |
| 08 | `plan/08_p4d_group_c_pixai.md` | pixai-tagger-v1 (+ camie torch fallback only) | 02,03,04 | DONE |
| 09 | `plan/09_p5_docs.md` | matrix, cards, abstraction findings | 05–08 | DONE |
| 10 | `plan/10_p6_verify_close.md` | smoke test, completeness, cleanup, closing entry | 09 | DONE |

All §6 rows (01–10) are DONE as of 2026-12-20 11:25 UTC; §1 checklist fully ticked, no exceptions.

## 7. Artifact map

- `models.yaml` — manifest (17 entries) · `recon/hf_inventory.json` — raw repo inventory (source: HF API)
- `models/<slug>/` — local-dir downloads · `logs/<slug>.log` — per-model run logs
- `fixtures/images/*`, `fixtures/fixtures.json`, `fixtures/provenance.md`
- `reports/download_manifest.json` — per-repo download status
- `reports/specs/<slug>.json` — **the** machine-readable spec card (schema in subplan 04)
- `reports/outputs/<slug>.json` (+ `.npy` for big arrays) — raw inference outputs per fixture
- `scripts/probe_repos.py` (done) · `scripts/download_models.py` · `scripts/preprocess_lib.py` · `scripts/probe_model.py` · `scripts/run_all.py` · `scripts/make_reports.py`
- `docs/model_matrix.md` · `docs/model_cards/<slug>.md` · `docs/abstraction_layer_findings.md` · `docs/environment.md` · `docs/test_log.md`
- `plan/` — this plan · `tracking.md` — append-only log

## 8. Tracking protocol (`tracking.md`)

Append-only; new entries at the END; read the tail only. Entry template:

```
## [YYYY-MM-DD HH:MM UTC] <subplan>/<step> — <one-line summary>
- did: ...
- result: ...
- artifacts: ...
- next: ...
```

When a subplan completes, its last entry must say `STATUS: <subplan> DONE` and list anything left open.
