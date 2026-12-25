# 07 — P4c: Group B ONNX models (4: 3 ONNX-first + cl-tagger-v2)

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 02, 03, 04. Requires `onnxruntime` from subplan 01.
**Slugs:** `danbooru-tagger-v1`, `cl-tagger`, `camie-tagger-v2`, `cl-tagger-v2`.

## Per-model notes

### `danbooru-tagger-v1` (Redstonexs)
- Files: `onnx/model.onnx`, `onnx/model_prob.onnx` (two variants), `onnx/config.json`, `weights.fp16.pt`, `predict.py`, `ensemble.py`, `selected_tags.csv`.
- **Read `predict.py` + `ensemble.py`** = preprocessing/postprocessing source of truth (input layout NCHW? BGR? 448? thresholds? ensemble weights?).
- Determine the difference `model.onnx` vs `model_prob.onnx` (logits vs probs) and which one `predict.py` uses; test both, record canonical.
- Base model = `wd-eva02-large-tagger-v3` (per repo tags) — note tag vocabulary similarity.

### `cl-tagger` (cella110n)
- Files: 3 versions `cl_tagger_1_00|1_01|1_02` x {`model.onnx`, `model_optimized.onnx`} + `tag_mapping.json` each. Canonical = **1_02**; document all.
- Read `README.md` for preprocessing (resolution, mean/std, layout, dynamic batch).
- Inspect `tag_mapping.json` schema (keys, categories, id->tag direction).
- Check dynamic batch axis; check whether output includes sigmoid.

### `camie-tagger-v2` (Camais03)
- Files: `camie-tagger-v2.onnx`, `camie-tagger-v2.safetensors`, `camie-tagger-v2-metadata.json`, `app/utils/onnx_processing.py`, `app/utils/image_processing.py`, `app/utils/model_loader.py`, `onnx_inference.py`.
- **Read `app/utils/*.py`** = preprocessing source of truth (NCHW RGB; input size; normalization; tag refinement head?).
- Inspect metadata json: tags, categories, thresholds.
- Torch path needs repo code — NOT required; note only.

### `cl-tagger-v2` (cella110n) — gated (auto), ONNX (this is a guide correction)
- Files: `v2_00/`, `v2_01a/` each with `model.onnx` + `model.onnx.data` (external data), `model_split_files/` (alt packaging + `manifest.json`), `model_vocabulary.json`, `model_metadata.json`, `model_tag_metrics.npz`, `model_ood_ref.npz`; `README.md`, `LICENSE.md`.
- Canonical = **v2_01a**. Confirm onnxruntime loads `model.onnx` with its external `.data` from the local dir (no network).
- Read `README.md` for preprocessing: expect SigLIP2-style 384x384, mean=std=0.5 (verify).
- Document `model_vocabulary.json` schema (tags), `model_metadata.json` (thresholds?), `model_tag_metrics.npz` keys, `model_ood_ref.npz` purpose.
- Record whether the split-files packaging is equivalent (document, don't need to load it).

## Acceptance
- [ ] 4 spec cards + outputs written
- [ ] canonical weight file per model recorded
- [ ] preprocessing source-of-truth (repo code / README) recorded with file path
- [ ] cl-tagger-v2 confirmed ONNX-loadable -> group change C->B noted in spec `gotchas` and later in docs
- [ ] STATUS: 07 DONE appended + §6 table flipped
