# 04 — P3: probe harness & spec-card schema

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 01. **Blocks:** 05–08.

## Goal
One generic harness that takes a `slug`, loads the model from `models/<slug>/` (offline), runs the fixtures,
probes the output semantics, and writes `reports/specs/<slug>.json` + `reports/outputs/<slug>.json`.

## Deliverables
1. `scripts/preprocess_lib.py` — PIL/numpy only (no `dghs-imgutils`):
   `load_rgb(path)` (RGBA composite on white), `pad_to_square(img, color)`, `letterbox_to_size(img, (H,W), interpolation, color)`,
   `rgb_to_bgr(arr)`, `to_nchw / to_nhwc`, `parse_preprocess_json(json_dict) -> callable` (maps JSON ops to transforms; implement `PadToSize` manually; record unknown ops).
2. `scripts/probe_model.py` — `--slug <slug> [--timeout 600] [--fixtures 01,02] [--no-embed]`. Runs one model in a subprocess, `torch.set_num_threads(12)`, inference_mode, writes the spec card.
3. `scripts/run_all.py` — `--group A|B|C` or `--slugs ...`: loops, subprocess + timeout (600 s; 1800 s for huge), continues on failure, appends a line per model.

## Spec card schema v1 (`reports/specs/<slug>.json`)
```json
{
  "schema": "tagger_spec/v1",
  "slug": "", "repo": "", "group_guide": "", "license": "", "gated": false,
  "revision": "<sha>", "local_dir": "models/<slug>", "size_gb": 0.0,
  "files": {"weights": [], "config": [], "preprocess": [], "tags": [], "readme": "", "code": [], "extra": []},
  "loader": {"framework": "timm|onnxruntime|transformers|custom", "strategy": "", "arch": "",
             "weights_file": "", "custom_code": false, "load_seconds": 0.0, "n_params": 0,
             "dtype": "float32", "peak_rss_mb": 0},
  "preprocess": {"source_of_truth": "", "resize_mode": "pad_to_square_white|letterbox_pad_to_size|stretch|none",
                 "target_size": [0, 0], "interpolation": "", "pad_color": "", "alpha": "",
                 "channel_order": "RGB|BGR", "scale": "[0,1]|[0,255]", "mean": [], "std": [], "notes": ""},
  "input_tensor": {"name": "", "layout": "NCHW|NHWC", "shape": [null, 3, 448, 448], "dtype": "float32"},
  "output": {"names": [], "shape": [null, 0], "sigmoid_included": true, "n_classes": 0,
             "n_tags_metadata": 0, "observed_range": [0.0, 0.0]},
  "tags": {"file": "", "format": "csv|json", "columns": [], "n_tags": 0, "categories": {},
           "rating_tags": [{"index": 0, "name": ""}]},
  "embeddings": {"available": false, "method": "", "dim": 0, "verified": false},
  "batching": {"supported": false, "dynamic_batch": false, "max_abs_diff_batch2_vs_single": 0.0},
  "runtime": {"device": "cpu", "threads": 12, "dtype": "float32", "seconds_per_image": 0.0, "peak_rss_mb": 0},
  "outputs": {"01_portrait.png": {"top": [["tag", 0.0]], "ratings": {}, "n_above_0.5": 0}},
  "parity": {},
  "gotchas": [], "open_questions": []
}
```
Fill what applies; unknown -> `null` and add a line to `gotchas` explaining why.

## Probe sequence inside `probe_model.py`
1. Discover files in `models/<slug>/` (roles).
2. Try loader strategies in order (framework-specific order is in subplans 05–08); record winner, load time, n_params, peak RSS (`resource.getrusage(RUSAGE_SELF).ru_maxrss`).
3. Build the preprocessing from the source of truth; run all fixtures (batch=1).
4. Output semantics: check range (`[0,1]` and not summing to 1 => sigmoid already included; values outside => logits); compare `n_classes` vs `n_tags_metadata`.
5. Embedding probe: timm -> `model.forward_head(model.forward_features(x), pre_logits=True)`; ONNX -> list `session.get_outputs()`; record dim.
6. Batching: batch of 2 vs two singles -> `max_abs_diff` (tolerance 1e-5).
7. Channel-order / scale sanity: run fixture 01 with RGB and BGR (and `[0,1]` vs `[0,255]` where applicable); record mean top-1 confidence for each; note which matches the documented spec.
8. Write `reports/specs/<slug>.json` + `reports/outputs/<slug>.json` (top-50 per fixture + stats; full arrays only if < 50 MB as `.npy`).

## Acceptance
- [ ] Harness runs end-to-end on `wd-vit-v3` (ONNX path) and `animetimm-swinv2-base-256` (timm path)
- [ ] Both spec cards validate against the schema above (all top-level keys present)
- [ ] STATUS: 04 DONE appended + §6 table flipped
