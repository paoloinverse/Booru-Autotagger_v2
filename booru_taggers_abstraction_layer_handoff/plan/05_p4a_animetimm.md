# 05 — P4a: animetimm (6 models, PyTorch + timm)

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 02 (downloads), 03 (fixtures), 04 (harness).
**Slugs:** `animetimm-caformer-b36`, `animetimm-convnextv2-huge`, `animetimm-eva02-large-448`, `animetimm-swinv2-base-256`, `animetimm-vit-giantopt-siglip-384`, `animetimm-eva-giant-560`.

## Files to expect in `models/<slug>/`
`model.safetensors` (primary), `pytorch_model.bin` (dup, ignore), `model.onnx` (only caformer-b36, eva02-large-448, swinv2-base-256),
`config.json`, `preprocess.json`, `selected_tags.csv`, `thresholds.csv`, `categories.json`, `meta.json`, `metrics.json`, `README.md`, `sample.webp`, tfevents (junk).

## Loader (primary: local timm, no network)
1. Read `config.json`; find the architecture string (check keys `architecture` / `model_name` / `pretrained_cfg`).
2. `n = len(selected_tags.csv)` (cross-check vs `config.json` num_classes if present).
3. `model = timm.create_model(arch, pretrained=False, num_classes=n)`; load `model.safetensors` with `safetensors.torch.load_file`; inspect key prefixes (strip if needed); `load_state_dict(strict=True)`; `.eval()`.
4. Fallback only if local load fails: `timm.create_model(f"hf-hub:{repo}", pretrained=True)` with `HF_HOME=$PWD/.hf_home` (would re-download — avoid if possible).

## Preprocessing (source of truth: `preprocess.json`)
- Parse the `test` list into ops; implement `PadToSize` via `preprocess_lib.letterbox_to_size` (white background, interpolation per JSON).
- Record: resize mode, target size, interpolation, pad color, channel order (expect RGB), scale/mean/std from the JSON.
- Verify `dghs-imgutils` is NOT needed (that is the guide's claim to confirm).

## Output semantics
- Forward -> logits; apply `torch.sigmoid`. Confirm no sigmoid inside (range check).
- `thresholds.csv`: document columns + how to use (per-tag thresholds vs default 0.5).
- `categories.json`: category names/ids (e.g. 0=general, ...); record rating tags if any.
- `meta.json` / `metrics.json`: record schema summary (1-2 lines in gotchas).

## Embeddings (undocumented per guide — verify)
- `feats = model.forward_features(x)`; `pre = model.forward_head(feats, pre_logits=True)`; record dim (expect `model.num_features`). Save dim + method in spec.

## ONNX cross-check (3 repos: caformer-b36, eva02-large-448, swinv2-base-256)
- `ort.InferenceSession(model.onnx, providers=["CPUExecutionProvider"])`; inspect input name/shape (expect NCHW), output; is sigmoid included? (range check).
- Parity vs torch on fixtures: top-10 overlap (>= 9/10) and max abs diff (< 1e-3 fp32).

## Per-model notes
- Resolutions to confirm from preprocess.json: swinv2-base-256 -> 256; caformer-b36 -> 384; eva02-large-448 -> 448; eva-giant-560 -> 560; vit-giantopt-siglip-384 -> 384; convnextv2-huge -> 512 (verify, don't assume).
- Huge models (convnextv2-huge, eva-giant-560, vit-giantopt-siglip-384): timeout 1800 s; run fixture 01 only if needed for time; record latency.

## Acceptance
- [ ] 6 spec cards + outputs written
- [ ] ONNX/torch parity recorded for the 3 repos
- [ ] thresholds.csv + categories.json documented
- [ ] embeddings dim recorded for all 6
- [ ] STATUS: 05 DONE appended + §6 table flipped
