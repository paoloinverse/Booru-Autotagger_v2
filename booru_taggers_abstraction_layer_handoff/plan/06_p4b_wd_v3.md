# 06 — P4b: SmilingWolf WD v3 (5) + ashen-sensored canary (1)

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 02, 03, 04.
**Slugs:** `wd-eva02-large-v3`, `wd-vit-large-v3`, `wd-swinv2-v3`, `wd-convnext-v3`, `wd-vit-v3`, `ashen-wd-eva02-2026-canary`.

## Files
- WD v3: `model.onnx` (NHWC, dynamic batch), `model.safetensors`, `model.msgpack` (JAX dup, ignore), `config.json`, `sw_jax_cv_config.json`, `selected_tags.csv`, `README.md`.
- ashen: `model.safetensors` only + `config.json`, `export.json`, `selected_tags.csv`, `LICENSE`, `README.md` (no ONNX).

## Primary path: ONNX (fast on CPU)
1. `ort.InferenceSession(models/<slug>/model.onnx, providers=["CPUExecutionProvider"])`; record input name/shape (expect `[B,448,448,3]` NHWC float32) and output name/shape.
2. Preprocess per README (source of truth): RGBA composite on white -> pad to square with white -> resize 448 -> **BGR** -> float32. Confirm scale empirically (`[0,255]` vs `[0,1]`) by comparing confidence; also confirm RGB vs BGR. Record evidence in spec `preprocess.notes`.
3. Output: check whether the graph already includes sigmoid (range check). Record `n_classes` vs `len(selected_tags.csv)`.
4. `selected_tags.csv`: record columns; categories (e.g. 0=general, 1=character, 4=rating?); list the rating tag names + indices (general/sensitive/questionable/explicit).
5. Dynamic batch: run batch of 2, compare with singles (max abs diff).

## Torch cross-check (all 5 WD repos; ashen is torch-only)
- Read `config.json` -> architecture; `timm.create_model(arch, pretrained=False, num_classes=n)`; load `model.safetensors`.
- Same preprocessing but NCHW (check README: WD tagger torch path also expects BGR, 0-255? verify).
- Parity ONNX vs torch: top-10 overlap >= 9/10, max abs diff < 1e-3.
- ashen: verify `export.json` contents; confirm it is wdv3-timm compatible; same preprocess; record n_tags and categories.

## Acceptance
- [ ] 6 spec cards + outputs written
- [ ] ONNX/torch parity recorded for the 5 WD repos
- [ ] rating tag indices documented
- [ ] `sw_jax_cv_config.json` / `export.json` contents summarized in gotchas
- [ ] STATUS: 06 DONE appended + §6 table flipped
