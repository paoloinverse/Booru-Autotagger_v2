# 05 — Abstraction layer: preprocessing, layout, backends

**Status:** DONE · **Depends on:** 01, 02 (weights from 04 for acceptance) · **Blocks:** 06, 07, 16

## Goal
The image → tensor half of the abstraction layer and the three backend classes, so that all 17 models can be loaded and run.

## Inputs
- `SPEC.md` §1.2 *Preprocessing and layout*; Appendix A (what **not** to do)
- `docs/abstraction_layer_findings.md` §3 (interface proposal); spec cards `preprocess`, `input_tensor`, `loader`
- handoff `scripts/preprocess_lib.py` (reference semantics), `examples/smoke_*.py`

## Steps
1. `core/interfaces.py`: `TaggerBackend`, `Preprocessor`, `LayoutAdapter` protocols/dataclasses.
2. `core/preprocess.py`: Unicode-safe loader; alpha policies; the five resize modes that cover the seven measured recipes (`letterbox_pad_to_size`, `pad_to_square_white`, `letterbox_aspect_preserve`, `stretch`, `resize_then_center_pad`) with the per-model interpolation and pad colour; `PreprocessJsonAdapter` for the animetimm `preprocess.json`.
3. `core/layout.py`: `LayoutAdapter.apply()`.
4. `core/backends/onnx_backend.py`, `timm_backend.py`, `transformers_backend.py`, `factory.py`.
5. `scripts/load_check.py`: load each available model, run one fixture, print shape / top-1.
6. Tests (golden pixels, layout, fake backend).

## Checklist
- [x] `core/interfaces.py` defines `TaggerBackend` (slug, output_kind, n_classes, load, predict_batch, close), `Preprocessor` (target_size, `__call__`) and `LayoutAdapter` (layout, channel_order, scale, mean, std, apply) — evidence: `src/booru_dataset_tagger/core/interfaces.py` (runtime-checkable protocols + re-exported `LayoutAdapter` from `core/layout.py`), `src/booru_dataset_tagger/core/layout.py`; `tests/test_interfaces.py` (9 tests: protocol members/signatures, re-export, fake preprocessor→layout→backend pipeline)
- [x] the seven measured recipes (five resize modes + the per-model layout parameters) are implemented in PIL+numpy (no OpenCV, no imgutils) — evidence: `src/booru_dataset_tagger/core/preprocess.py` (`build_preprocessor`: 6 `letterbox_pad_to_size` / 8 `pad_to_square_white` / 1 `letterbox_aspect_preserve` / 1 `stretch` / 1 `resize_then_center_pad`; `tests/test_preprocess.py::test_resize_mode_counts_match_the_seven_measured_recipes`, `::test_build_preprocessor_for_every_slug` (17/17), `::test_preprocessing_uses_no_opencv_or_imgutils`, golden-pixel tests per mode); pixels identical to the handoff `scripts/preprocess_lib.py` on the 6 fixtures (0 diff) and pixai's torchvision filter matched to 4.8e-7 (`tests/test_preprocess.py::test_resize_then_center_pad_matches_torchvision_bilinear_when_torch_is_available`)
- [x] a Unicode path and an RGBA input both load correctly — evidence: `core/preprocess.py::load_image` (`read_bytes()` → `PIL.Image.open(io.BytesIO(...))`); `tests/test_preprocess.py::test_load_image_is_unicode_safe` (`café_画像_テスト_ñ_Ω.png` == ASCII path, also through `build_preprocessor`), `::test_composite_on_white_flattens_transparency`, `::test_rgba_fixture_alpha_through_the_full_preprocessors`
- [x] alpha: 15 recipes composite on white, camie and cl-tagger-v2 drop alpha — evidence: `core/preprocess.py::alpha_policy_from_spec`; `tests/test_preprocess.py::test_alpha_policy_is_per_recipe_not_global` (`drop == [camie-tagger-v2, cl-tagger-v2]`, 15 composite), `::test_drop_alpha_keeps_the_underlying_rgb`, `::test_rgba_fixture_alpha_through_the_full_preprocessors` (transparent RGBA → white for wd-vit-v3, 0 for camie/cl-tagger-v2)
- [x] `LayoutAdapter` gives NCHW for 16 models and NHWC for WD v3, with the per-model channel order / scale / mean / std from the spec cards — evidence: `tests/test_layout.py::test_only_the_wd_v3_family_is_nhwc_and_the_other_12_are_nchw`, `::test_from_spec_mirrors_the_spec_card` (17/17), `::test_apply_shape_matches_the_card_layout` (17/17), numeric tests for BGR / `[0,1]` / `[-1,1]` / mean-std / batch; note: the cards list **5** WD v3 slugs as NHWC (`wd-convnext-v3`, `wd-eva02-large-v3`, `wd-swinv2-v3`, `wd-vit-large-v3`, `wd-vit-v3`) and 12 NCHW — the checklist's “16” counts the WD v3 family as one repo (recorded in `LEARNINGS.md`)
- [x] animetimm `preprocess.json` is parsed and applied, not hardcoded — evidence: `core/preprocess.py::PreprocessJsonAdapter` (`from_file`/`from_dict`, ops `pad_to_size`/`resize`/`center_crop`/`convert_rgb`/`maybe_to_tensor`/`normalize`/`rescale`, unknown ops recorded+skipped, validated against the card); `tests/test_preprocess.py::test_preprocess_json_is_parsed_not_hardcoded` (two JSONs → two target sizes), `::test_preprocess_json_adapter_golden`, `::test_preprocess_json_validation_against_the_spec_card`, `::test_real_animetimm_preprocess_json_matches_the_card` (6/6 real files == cards)
- [x] `OnnxBackend` loads external-data ONNX (cl-tagger-v2) from its local dir and returns `[B, n_classes]` float32 — evidence: `tests/test_backends.py::test_onnx_backend_loads_external_data_model_cl_tagger_v2` (BDT_WEIGHT_TESTS=1: `[1, 108139]` float32, top1 `wikipe-tan` 0.937801 == recorded), plus `::test_onnx_backend_wd_vit_v3_nhwc_input`, `::test_onnx_backend_camie_uses_the_refined_predictions_output`; `core/backends/common.py::weights_relative_path` strips cl-tagger-v2's card note
- [x] `TimmBackend` loads with `strict=True` and runs `predict_batch` — evidence: `tests/test_backends.py::test_timm_backend_loads_animetimm_swinv2_with_strict_state_dict`, `::test_timm_backend_loads_ashen_with_strict_state_dict` (BDT_WEIGHT_TESTS=1: `[1, 12476]` / `[1, 16473]` float32, top1 == recorded)
- [x] `TransformersTrustRemoteCodeBackend` loads pixai from the local dir with no network — evidence: `tests/test_backends.py::test_transformers_backend_loads_pixai_from_the_local_dir_without_network` (BDT_WEIGHT_TESTS=1, `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`: `[1, 30877]` float32, top1 `1girl` 0.994224 == recorded; `local_files_only=True` in `core/backends/transformers_backend.py`)
- [x] `factory.py` selects a backend for all 17 slugs from `loader.framework` — evidence: `core/backends/factory.py`; `tests/test_factory.py::test_factory_selects_a_backend_for_all_17_slugs` (timm 7, onnxruntime 9, transformers 1), `::test_factory_import_does_not_import_the_heavy_runtimes`, `::test_unknown_framework_raises`
- [x] `scripts/load_check.py --all` loads 17/17 and runs fixture 01 — evidence: `tracking.md` entry `07/evidence` (17/17 `ok`, 3m39s wall, every top1 == the recorded handoff value); log `unsloth-tmp/load_check_all.log` (gitignored); `scripts/load_check.py` (`--all` = one subprocess per model, 600 s timeout / 1800 s for ≥ 80 CPU-s/img slugs, `--slug`, `--group`)

## Artifacts
`core/interfaces.py`, `core/preprocess.py`, `core/layout.py`, `core/backends/*`, `scripts/load_check.py`, tests.

## Gotchas
- `torch.inference_mode()`; one model per process when memory is tight (peak RSS up to 9.9 GB).
- cl-tagger-v2's `model.onnx.data` must stay next to `model.onnx`.
- pixai needs `trust_remote_code=True` and its `tagger_pipeline.py`; its config was written with transformers 4.57.6 and loads under 5.5.4.
- The legacy Appendix-A procedure is wrong on four counts — do not reintroduce it.
- Never infer preprocessing from the graph shape.
