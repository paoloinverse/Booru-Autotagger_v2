# 05 — Abstraction layer: preprocessing, layout, backends

**Status:** TODO · **Depends on:** 01, 02 (weights from 04 for acceptance) · **Blocks:** 06, 07, 16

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
- [ ] `core/interfaces.py` defines `TaggerBackend` (slug, output_kind, n_classes, load, predict_batch, close), `Preprocessor` (target_size, `__call__`) and `LayoutAdapter` (layout, channel_order, scale, mean, std, apply) — evidence: `tests/test_interfaces.py`
- [ ] the seven measured recipes (five resize modes + the per-model layout parameters) are implemented in PIL+numpy (no OpenCV, no imgutils) — evidence: `tests/test_preprocess.py`
- [ ] a Unicode path and an RGBA input both load correctly — evidence: test
- [ ] alpha: 15 recipes composite on white, camie and cl-tagger-v2 drop alpha — evidence: test on the RGBA fixture
- [ ] `LayoutAdapter` gives NCHW for 16 models and NHWC for WD v3, with the per-model channel order / scale / mean / std from the spec cards — evidence: test
- [ ] animetimm `preprocess.json` is parsed and applied, not hardcoded — evidence: test
- [ ] `OnnxBackend` loads external-data ONNX (cl-tagger-v2) from its local dir and returns `[B, n_classes]` float32 — evidence: test with weights
- [ ] `TimmBackend` loads with `strict=True` and runs `predict_batch` — evidence: test with weights
- [ ] `TransformersTrustRemoteCodeBackend` loads pixai from the local dir with no network — evidence: test with weights
- [ ] `factory.py` selects a backend for all 17 slugs from `loader.framework` — evidence: test
- [ ] `scripts/load_check.py --all` loads 17/17 and runs fixture 01 — evidence: log in `tracking.md`

## Artifacts
`core/interfaces.py`, `core/preprocess.py`, `core/layout.py`, `core/backends/*`, `scripts/load_check.py`, tests.

## Gotchas
- `torch.inference_mode()`; one model per process when memory is tight (peak RSS up to 9.9 GB).
- cl-tagger-v2's `model.onnx.data` must stay next to `model.onnx`.
- pixai needs `trust_remote_code=True` and its `tagger_pipeline.py`; its config was written with transformers 4.57.6 and loads under 5.5.4.
- The legacy Appendix-A procedure is wrong on four counts — do not reintroduce it.
- Never infer preprocessing from the graph shape.
