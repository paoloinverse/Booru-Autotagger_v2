# 08 — P4d: Group C — pixai-tagger-v1 (and camie torch fallback only if needed)

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 02, 03, 04.
**Slug:** `pixai-tagger-v1` (pixai-labs/pixai-tagger-v1.0).

## Files
`model.safetensors` (1.95 GB), `config.json` (0.7 MB), `preprocessor_config.json`, `tagger_pipeline.py`, `README.md`, figures (ignore).

## Steps
1. **Read `README.md` + `tagger_pipeline.py` + `preprocessor_config.json` + `config.json` first** — they define the loader class, preprocessing (expect 1008x1008 pad-without-stretch), and postprocessing (BF16 forward + FP32 sigmoid per guide).
2. Identify the model class: is it `transformers` native, `trust_remote_code`, or pure-python in `tagger_pipeline.py`? Record exact deps and the minimal load snippet.
3. Try loading in a subprocess (timeout 1800 s); measure load time, RAM, params.
4. Run 1–2 fixtures only (fixture 01, maybe 02). Record output semantics: tags? quality score? embeddings? thresholds?
5. Record latency and peak RSS; note it is CPU-only.
6. If blocked: record the exact missing dependency/error, what was tried, and the minimal requirements list (pip deps, files) in the spec card `gotchas` + `open_questions`.

## Camie torch fallback (optional)
Only if the ONNX path in subplan 07 failed: read `app/utils/model_loader.py` + `app/app.py`, list deps (`pyyaml`? etc.), try loading `camie-tagger-v2.safetensors`. Otherwise skip and say so.

## Acceptance
- [ ] `reports/specs/pixai-tagger-v1.json` written (or blocker with exact deps)
- [ ] group C closed; anything that should move to another group is noted
- [ ] STATUS: 08 DONE appended + §6 table flipped
