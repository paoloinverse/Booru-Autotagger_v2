# 09 — InferenceEngine and TaggerWorker

**Status:** TODO · **Depends on:** 05, 06, 07, 08 · **Blocks:** 11, 12, 13–15, 16

## Goal
`InferenceEngine` owns the loaded models, the device locks, batching and the pipeline call; `TaggerWorker(QThread)` runs a batch off the UI thread with progress, diagnostics and graceful cancellation.

## Inputs
- `SPEC.md` §1.2 *Asynchronous batching & cancellation*; §1.1 *Dual Execution Modes with Cancellation & Concurrency*
- D-017, D-027; `DESIGN.md` §5

## Steps
1. `core/engine.py`: load/unload, `predict`, `predict_batch`, per-device locks, result assembly, threshold re-application from the cached `per_model`.
2. `core/worker.py`: `TaggerWorker(QThread)` with `progress`, `diag`, `finished`; `request_cancel()` sets `_is_running = False`.
3. Tests with a fake backend and `QCoreApplication`.

## Checklist
- [ ] `load_model(slug, device, batch_size)` / `unload_model(slug)` / `loaded()` manage the model lifecycle; a load failure surfaces as an error state — evidence: `tests/test_engine.py`
- [ ] `predict(image, options)` and `predict_batch(images, …)` return `ImageResult` with `per_model` dense vectors, `tags`, `mcut_threshold`, `errors` — evidence: test
- [ ] changing a threshold re-filters from `per_model` without re-running inference — evidence: test
- [ ] `TaggerWorker` emits `progress(done, total)`, `diag(str)`, `finished()` and runs off the UI thread — evidence: `tests/test_worker.py`
- [ ] cancel: `request_cancel()` sets `_is_running = False`; the in-flight image finishes; no partial result is committed; `finished` is still emitted — evidence: test
- [ ] per-device lock: two concurrent callers on one device serialize; two devices do not block each other — evidence: test
- [ ] concurrent and serial schedules produce identical results — evidence: test
- [ ] the results store keeps the latest run per image and can be replaced on a new run — evidence: test

## Artifacts
`core/engine.py`, `core/worker.py`, `tests/test_engine.py`, `tests/test_worker.py`

## Gotchas
- Qt signals from a `QThread` are queued — no widget access from `run()`.
- The spec names the cancel attribute `_is_running` — keep that name.
- Never hold the device lock while emitting signals to the GUI.
- Batch size is per model, not per run.
