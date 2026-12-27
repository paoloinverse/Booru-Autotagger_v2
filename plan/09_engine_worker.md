# 09 — InferenceEngine and TaggerWorker

**Status:** DONE · **Depends on:** 05, 06, 07, 08 · **Blocks:** 11, 12, 13–15, 16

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
- [x] `load_model(slug, device, batch_size)` / `unload_model(slug)` / `loaded()` manage the model lifecycle; a load failure surfaces as an error state — evidence: `core/engine.py` (`LoadedModel`, `load_model`, `unload_model`, `loaded`, `status`, `errors`); `tests/test_engine.py::test_load_model_registers_a_ready_model_and_loaded_lists_it`, `::test_unload_model_closes_the_bundle_releases_the_lock_entry_and_removes_it`, `::test_loading_an_already_loaded_slug_replaces_the_previous_bundle`, `::test_factory_failure_is_an_error_state_and_other_models_keep_working`, `::test_backend_load_failure_is_an_error_state_and_closes_the_bundle`, `::test_budget_refuse_is_an_error_state_and_the_factory_is_not_called`, `::test_budget_warn_needs_confirmation`, `::test_amd_load_failure_calls_the_bug_report_hook_and_never_falls_back_to_cpu`
- [x] `predict(image, options)` and `predict_batch(images, …)` return `ImageResult` with `per_model` dense vectors, `tags`, `mcut_threshold`, `errors` — evidence: `tests/test_engine.py::test_predict_returns_image_result_with_per_model_tags_and_mcut`, `::test_predict_decodes_with_the_sigmoid_policy_of_the_spec`, `::test_predict_batch_reports_progress_per_image`, `::test_predict_batch_continues_after_a_per_image_decode_error`, `::test_model_failure_is_recorded_in_errors_and_other_models_still_run`, `::test_predict_batch_chunks_by_the_clamped_batch_size`, `::test_embeddings_are_extracted_only_when_requested_and_released`
- [x] changing a threshold re-filters from `per_model` without re-running inference — evidence: `core/engine.py::InferenceEngine.refilter`; `tests/test_engine.py::test_refilter_reapplies_thresholds_from_per_model_without_re_inference` (fake backend call count stays 1), `::test_refilter_keeps_errors_and_updates_the_stored_result`
- [x] `TaggerWorker` emits `progress(done, total)`, `diag(str)`, `finished()` and runs off the UI thread — evidence: `core/worker.py`; `tests/test_worker.py::test_worker_emits_progress_diag_image_result_and_finished`, `::test_worker_runs_off_the_ui_thread`, `::test_worker_results_match_the_engine_batch`, `::test_worker_reports_an_engine_error_as_diag_and_still_finishes`
- [x] cancel: `request_cancel()` sets `_is_running = False`; the in-flight image finishes; no partial result is committed; `finished` is still emitted — evidence: `tests/test_worker.py::test_cancel_sets_is_running_false_and_finishes_the_in_flight_image`, `::test_cancel_before_start_processes_nothing_and_still_finishes`; `tests/test_engine.py::test_predict_batch_stops_between_images_when_cancel_returns_true`, `::test_predict_batch_cancel_lets_the_in_flight_window_finish`
- [x] per-device lock: two concurrent callers on one device serialize; two devices do not block each other — evidence: `tests/test_engine.py::test_two_concurrent_callers_on_one_device_serialize` (max overlapping calls == 1), `::test_two_devices_do_not_block_each_other` (max overlapping calls == 2), `::test_the_device_lock_is_released_before_each_result_is_yielded`
- [x] concurrent and serial schedules produce identical results — evidence: `tests/test_engine.py::test_concurrent_and_serial_schedules_produce_identical_results` (3 device groups vs 1 queue, different execution order, identical tags/scores/categories/sources/mcut/per_model)
- [x] the results store keeps the latest run per image and can be replaced on a new run — evidence: `core/engine.py::ResultStore`; `tests/test_engine.py::test_result_store_keeps_the_latest_result_per_path_and_replaces_on_a_new_run`, `::test_predict_batch_commits_results_to_the_engine_store`

## Artifacts
`core/engine.py`, `core/worker.py`, `tests/test_engine.py`, `tests/test_worker.py`

## Gotchas
- Qt signals from a `QThread` are queued — no widget access from `run()`.
- The spec names the cancel attribute `_is_running` — keep that name.
- Never hold the device lock while emitting signals to the GUI.
- Batch size is per model, not per run.
