# 08 — Hardware: detection, placement, budgets, batching, scheduling

**Status:** DONE · **Depends on:** 02 · **Blocks:** 09, 15

## Goal
Detect the hardware, let the user choose devices / order / priority / threads / RAM budget, place each model, clamp the batch size to the budget and schedule concurrent or serial runs — with the GPU paths behind an injectable probe and marked **untested here** (D-025).

## Inputs
- `SPEC.md` §1.1 *CPU / GPU Selection and Configuration*, *Configurable Batch Inference*, *Multi-Model / Multi-Device Scheduling*; §1.2 *Devices, placement and batching*
- `reports/cpu_profile.json` (peak RSS, CPU s/img); D-004, D-008, D-025

## Steps
1. `core/devices.py`: `DeviceProbe` (torch, pynvml / nvidia-smi fallback, psutil, `onnxruntime.get_available_providers()`), `DeviceList`, `Placement`, `budget_check()`, `schedule()`.
2. Placement suggestion (the 20/30 rule) from the registry.
3. ORT provider list builder (a `device_id` per provider, always ending in `CPUExecutionProvider`).
4. Batch size clamp.
5. Tests with fake probes.

## Checklist
- [x] device enumeration returns the CPU (cores, RAM) and every NVIDIA GPU (index, name, VRAM total/free) — evidence: `tests/test_devices.py::test_cpu_only_probe_reports_cores_ram_and_the_cpu_entry`, `::test_two_cuda_gpus_are_enumerated_with_index_name_and_vram`, `::test_parse_nvidia_smi_output_reads_rows_and_skips_garbage`, `::test_probe_gpus_falls_back_to_pynvml_then_nvidia_smi`; live `python scripts/device_check.py` → `cpu_logical: 12`, `cpu_physical: 6`, `ram_total: 96135 MB (93.9 GB)`, `gpus: none`, exit 0 (output in `tracking.md`)
- [x] ORT providers are enumerated and mapped (`CUDAExecutionProvider`, `TensorrtExecutionProvider`, `ROCMExecutionProvider`, `DmlExecutionProvider`, `CPUExecutionProvider`) — evidence: `tests/test_devices.py::test_ort_providers_are_mapped_with_device_id_and_cpu_last`, `::test_ort_providers_cuda_only_when_tensorrt_is_absent`, `::test_ort_providers_rocm_and_directml_only_with_experimental_amd`, `::test_ort_providers_fall_back_to_cpu_when_the_gpu_provider_is_missing`; live `ort_providers: AzureExecutionProvider, CPUExecutionProvider` in `tracking.md`
- [x] device list entries carry enabled / order / priority and persist in the config shape (D-021) — evidence: `tests/test_devices.py::test_device_list_entries_carry_enabled_order_priority_and_config_shape`, `::test_from_config_keeps_a_configured_device_the_probe_does_not_see`, `::test_from_config_appends_detected_devices_the_config_does_not_list`, `::test_from_config_validates_entry_shape`
- [x] placement: an ordered preference list per model; torch `.to(device)`; ORT provider list with `device_id`, ending in `CPUExecutionProvider` — evidence: `tests/test_devices.py::test_placement_follows_the_20_30_rule_for_all_17_models`, `::test_resolve_device_picks_first_enabled_available_and_falls_back_to_cpu`, `::test_ort_provider_list_is_what_onnx_backend_stores` (D-034 accepted by the user 2026-12-27: `either` → `["cpu", *enabled GPUs]`); `tests/test_backends.py::test_torch_backends_move_the_model_and_the_input_to_the_device`, `::test_torch_backends_default_to_cpu_and_accept_a_device_string`; `tests/test_factory.py::test_create_backend_passes_device_to_torch_backends_and_defaults_to_cpu`; `tests/test_adapters.py::test_build_adapter_passes_device_to_the_backend`
- [x] budget: estimated peak (measured RSS × batch multiplier) vs RAM budget / free VRAM → warn or refuse — evidence: `tests/test_devices.py::test_estimated_peak_multiplies_the_activation_share_not_the_weights`, `::test_budget_check_cpu_ok_warn_refuse`, `::test_budget_check_gpu_uses_free_vram_for_warn_and_total_for_refuse`, `::test_budget_check_refuses_unknown_disabled_and_unavailable_devices`, `::test_budget_check_warns_when_vram_or_available_ram_is_unknown`
- [x] batch size default 1, per model, clamped to the budget — evidence: `tests/test_devices.py::test_clamp_batch_size_defaults_to_one_and_clamps_to_the_budget`, `::test_clamp_batch_size_pins_unsupported_batching_to_one`, `::test_clamp_batch_size_on_a_gpu`
- [x] scheduling: concurrent (one worker per device, models pinned) and serial (one queue) — evidence: `tests/test_devices.py::test_schedule_concurrent_groups_by_device_order_and_models_by_slug`, `::test_schedule_serial_is_one_queue_in_slug_order_with_pins`, `::test_concurrent_and_serial_schedules_produce_identical_merged_results` (fake backends; `run_pipeline` + `ensemble_average` identical)
- [x] `experimental_amd` off by default hides AMD devices; on → labelled *experimental*; a load failure calls the bug-report hook (D-004) — evidence: `tests/test_devices.py::test_experimental_amd_off_hides_amd_devices_and_on_labels_them`, `::test_experimental_amd_off_hides_a_configured_amd_device`, `::test_amd_load_failure_calls_the_bug_report_hook_and_never_falls_back_to_cpu`, `::test_non_amd_load_failure_does_not_call_the_hook_and_reraises`, `::test_hidden_amd_device_failure_does_not_call_the_hook`
- [x] the GPU code paths are marked **untested here** in this subplan and `DESIGN.md`; the manual GPU check is written down — evidence: `DESIGN.md` §6 ("GPU paths are untested here (D-025)" + the 4-step manual GPU check), the note below, `tracking.md` session 9

## Artifacts
`core/devices.py`, `scripts/device_check.py`, `tests/test_devices.py`; `device` pass-through in `core/backends/{timm,transformers}_backend.py`, `core/backends/factory.py`, `core/adapters.py`; tests added in `tests/test_factory.py`, `tests/test_backends.py`, `tests/test_adapters.py`

## GPU paths are **untested here** (D-025)

No GPU in this sandbox: `torch.cuda.is_available() == False`, ORT providers `AzureExecutionProvider, CPUExecutionProvider`, `nvidia-smi` exits 9 (no driver), `pynvml` not installed. Device enumeration, provider mapping, placement, budgets and the torch `.to(device)` calls are tested with fake probes, fake provider lists and fake torch/timm/transformers modules only; **no CUDA / TensorRT / ROCm / DirectML execution was run**. The manual GPU check is written down in `DESIGN.md` §6: `scripts/device_check.py` shows the GPU + `CUDAExecutionProvider`; load one small model on `cuda:0`; compare fixture `01_portrait.png` top-50 with `booru_taggers_abstraction_layer_handoff/reports/outputs/<slug>.json`; run AMD only with `experimental_amd=True` and expect the bug-report hook, never a silent CPU fallback.

## Gotchas
- No GPU in this sandbox: never claim a CUDA path is tested (D-025).
- `nvidia-smi` exists but fails (no driver) — use `torch.cuda.is_available()` and `get_available_providers()`.
- Peak RSS is per model at batch 1; batching multiplies the activation share, not the weights.
- AMD (ROCm / DirectML) is experimental only.
