# 08 — Hardware: detection, placement, budgets, batching, scheduling

**Status:** TODO · **Depends on:** 02 · **Blocks:** 09, 15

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
- [ ] device enumeration returns the CPU (cores, RAM) and every NVIDIA GPU (index, name, VRAM total/free) — evidence: test with a fake probe; real run shows 12 cores / no GPU
- [ ] ORT providers are enumerated and mapped (`CUDAExecutionProvider`, `TensorrtExecutionProvider`, `ROCMExecutionProvider`, `DmlExecutionProvider`, `CPUExecutionProvider`) — evidence: test with a fake provider list
- [ ] device list entries carry enabled / order / priority and persist in the config shape (D-021) — evidence: test
- [ ] placement: an ordered preference list per model; torch `.to(device)`; ORT provider list with `device_id`, ending in `CPUExecutionProvider` — evidence: test
- [ ] budget: estimated peak (measured RSS × batch multiplier) vs RAM budget / free VRAM → warn or refuse — evidence: test
- [ ] batch size default 1, per model, clamped to the budget — evidence: test
- [ ] scheduling: concurrent (one worker per device, models pinned) and serial (one queue) — evidence: test with fake backends; results identical
- [ ] `experimental_amd` off by default hides AMD devices; on → labelled *experimental*; a load failure calls the bug-report hook (D-004) — evidence: test
- [ ] the GPU code paths are marked **untested here** in this subplan and `DESIGN.md`; the manual GPU check is written down — evidence: `DESIGN.md`

## Artifacts
`core/devices.py`, `tests/test_devices.py`

## Gotchas
- No GPU in this sandbox: never claim a CUDA path is tested (D-025).
- `nvidia-smi` exists but fails (no driver) — use `torch.cuda.is_available()` and `get_available_providers()`.
- Peak RSS is per model at batch 1; batching multiplies the activation share, not the weights.
- AMD (ROCm / DirectML) is experimental only.
