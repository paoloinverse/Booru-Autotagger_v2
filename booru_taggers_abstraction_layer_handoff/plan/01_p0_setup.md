# 01 — P0: environment setup & guardrails

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`. Do NOT read tracking.md from the top.
**Depends on:** nothing. **Blocks:** 02, 04.

## Goal
Make the environment ready and verifiable: install `onnxruntime`, write `docs/environment.md`, validate `models.yaml`.

## Steps
1. `date -u`; append a START entry to `tracking.md`.
2. Collect env facts: `python3 --version`; versions of torch, timm, safetensors, PIL, pandas, numpy, huggingface_hub, `hf` CLI; `nproc`; `free -g`; `df -BG .`.
3. Install ONNX Runtime (CPU) + onnx: `python3 -m pip install --upgrade onnxruntime onnx`.
   - Check: `python3 -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"` -> expect `['CPUExecutionProvider']`.
   - If pip fails (no py3.13 wheel / no network): record the exact error in `tracking.md` and `docs/environment.md`, mark subplan 07 as "ONNX blocked" in the §6 table, continue with the rest.
4. Validate `models.yaml` against `recon/hf_inventory.json`: 17 entries; total ~65.4 GB; max file 4.73 GB < 16 GB; each entry has >=1 primary weight present in the inventory; list role files (weights/config/preprocess/tags/readme).
5. Write `docs/environment.md` (see template below).
6. Note for later chats: all HF commands use `HF_HOME=$PWD/.hf_home`; token from `HF_token.txt` into env only.

## `docs/environment.md` template
- date, hostname-less sandbox note; CPU model / cores / RAM / disk free
- python + package versions (table)
- onnxruntime version + providers (or blocker)
- device = CPU only (no CUDA: `nvidia-smi` fails, torch.cuda.is_available()==False)
- threading convention: 12 threads, one model per subprocess
- HF env: `HF_HOME=$PWD/.hf_home`; token source = `HF_token.txt` (fine-grained read)

## Acceptance
- [ ] `import onnxruntime` works (or blocker recorded in tracking + environment.md)
- [ ] `docs/environment.md` complete
- [ ] manifest check output pasted into tracking entry
- [ ] STATUS: 01 DONE appended to tracking.md + §6 table flipped
