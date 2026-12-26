# 04 — Model downloads (gated, resumable, verified)

**Status:** DONE · **Depends on:** 01, 02, 03 · **Blocks:** 05 (acceptance with weights), 16

## Goal
Fetch the 17 repos (~65.4 GB, 7 gated) into the model storage directory from inside the app: resumable, verified per file against the manifest, token-aware, never logging the token.

## Inputs
- `SPEC.md` §1.2 *Model Fetching & Caching*; §1.1 *Local Model Storage with Smart Inspection*
- `models.yaml`, `reports/download_manifest.json` (status model), handoff `scripts/download_models.py` (reference)
- D-022 (token), D-023 (`snapshot_download`)

## Steps
1. `core/download.py`: `TokenSource.resolve()` (GUI field → `HF_TOKEN` → `HF_token.txt`); `download_model(slug, store, token, progress, cancel)` via `snapshot_download(local_dir=..., allow_patterns=...)`; cache under `<store>/.hf_cache`.
2. Verification: per-file sizes vs `download_manifest.json` → `ok` / `incomplete` / `error` with `missing`, `size_mismatches`, `extra`.
3. Gated denial (401/403) → `gated_denied` with an actionable message.
4. `scripts/download_models.py` CLI: `--all`, `--group A|B|C`, `--slug`, `--verify-only`.
5. Tests: token resolution, redaction, verification against a temporary fake repo.

## Checklist
- [x] `scripts/download_models.py --slug wd-vit-v3` downloads into `<store>/wd-vit-v3` and verifies sizes; `--verify-only` prints the per-repo table — evidence: run 2026-12-26 — `python scripts/download_models.py --slug wd-vit-v3` → `[01/01] wd-vit-v3 ok 1.06 GB files 8/8 70.4s`, manifest record `status=ok, files_expected=8, files_ok=8, bytes_expected=1135674940, bytes_on_disk=1135674940`; `--verify-only` printed the 17-row table (`wd-vit-v3 ok 8/8 1.06 GB`, 16 `incomplete`) + `model store: ready=1 incomplete=16 invalid=0 unknown=0`; output in `tracking.md` 06/evidence
- [x] token resolution order (GUI field → env → file) is unit-tested; the token never appears in logs, config or error messages — evidence: `tests/test_token.py` (15 tests: GUI → env → workspace file → config-dir file, blanks skipped, log-file redaction, token absent from error message, manifest and a config document)
- [x] a gated repo without a token → `gated_denied` + message; with a token → downloads — evidence: run 2026-12-26 on `animetimm-swinv2-base-256` with an empty workspace and no `HF_TOKEN` → `gated_denied` (HTTP 401 `GatedRepoError`) + actionable message naming the token field / `HF_TOKEN` / `HF_token.txt`, manifest record `status=gated_denied`; with the token → `ok 1.18 GB files 16/16 73.6s`
- [x] the download is resumable: an interrupted download resumes without re-fetching finished files — evidence: run 2026-12-26 — `wd-vit-large-v3 --time-budget 8` → `incomplete 6/9` (missing `model.msgpack`, `model.onnx`, `model.safetensors`); resume → `ok 9/9 3.52 GB`, the 6 finished files kept their mtimes (`1798305846.x` before and after), only the 3 big files were fetched
- [x] verification reports `missing` / `size_mismatches` / `extra` exactly like the manifest model — evidence: `tests/test_download_verify.py` (`test_verify_*` against sparse files of the real inventory sizes and a monkeypatched inventory; `test_record_has_the_handoff_manifest_shape` compares the record keys with the handoff `reports/download_manifest.json`)
- [x] `progress(bytes_done, bytes_total)` and `cancel()` hooks exist and are unit-tested — evidence: `tests/test_download_verify.py::test_progress_callback_reports_bytes_done_and_total`, `::test_cancel_hook_stops_the_download`, `::test_cancel_before_start_skips_the_download`, `::test_cancel_bar_raises_outside_the_xet_progress_callback`; live: `--time-budget` cancels through `cancel()`
- [x] `--all` reaches 17/17 `ok` (65.4 GB) — evidence: run 2026-12-26 — `python scripts/download_models.py --all` → `done: 17 repo(s) in 3717.4s; manifest statuses: ok=17 incomplete=0 error=0 gated_denied=0; free disk 104.2 GB`; `models/download_manifest.json`: `status_counts {ok: 17, incomplete: 0, error: 0, gated_denied: 0}`, `total_bytes_expected = total_bytes_on_disk = 65431954576`, 336/336 files ok, 0 missing / 0 mismatches / 0 extra; `--verify-only` → 17 rows `ok` + `model store: ready=17 incomplete=0 invalid=0 unknown=0` (the run used `HF_HUB_DISABLE_XET=1` because the sandbox's xet path stalled at 0 B with `connection struggling`; after D-032 HTTP is the app's default transport and xet is opt-in via `use_xet=True` / `--xet` — recorded in `tracking.md`)
- [x] the cache dir is derived from the model storage directory; the workspace `.cache/` is never touched — evidence: `tests/test_download_verify.py::test_cache_is_derived_from_the_store_and_hf_home_is_untouched` (`cache_dir=<store>/.hf_cache`, `HF_XET_CACHE=<store>/.hf_cache/xet`, `AGENT_HARNESSES_PATH` under the store, a simulated `HF_HOME` tree stays empty, env/constants restored); live `.cache/` snapshots before/after every download run from the redirect on → 0 lines (the one pre-fix smoke run wrote huggingface_hub's 9 KB `.cache/huggingface/.agent_harnesses.json` — recorded in `tracking.md`)

## Artifacts
`core/download.py`, `scripts/download_models.py`, `tests/test_token.py`, `tests/test_download_verify.py`

## Gotchas
- ~65.4 GB against ~100 GB free disk — check `df` before `--all`; largest single file 4.73 GB.
- 7 repos are gated `auto`: animetimm ×6 + cl-tagger-v2.
- Never echo the token; the redaction filter from 01 is the second line of defence.
- `HF_token.txt` is not in the workspace (only the mechanism is documented in the handoff).
