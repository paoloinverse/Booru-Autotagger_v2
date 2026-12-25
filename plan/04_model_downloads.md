# 04 — Model downloads (gated, resumable, verified)

**Status:** TODO · **Depends on:** 01, 02, 03 · **Blocks:** 05 (acceptance with weights), 16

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
- [ ] `scripts/download_models.py --slug wd-vit-v3` downloads into `<store>/wd-vit-v3` and verifies sizes; `--verify-only` prints the per-repo table — evidence: command output
- [ ] token resolution order (GUI field → env → file) is unit-tested; the token never appears in logs, config or error messages — evidence: `tests/test_token.py`
- [ ] a gated repo without a token → `gated_denied` + message; with a token → downloads — evidence: run on one gated repo (or `blocked` recorded if no token is available)
- [ ] the download is resumable: an interrupted download resumes without re-fetching finished files — evidence: run
- [ ] verification reports `missing` / `size_mismatches` / `extra` exactly like the manifest model — evidence: test
- [ ] `progress(bytes_done, bytes_total)` and `cancel()` hooks exist and are unit-tested — evidence: test
- [ ] `--all` reaches 17/17 `ok` (65.4 GB) — evidence: manifest output; if disk or token blocks it, record the blocker in `tracking.md` and leave the subplan WIP
- [ ] the cache dir is derived from the model storage directory; the workspace `.cache/` is never touched — evidence: test

## Artifacts
`core/download.py`, `scripts/download_models.py`, `tests/test_token.py`, `tests/test_download_verify.py`

## Gotchas
- ~65.4 GB against ~100 GB free disk — check `df` before `--all`; largest single file 4.73 GB.
- 7 repos are gated `auto`: animetimm ×6 + cl-tagger-v2.
- Never echo the token; the redaction filter from 01 is the second line of defence.
- `HF_token.txt` is not in the workspace (only the mechanism is documented in the handoff).
