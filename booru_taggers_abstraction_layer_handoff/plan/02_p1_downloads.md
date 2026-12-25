# 02 — P1: download all 17 repos to `models/<slug>/`

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 01. **Blocks:** 05–08.

## Goal
Every repo from `models.yaml` present under `models/<slug>/` (equivalent of `hf download <repo> --local-dir models/<slug>`), verified against `recon/hf_inventory.json`, with a status in `reports/download_manifest.json`.

## Steps
1. Write `scripts/download_models.py` (spec below). `--all`, `--group A|B|C`, `--slug X` (repeatable), `--verify-only`, `--exclude "pat1,pat2"` (default: no exclusions).
2. Pre-flight: assert free disk >= 80 GB (or warn), assert every repo's max file < 16 GB from `models.yaml`.
3. Download order (small first, validates the pipeline):
   `wd-vit-v3` -> `wd-convnext-v3` -> `wd-swinv2-v3` -> `ashen-wd-eva02-2026-canary` -> `wd-vit-large-v3` -> `wd-eva02-large-v3` -> `animetimm-swinv2-base-256` -> `animetimm-caformer-b36` -> `animetimm-eva02-large-448` -> `animetimm-convnextv2-huge` -> `animetimm-eva-giant-560` -> `animetimm-vit-giantopt-siglip-384` -> `danbooru-tagger-v1` -> `camie-tagger-v2` -> `cl-tagger` -> `pixai-tagger-v1` -> `cl-tagger-v2`.
4. Run it in the background; monitor `logs/<slug>.log` and `reports/download_manifest.json`.
5. Verify: every sibling from `recon/hf_inventory.json` exists with matching size (ignore `.cache/` metadata dir created by hf). Record missing/extra.
6. Gated repos (7): token from `HF_token.txt` (HEAD 200 already confirmed). On 401/403 -> status `blocked`, keep going.

## `scripts/download_models.py` spec
- Reads `models.yaml`; token = `Path('HF_token.txt').read_text().strip()` into env `HF_TOKEN` for the subprocess only; never print it.
- Per repo: `hf download <repo> --local-dir models/<slug> --token $HF_TOKEN` (subprocess; stdout+stderr -> `logs/<slug>.log`), resumable; retry 3x on transient errors.
- After: compare `models/<slug>` file set to inventory (relative path + size); write/update `reports/download_manifest.json`:
  `{slug, repo, status: ok|blocked|partial, started, finished, bytes_expected, bytes_on_disk, files_expected, files_present, missing: [], error}`.
- Exit nonzero if any failure; print one summary line per repo.

## Optional disk-pressure knob
If free disk < 40 GB: add `--exclude "pytorch_model.bin,model.msgpack,events.out.tfevents.*"` (~17.5 GB saved; all are duplicates/junk). Default: download everything.

## Acceptance
- [ ] 17/17 status ok (or blocked with HTTP status recorded)
- [ ] total on disk ~65.4 GB; free disk >= 40 GB
- [ ] `reports/download_manifest.json` complete
- [ ] STATUS: 02 DONE appended + §6 table flipped
