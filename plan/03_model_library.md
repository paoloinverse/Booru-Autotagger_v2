# 03 — Model library: storage, smart inspection, validation

**Status:** TODO · **Depends on:** 01, 02 · **Blocks:** 04, 15

## Goal
Point the app at a model storage directory (default `./models/`, or any directory the user picks) and get, per known model, a `ready` / `incomplete` / `unknown` / `invalid` state with the reason — read-only, reusing independently downloaded models and recognising an HF cache layout.

## Inputs
- `SPEC.md` §1.1 *Local Model Storage with Smart Inspection*; §1.2 *Models: fetching, storage, inspection* (signatures, states, n_tags list)
- `reports/download_manifest.json` (expected files + sizes), spec cards `files` block
- D-028 (custom model)

## Steps
1. `core/model_store.py`: `ModelStore(root)`, `inspect() -> dict[slug, ModelState]`, `ModelState(status, path, missing, reason, n_tags_found, size_bytes)`.
2. Family signatures (7) exactly as `SPEC.md` §1.2.
3. Validation: primary weights present; file sizes within tolerance of the manifest; tag metadata parses to the expected n_tags.
4. HF cache layout: `models--<org>--<repo>/snapshots/<rev>/` recognised and returned in place.
5. `unknown` detection: folder with a weights file but no known signature → `unknown`; custom-model registration hook (D-028).
6. CLI: `python -m booru_dataset_tagger.core.model_store --inspect DIR` prints the table.
7. Tests with synthetic directory trees.

## Checklist
- [ ] `inspect()` returns one state per known model with `status ∈ {ready, incomplete, invalid}` and a reason — evidence: `tests/test_model_store.py`
- [ ] all 7 family signatures are detected from synthetic folders — evidence: test
- [ ] `incomplete` lists the missing files; `invalid` names the mismatch (n_tags expected vs found, or the size mismatch) — evidence: test
- [ ] `ready` requires primary weights + sizes within tolerance + the tag metadata count — evidence: test
- [ ] the HF cache layout is recognised and used in place (no copy) — evidence: test
- [ ] an unknown folder with a weights file is `unknown` (offered as a custom model); an empty folder is ignored — evidence: test
- [ ] inspection is read-only: a tree snapshot (paths, sizes, mtimes) before and after is identical — evidence: test
- [ ] the size tolerance is a named constant, commented and documented in `DESIGN.md` §7.1 — evidence: `DESIGN.md`
- [ ] `--inspect DIR` prints the table — evidence: command output in `tracking.md`

## Artifacts
`core/model_store.py`, `tests/test_model_store.py`

## Gotchas
- cl-tagger-v2 has 6 weight files per version (`model.onnx`, `model.onnx.data`, 4 split parts) — a missing `.data` must be reported, not ignored.
- Repos contain duplicates (`pytorch_model.bin`, tfevents, `model.msgpack`) — the manifest's exclude patterns matter.
- Never move, delete or rename anything (inspection is read-only).
- The tolerance must not mask a truncated download: compare against the manifest's expected sizes.
