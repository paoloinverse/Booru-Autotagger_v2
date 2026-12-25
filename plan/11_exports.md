# 11 — Exports: captions, embeddings JSON, raw scores

**Status:** TODO · **Depends on:** 06, 07, 09 · **Blocks:** 12, 16

## Goal
The three export files of `SPEC.md` §1.2 *Exports*: captions `.txt`, embeddings `.json` (one per image), raw scores `.npz` (opt-in, off by default).

## Inputs
- `SPEC.md` §1.1 *Embedding Export*, *Raw Score Export*; §1.2 *Exports*
- D-006, D-019, D-020; `DESIGN.md` §9

## Steps
1. `core/exports.py`: `write_caption`, `write_embeddings`, `write_raw`; name templates; export folder.
2. The float16 base64 variant.
3. The raw `.npz` writer (+ the JSON variant).
4. Tests.

## Checklist
- [ ] caption `.txt`: one line, hierarchy order, `", "` joined, `<image_stem>.txt` next to the image or in the chosen folder — evidence: `tests/test_exports.py`
- [ ] embeddings JSON: schema `{"image", "embeddings": [{"model", "dim", "vector"}]}`, 6 decimals, only ticked models, default `<image_stem>.embeddings.json` — evidence: test
- [ ] the optional float16 base64 form round-trips — evidence: test
- [ ] raw `.npz`: `scores_<slug>` float16 + `tags_<slug>`; pre-filter (no thresholds / categories / negatives); JSON variant off by default — evidence: test
- [ ] raw export is off by default and its container is a config field — evidence: test
- [ ] exports work from the batch path and from the MCP path; MCP returns the paths — evidence: test
- [ ] a model with no embedding capability is skipped with a note, not an error — evidence: test

## Artifacts
`core/exports.py`, `tests/test_exports.py`

## Gotchas
- 108,139 floats × 4 bytes ≈ 0.43 MB float32 → 0.22 MB float16 per model per image; do not write JSON by default.
- The raw export is the pre-filter record: do not apply thresholds or negatives.
- Embedding export for WD v3 loads the torch model on demand (D-019) — release it after.
