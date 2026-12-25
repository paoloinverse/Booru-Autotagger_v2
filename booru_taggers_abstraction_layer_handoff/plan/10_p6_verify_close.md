# 10 — P6: verify & close

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** 09.

## Steps
1. **Smoke test from docs only**: pick `wd-vit-v3` (ONNX) and `animetimm-caformer-b36` (timm). In a fresh subprocess, run the exact "minimal run snippet" from their model cards; compare top-5 tags with the recorded outputs (tolerance: same top-5 set). If the snippet fails -> fix the card (and the JSON/source if needed) and re-run.
2. Completeness check: 17 spec cards or documented blockers; 17 matrix rows; 17 cards; `docs/environment.md`; `docs/test_log.md`.
3. Cleanup: delete `.hf_home` if it duplicates > 1 GB and nothing depends on it; keep `models/`; check free disk.
4. Append closing entry to `tracking.md`: summary table (slug -> downloaded? -> inference ok? -> latency -> notes), list of open questions, pointers to the docs.
5. Flip §6 statuses in `plan/00_master_plan.md` to DONE for everything.

## Acceptance
- [ ] 2-model smoke test passes using only documented snippets
- [ ] all checklists in master §1 ticked (or exceptions listed)
- [ ] closing entry written
- [ ] STATUS: 10 DONE — PROJECT COMPLETE
