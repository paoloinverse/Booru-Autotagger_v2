# 15 — GUI: thresholds, categories, positives/negatives, models, devices, run, MCP

**Status:** TODO · **Depends on:** 03, 04, 07, 08, 10, 12, 13, 14 · **Blocks:** 16

## Goal
All control panels and the run controller: threshold controls per model × category, MCut, category toggles, max tag count, positives / negatives, the models panel, the devices panel, run + cancel, the MCP bind panel, config save/load.

## Inputs
- `SPEC.md` §1.1 *Granular Thresholding*, *Category Filtering*, *Positive Tag Promotion*, *Negative Substring Filtering*, *CPU / GPU Selection*, *Dual Execution Modes*, *Complete Configuration Persistence*; §1.2 *GUI*, *Threshold resolution*, *MCP bind addresses*
- D-002, D-004, D-005, D-009, D-010, D-016, D-028

## Steps
1. `gui/panels/*`, `gui/controller.py`.
2. Threshold panel: per model × category spinbox + non-linear slider + master; live re-filter.
3. Category toggles + max tag count.
4. Positives panel + negatives editor.
5. Models panel (states, load/unload, storage dir, download, token field).
6. Devices panel.
7. Run panel + Cancel Batch.
8. MCP panel.
9. Config save/load.

## Checklist
- [ ] threshold panel: per model × category spinboxes (4 decimals) + non-linear sliders + a master control; a new value updates the displayed results immediately — evidence: test
- [ ] defaults come from the model's artifacts; the per-tag layer toggle appears for the two models that ship it (on by default for cl-tagger-v2) — evidence: test
- [ ] the MCut toggle overrides manual threshold updates while on — evidence: test
- [ ] category toggles (7 canonical + extras) and max tag count 10–300, default 75 — evidence: test
- [ ] positives `+ Add`: comma-separated tags, per-line coefficient, vocabulary validation, collision with the negative list removes the entry (announced, undoable) — evidence: test
- [ ] negatives editor: add/remove, saved to the `.txt` — evidence: test
- [ ] models panel: 17 rows with state, load/unload, storage dir chooser, download progress, masked token field (session only) — evidence: test
- [ ] devices panel: GPU rows, order, priority, CPU threads, RAM budget, per-model placement + batch size, experimental AMD — evidence: test
- [ ] run panel: dataset root, recursive toggle, Run, progress bar, Cancel Batch — evidence: test
- [ ] MCP panel: bind list editor, Apply, Refresh, exposed warning, status — evidence: test
- [ ] config save/load from the UI round-trips — evidence: test

## Artifacts
`gui/panels/*.py`, `gui/controller.py`, tests.

## Gotchas
- Threshold edits must not re-run inference — re-filter from `ImageResult.per_model`.
- The token field is masked and never persisted (D-022).
- The exposed warning must be visible whenever a non-loopback bind is enabled.
- Cancel goes through `TaggerWorker.request_cancel()`.
