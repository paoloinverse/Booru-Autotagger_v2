# 14 — GUI: per-image tag view, undo/redo, pinning

**Status:** TODO · **Depends on:** 09, 13 · **Blocks:** 15, 16

## Goal
The per-image tag view: element model (tag · score · source · origin), `QUndoStack` per image, per-tag pinning, and the CSV text as a view over the elements.

## Inputs
- `SPEC.md` §1.1 *Per-Image Tag Views with Undo/Redo*; §1.2 *GUI* (undo/redo, tags are elements)
- D-007

## Steps
1. `gui/tag_model.py`: `TagTableModel`, `TagListController`, undo commands, the pin set.
2. `WordWrapDelegate`.
3. Text commit: parse + diff → per-tag commands.
4. Dynamic refresh from `ImageResult` with pinned tags skipped.
5. Tests.

## Checklist
- [ ] `TagTableModel` columns tag · score · source model · origin (auto/manual); `WordWrapDelegate` — evidence: test
- [ ] only rows above threshold are materialised (bounded by max tag count) — evidence: test
- [ ] `QUndoStack` per image; one `QUndoCommand` per edit (add, remove, rename, score change) — evidence: test
- [ ] `Ctrl+Z` / `Ctrl+Y` via `createUndoAction()` / `createRedoAction()` — evidence: test
- [ ] a tag with an applied command is pinned: the auto refresh skips it and keeps updating the other tags; undoing its last command releases the pin — evidence: test
- [ ] a CSV text commit parses + diffs against the element list into per-tag commands; reorder / whitespace creates no command — evidence: test
- [ ] dynamic updates come from the latest inference result and are coalesced — evidence: test
- [ ] manual edits survive a new inference run for pinned tags — evidence: test

## Artifacts
`gui/tag_model.py`, tests.

## Gotchas
- Tags are elements, not substrings (D-007).
- One undo stack per image, not one global.
- Do not rebuild the table on every signal — update rows.
