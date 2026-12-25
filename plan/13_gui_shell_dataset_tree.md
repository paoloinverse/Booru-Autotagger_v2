# 13 — GUI: shell, dataset tree, multi-selection, immunity, preview

**Status:** TODO · **Depends on:** 09, 10 · **Blocks:** 14, 15, 16

## Goal
The main window and the dataset tree: lazy model, three checkboxes per node (process, immune negatives, immune positives), tri-state propagation, filter proxy, selection → `set[Path]`, preview window.

## Inputs
- `SPEC.md` §1.1 *Dataset Tree Navigation*, *Flexible Multi-Selection*, *Per-Node List Immunity*, *Safe Image Handling*; §1.2 *GUI*
- D-001, D-007, D-016

## Steps
1. `gui/main_window.py`, `gui/dataset_model.py`, `gui/preview.py`.
2. `DatasetTreeModel` with `canFetchMore` / `fetchMore`, three checkboxes, tri-state, immunity inheritance.
3. Proxy filter.
4. Selection → `set[Path]`.
5. Preview window.

## Checklist
- [ ] `MainWindow` constructs offscreen with menus, status bar and the panel docks — evidence: `tests/test_main_window.py`
- [ ] `DatasetTreeModel` is lazy: children are read from disk on expand; a 1000-file folder materialises only the visible rows — evidence: test
- [ ] three checkboxes per node: *process* (tri-state), *immune to negatives*, *immune to positives* (tri-state, inherited) — evidence: test
- [ ] folder state propagates to descendants; a child can override — evidence: test
- [ ] effective immunity = nearest ancestor-or-self; only differing nodes are written to the config (D-001) — evidence: test
- [ ] proxy filter by extension / name — evidence: test
- [ ] selection resolves to `set[Path]`; folders expand at run time — evidence: test
- [ ] `PreviewWindow` scales aspect-preserving — evidence: test
- [ ] the recursive scan toggle drives the tree expansion / selection — evidence: test

## Artifacts
`gui/main_window.py`, `gui/dataset_model.py`, `gui/preview.py`, tests.

## Gotchas
- `QT_QPA_PLATFORM=offscreen` in every GUI test.
- Qt's `CheckStateRole` is tri-state; the two immunity flags need their own roles.
- Do not expand folders at selection time — resolve at run time.
