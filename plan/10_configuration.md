# 10 — Configuration persistence

**Status:** TODO · **Depends on:** 02, 07, 08 · **Blocks:** 12, 15, 16

## Goal
One versioned `.json` document holding the whole engine configuration, validated on load, plus the negative-list `.txt`.

## Inputs
- `SPEC.md` §1.1 *Complete Configuration Persistence*; §1.2 *Configuration persistence*; §1.2 *List immunity* (storage shape)
- D-001, D-021; `DESIGN.md` §8

## Steps
1. `core/config.py`: `AppConfig` dataclasses mirroring `DESIGN.md` §8; `save(path)`, `load(path) -> (AppConfig, list[ValidationIssue])`.
2. Validation: version, missing fields → defaults, stale devices reported.
3. Immunity map: nearest-ancestor resolution helper + "only differing nodes written".
4. Negative list `.txt` read/write.
5. `QSettings` for the last-used path.
6. Tests.

## Checklist
- [ ] `AppConfig` covers every field named in SPEC §1.2 *Configuration persistence* (engine, hardware, exports, mcp, dataset) — evidence: `tests/test_config.py`
- [ ] `"config_version": 1`; an unknown version is an explicit error — evidence: test
- [ ] save → load round-trip is equal — evidence: test
- [ ] missing fields take defaults; a stale device (`cuda:1` absent) is reported and marked unavailable, not dropped — evidence: test
- [ ] immunity stored as `{"relative_path": {"immune_negatives": bool, "immune_positives": bool}}`, relative to the dataset root, only for nodes differing from the inherited default — evidence: test
- [ ] `positives` stored as `[{"tag": …, "coefficient": …}]` — evidence: test
- [ ] thresholds per model × category, per-tag layer toggle, MCut, category toggles, max tag count, recursive scan, negatives file path — evidence: test
- [ ] MCP bind list + the default `return` set — evidence: test
- [ ] negative list `.txt` round-trip (one substring per line) — evidence: test
- [ ] the last-used config path is remembered in `QSettings` — evidence: test

## Artifacts
`core/config.py`, `tests/test_config.py`

## Gotchas
- Never store the HF token in the config (D-022).
- Immunity paths are relative to the dataset root so the dataset can move.
- Unknown keys: preserve or report — do not silently drop a user's file content.
