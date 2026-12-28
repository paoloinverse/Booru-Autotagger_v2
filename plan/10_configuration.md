# 10 — Configuration persistence

**Status:** DONE · **Depends on:** 02, 07, 08 · **Blocks:** 12, 15, 16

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
- [x] `AppConfig` covers every field named in SPEC §1.2 *Configuration persistence* (engine, hardware, exports, mcp, dataset) — evidence: `tests/test_config.py::test_schema_matches_design_section_8` (compares the DESIGN §8 JSON block, the expected key sets and `AppConfig().to_dict()`), `::test_every_spec_configuration_field_has_a_home`, `::test_defaults_match_design_and_the_prompt`
- [x] `"config_version": 1`; an unknown version is an explicit error — evidence: `core/config.py` (`CONFIG_VERSION = 1`, `ConfigVersionError`), `tests/test_config.py::test_config_version_1_loads_without_issues`, `::test_unknown_config_version_is_an_explicit_error` (0, 2, 99, `"1"`, 1.0, `True`, `None`, `[1]` → `ConfigVersionError`, a `ConfigError`), `::test_missing_config_version_is_reported_and_assumed_to_be_1`
- [x] save → load round-trip is equal — evidence: `tests/test_config.py::test_save_load_round_trip_is_equal_for_every_section` (all sections: thresholds, per-tag layer, MCut, categories, max_tags, recursive, negatives file path, positives, immunity, preprocessing, devices, cpu_threads, RAM budget, placement, batch size, experimental_amd, exports, MCP binds + default return), `::test_default_config_round_trips`, `::test_save_is_deterministic_and_ends_with_a_newline`, `::test_save_creates_parent_directories`
- [x] missing fields take defaults; a stale device (`cuda:1` absent) is reported and marked unavailable, not dropped — evidence: `tests/test_config.py::test_missing_fields_take_defaults`, `::test_load_missing_file_returns_defaults_without_issues`, `::test_stale_device_is_reported_kept_and_marked_unavailable` (issue `hardware.devices[1].id` kind `stale_device`; kept in the config and the saved document; `device_list(...).get("cuda:1").available is False`), `::test_available_devices_produce_no_stale_issue`, `::test_load_without_a_probe_does_no_hardware_validation`, `::test_invalid_values_are_reported_and_defaulted`
- [x] immunity stored as `{"relative_path": {"immune_negatives": bool, "immune_positives": bool}}`, relative to the dataset root, only for nodes differing from the inherited default — evidence: `core/config.py::compact_immunity` (built on `core.pipeline.effective_flags`), `tests/test_config.py::test_immunity_round_trips_in_the_documented_shape`, `::test_immunity_keys_are_relative_to_the_dataset_root` (absolute / drive / `..` keys reported and dropped), `::test_compact_immunity_keeps_only_the_nodes_that_differ`, `::test_compact_immunity_keeps_an_explicit_override_of_a_folder`, `::test_compact_immunity_is_a_fixed_point_and_preserves_effective_flags` (5 maps × 14 paths), `::test_compacted_immunity_round_trips_through_the_config`
- [x] `positives` stored as `[{"tag": …, "coefficient": …}]` — evidence: `tests/test_config.py::test_positives_round_trip_as_tag_coefficient_objects` (duplicates kept in order), `::test_positives_accept_integer_coefficients_and_store_floats`, `::test_invalid_positive_entries_are_reported_and_dropped`, `::test_positives_not_a_list_is_reported_and_defaults_to_empty`
- [x] thresholds per model × category, per-tag layer toggle, MCut, category toggles, max tag count, recursive scan, negatives file path — evidence: `tests/test_config.py::test_thresholds_per_tag_layer_mcut_categories_max_tags_recursive_and_negatives_file`, `::test_invalid_thresholds_and_category_ids_are_dropped`, `::test_thresholds_accept_the_extra_categories_and_the_0_1_bounds`, `::test_categories_toggles_and_unknown_ids`, `::test_per_tag_layer_batch_size_placement_and_preprocessing_validation`, `::test_max_tags_bounds_are_inclusive` (10–300), `::test_negatives_file_null_is_accepted`, `::test_hardware_numeric_fields_round_trip`
- [x] MCP bind list + the default `return` set — evidence: `tests/test_config.py::test_mcp_binds_and_default_return_round_trip` (default `["tags_csv", "tags"]`, default bind `127.0.0.1:8765` enabled), `::test_mcp_bind_port_range_is_validated` (1–65535), `::test_mcp_bind_address_enabled_and_entry_defaults`, `::test_mcp_default_return_must_be_a_subset_of_the_four_fields`, `::test_mcp_default_return_invalid_or_empty_uses_the_default`
- [x] negative list `.txt` round-trip (one substring per line) — evidence: `core/config.py::load_negatives` / `save_negatives`, `tests/test_config.py::test_negatives_round_trip_one_substring_per_line` (UTF-8 incl. non-ASCII, trailing newline), `::test_negatives_blank_lines_and_whitespace_are_ignored`, `::test_negatives_missing_file_returns_an_empty_list`, `::test_negatives_empty_list_writes_an_empty_file`, `::test_negatives_creates_parent_directories_and_is_utf8`, `::test_negatives_default_path_is_next_to_the_config`
- [x] the last-used config path is remembered in `QSettings` — evidence: `core/config.py::last_config_path` / `set_last_config_path` (lazy `PySide6.QtCore.QSettings` import, org/app `paths.APP_NAME`), `tests/test_config.py::test_last_config_path_is_remembered_in_qsettings` (isolated `QSettings` file in `tmp_path`), `::test_last_config_path_is_stored_absolute`, `::test_last_config_path_survives_a_fresh_settings_object`, `::test_default_settings_uses_the_application_name`, `::test_config_import_does_not_import_qt_or_the_heavy_runtimes` (subprocess: `PySide6`, `torch`, `onnxruntime`, `psutil` not in `sys.modules`)

## Artifacts
`core/config.py`, `tests/test_config.py`

## Gotchas
- Never store the HF token in the config (D-022).
- Immunity paths are relative to the dataset root so the dataset can move.
- Unknown keys: preserve or report — do not silently drop a user's file content.

## As built — choices within the prompt's latitude (session 11)

- **Default `engine.negatives_file`** is `str(paths.config_dir() / "negatives.txt")` (`<config dir>/negatives.txt`, next to the default `config.json`); `null` is accepted and means "no negatives file". `load_negatives` / `save_negatives` default to that same path.
- **`config_version`**: present and not the integer 1 (including `null`, `"1"`, `True`) → `ConfigVersionError`; **absent** → assumed 1 and reported as an `invalid` issue ("missing config_version; assuming 1"), so "missing fields take defaults" holds for the version field too.
- **Missing file** (`load()` on a path that does not exist) returns `AppConfig()` with no issues; an unreadable file / invalid JSON / non-object document raises `ConfigReadError`; `ConfigError` is the base of both.
- **Probe injection**: `load(path, probe=...)` and `device_list(config, probe)` accept a `DeviceProbe` or a `ProbeResult`. `probe=None` skips hardware validation entirely — the module never calls `probe_system()` (no torch/onnxruntime/psutil import). Stale devices are reported as kind `stale_device` at `hardware.devices[i].id`; AMD entries hidden while `experimental_amd` is off are not reported (the config keeps them).
- **Unknown keys** are reported (`unknown_key`, with the dotted path) and **not preserved**: `save()` writes the current schema only (D-021), which is also how a stray token key never reaches a saved file (D-022).
- **Model slugs** in `thresholds` / `per_tag_layer` / `placement` / `batch_size` / `preprocessing` are not restricted to the 17 registry slugs (custom models, D-028); category ids are restricted to `categories.CATEGORY_ORDER` (7 canonical + `artist`, `style`, `year`).
- **`categories`**: the 7 canonical ids default to `true`; missing canonical ids are filled `true`; extra ids are accepted and kept only when present; an unknown id is an `unknown_key` issue and dropped.
- **Immunity keys** are normalised to POSIX relative form (`sub\dir` → `sub/dir`, `./sub/` → `sub`, root `.`/`""` → `""`); absolute, drive-letter and `..`-escaping keys are reported and dropped (keeping them would make `effective_flags` raise); duplicate keys after normalisation are reported, first wins. `compact_immunity(map, root=...)` accepts `ImmunityFlags` values and absolute paths inside `root`.
- **`mcp.binds`**: an empty list is accepted (no listener); a non-list or an all-invalid list falls back to the default loopback bind. Missing `address`/`port` in an entry default to `127.0.0.1` / `8765` with an issue.
- **`hardware.devices`**: entry keys are validated here (id/enabled/priority, unknown keys reported, duplicates dropped) so `DeviceList.from_config` never raises on a loaded config; `device_list()` still catches `ValueError` from a hand-built config and falls back to the probed devices.
- **`QSettings`** uses organisation = application = `paths.APP_NAME` (`app.py` sets no organisation name); the key is `config/last_path`; `set_last_config_path` stores an absolute path; tests inject an isolated `QSettings(tmp_path / "settings.ini", IniFormat)` — never the user's real store.
