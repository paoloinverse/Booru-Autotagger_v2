"""Subplan 10 — configuration persistence (DESIGN §8, D-021, D-001, D-022).

The default run uses a fake probe (never ``probe_system()``: no torch /
onnxruntime / psutil) and an isolated ``QSettings`` file in ``tmp_path``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import config
from booru_dataset_tagger.core.categories import CANONICAL_CATEGORIES, CATEGORY_ORDER
from booru_dataset_tagger.core.devices import GpuInfo, ProbeResult
from booru_dataset_tagger.core.pipeline import ImmunityFlags, effective_flags

# ---------------------------------------------------------------------------
# DESIGN §8 schema (the field names are the contract)
# ---------------------------------------------------------------------------

EXPECTED_TOP_KEYS = ["config_version", "dataset", "engine", "hardware", "exports", "mcp"]
EXPECTED_DATASET_KEYS = {"root", "recursive", "filter"}
EXPECTED_ENGINE_KEYS = {
    "model_storage_dir",
    "active_models",
    "thresholds",
    "per_tag_layer",
    "mcut",
    "categories",
    "max_tags",
    "negatives_file",
    "positives",
    "immunity",
    "preprocessing",
}
EXPECTED_HARDWARE_KEYS = {
    "devices",
    "cpu_threads",
    "ram_budget_mb",
    "placement",
    "batch_size",
    "experimental_amd",
}
EXPECTED_EXPORTS_KEYS = {"captions", "embeddings", "raw"}
EXPECTED_CAPTION_KEYS = {"enabled", "folder"}
EXPECTED_EMBEDDING_KEYS = {"enabled", "folder", "name_template", "float16_b64"}
EXPECTED_RAW_KEYS = {"enabled", "container", "folder"}
EXPECTED_MCP_KEYS = {"binds", "default_return"}
EXPECTED_BIND_KEYS = {"address", "port", "enabled"}
EXPECTED_DEVICE_KEYS = {"id", "enabled", "priority"}
EXPECTED_POSITIVE_KEYS = {"tag", "coefficient"}
EXPECTED_CATEGORY_KEYS = {
    "general",
    "quality",
    "character",
    "copyright",
    "rating",
    "meta",
    "model",
}


def _design_section_8() -> dict:
    """The JSON schema block of DESIGN.md §8, parsed."""
    text = (paths.workspace_root() / "DESIGN.md").read_text(encoding="utf-8")
    start = text.index("## 8. Configuration persistence")
    section = text[start:]
    block_start = section.index("```json") + len("```json")
    block_end = section.index("```", block_start)
    return json.loads(section[block_start:block_end])


# ---------------------------------------------------------------------------
# fake probes (never probe_system())
# ---------------------------------------------------------------------------


class FakeProbe:
    def __init__(self, result: ProbeResult) -> None:
        self.result = result

    def probe(self) -> ProbeResult:
        return self.result


def cpu_only_probe() -> FakeProbe:
    return FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(),
            ort_providers=("CPUExecutionProvider",),
        )
    )


def two_cuda_probe() -> FakeProbe:
    return FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(
                GpuInfo(index=0, name="RTX 4090", vram_total_mb=24564.0, vram_free_mb=20000.0),
                GpuInfo(index=1, name="RTX 4090", vram_total_mb=24564.0, vram_free_mb=18000.0),
            ),
            ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
    )


def rocm_probe() -> FakeProbe:
    return FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(GpuInfo(index=0, name="RX 7900 XTX", vram_total_mb=24576.0, kind="rocm"),),
            ort_providers=("ROCMExecutionProvider", "CPUExecutionProvider"),
        )
    )


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    """QApplication (a QCoreApplication) is needed for QSettings; offscreen via conftest."""
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


@pytest.fixture
def isolated_settings(tmp_path: Path, qapp):
    """An isolated QSettings store in tmp_path — never the user's real settings."""
    from PySide6.QtCore import QSettings

    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _full_config(tmp_path: Path) -> config.AppConfig:
    """A config with every field set away from its default."""
    return config.AppConfig(
        dataset=config.DatasetConfig(
            root=str(tmp_path / "dataset"), recursive=False, filter="*.png"
        ),
        engine=config.EngineConfig(
            model_storage_dir=str(tmp_path / "models"),
            active_models=["wd-vit-v3", "cl-tagger-v2"],
            thresholds={
                "wd-vit-v3": {"general": 0.35, "character": 0.47, "rating": 0.39},
                "cl-tagger-v2": {"general": 0.2, "artist": 0.5},
            },
            per_tag_layer={"cl-tagger-v2": True, "animetimm-swinv2-base-256": False},
            mcut=True,
            categories={
                **{category: True for category in CANONICAL_CATEGORIES},
                "artist": False,
            },
            max_tags=120,
            negatives_file=str(tmp_path / "neg.txt"),
            positives=[
                {"tag": "1girl", "coefficient": 1.0},
                {"tag": "solo", "coefficient": 0.25},
            ],
            immunity={
                "sub/dir": {"immune_negatives": True, "immune_positives": False},
                "sub/dir/img.png": {"immune_negatives": False, "immune_positives": True},
            },
            preprocessing={"wd-vit-v3": {"resize": "letterbox"}, "cl-tagger-v2": {}},
        ),
        hardware=config.HardwareConfig(
            devices=[
                {"id": "cpu", "enabled": True, "priority": 0},
                {"id": "cuda:0", "enabled": False, "priority": 1},
            ],
            cpu_threads=8,
            ram_budget_mb=60000,
            placement={"wd-vit-v3": ["cuda:0", "cpu"], "cl-tagger-v2": ["cpu"]},
            batch_size={"wd-vit-v3": 4},
            experimental_amd=True,
        ),
        exports=config.ExportsConfig(
            captions=config.CaptionExport(enabled=False, folder=str(tmp_path / "caps")),
            embeddings=config.EmbeddingExport(
                enabled=True,
                folder=str(tmp_path / "emb"),
                name_template="{stem}.emb.json",
                float16_b64=True,
            ),
            raw=config.RawExport(enabled=True, container="json", folder=str(tmp_path / "raw")),
        ),
        mcp=config.McpConfig(
            binds=[
                config.McpBind(address="127.0.0.1", port=8765, enabled=True),
                config.McpBind(address="0.0.0.0", port=9000, enabled=False),
            ],
            default_return=["tags_csv", "tags", "embeddings", "raw"],
        ),
    )


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _kinds(issues: list[config.ValidationIssue]) -> list[str]:
    return [issue.kind for issue in issues]


def _paths_of(issues: list[config.ValidationIssue]) -> list[str]:
    return [issue.path for issue in issues]


# ---------------------------------------------------------------------------
# schema coverage — DESIGN §8 and SPEC §1.2 *Configuration persistence*
# ---------------------------------------------------------------------------


def test_schema_matches_design_section_8() -> None:
    design = _design_section_8()
    assert list(design) == EXPECTED_TOP_KEYS
    assert set(design["dataset"]) == EXPECTED_DATASET_KEYS
    assert set(design["engine"]) == EXPECTED_ENGINE_KEYS
    assert set(design["hardware"]) == EXPECTED_HARDWARE_KEYS
    assert set(design["exports"]) == EXPECTED_EXPORTS_KEYS
    assert set(design["exports"]["captions"]) == EXPECTED_CAPTION_KEYS
    assert set(design["exports"]["embeddings"]) == EXPECTED_EMBEDDING_KEYS
    assert set(design["exports"]["raw"]) == EXPECTED_RAW_KEYS
    assert set(design["mcp"]) == EXPECTED_MCP_KEYS
    assert set(design["mcp"]["binds"][0]) == EXPECTED_BIND_KEYS
    assert set(design["hardware"]["devices"][0]) == EXPECTED_DEVICE_KEYS
    assert set(design["engine"]["positives"][0]) == EXPECTED_POSITIVE_KEYS
    assert set(design["engine"]["categories"]) == EXPECTED_CATEGORY_KEYS
    assert design["config_version"] == 1

    # to_dict() produces exactly the same key structure
    produced = config.AppConfig().to_dict()
    assert list(produced) == EXPECTED_TOP_KEYS
    assert set(produced["dataset"]) == EXPECTED_DATASET_KEYS
    assert set(produced["engine"]) == EXPECTED_ENGINE_KEYS
    assert set(produced["hardware"]) == EXPECTED_HARDWARE_KEYS
    assert set(produced["exports"]) == EXPECTED_EXPORTS_KEYS
    assert set(produced["exports"]["captions"]) == EXPECTED_CAPTION_KEYS
    assert set(produced["exports"]["embeddings"]) == EXPECTED_EMBEDDING_KEYS
    assert set(produced["exports"]["raw"]) == EXPECTED_RAW_KEYS
    assert set(produced["mcp"]) == EXPECTED_MCP_KEYS
    assert set(produced["mcp"]["binds"][0]) == EXPECTED_BIND_KEYS
    assert set(produced["hardware"]["devices"][0]) == EXPECTED_DEVICE_KEYS
    assert set(produced["engine"]["categories"]) == EXPECTED_CATEGORY_KEYS


def test_every_spec_configuration_field_has_a_home() -> None:
    """SPEC §1.2 *Configuration persistence*: every named field is in AppConfig."""
    full = _full_config(Path("/tmp/x"))
    # engine
    assert full.engine.model_storage_dir  # model storage directory
    assert full.engine.active_models  # active models
    assert full.engine.thresholds  # per-model and per-category thresholds
    assert full.engine.mcut is True  # MCut on/off
    assert full.engine.categories  # category toggles
    assert full.engine.max_tags == 120  # max tag count
    assert full.dataset.recursive is False  # recursive scan
    assert full.engine.negatives_file  # negative substrings file
    assert full.engine.positives  # positives
    assert full.engine.immunity  # per-node list immunity
    assert full.engine.preprocessing  # per-model preprocessing settings
    # hardware
    assert full.hardware.devices[0]["priority"] == 0  # ordered devices, priority
    assert full.hardware.cpu_threads == 8  # CPU threads
    assert full.hardware.ram_budget_mb == 60000  # RAM budget
    assert full.hardware.placement  # per-model placement
    assert full.hardware.batch_size  # per-model batch size
    assert full.hardware.experimental_amd is True  # experimental_amd
    # exports
    assert full.exports.embeddings.enabled  # embeddings on/off
    assert full.exports.embeddings.folder  # + folder
    assert full.exports.embeddings.name_template  # + name template
    assert full.exports.raw.enabled  # raw on/off
    assert full.exports.raw.container == "json"  # + container
    assert full.exports.captions.enabled is False  # captions on/off
    # mcp
    assert full.mcp.binds[0].address  # bind address
    assert full.mcp.binds[0].port  # bind port
    assert full.mcp.binds[0].enabled is True  # bind enabled
    assert full.mcp.default_return  # default return set
    # dataset
    assert full.dataset.root  # the dataset directory


def test_defaults_match_design_and_the_prompt() -> None:
    cfg = config.AppConfig()
    assert cfg.config_version == 1
    assert cfg.dataset == config.DatasetConfig(root=None, recursive=True, filter="")
    assert cfg.engine.model_storage_dir == str(paths.default_model_dir())
    assert cfg.engine.active_models == []
    assert cfg.engine.thresholds == {}
    assert cfg.engine.per_tag_layer == {}
    assert cfg.engine.mcut is False
    assert cfg.engine.categories == {category: True for category in CANONICAL_CATEGORIES}
    assert list(cfg.engine.categories) == list(CANONICAL_CATEGORIES)
    # the extras (artist, style, year) are per-model and not in the default map
    assert set(cfg.engine.categories) < set(CATEGORY_ORDER)
    assert cfg.engine.max_tags == 75
    assert cfg.engine.negatives_file == str(paths.config_dir() / "negatives.txt")
    assert cfg.engine.positives == []
    assert cfg.engine.immunity == {}
    assert cfg.engine.preprocessing == {}
    assert cfg.hardware.devices == [{"id": "cpu", "enabled": True, "priority": 0}]
    assert cfg.hardware.cpu_threads is None  # None = auto (physical cores)
    assert cfg.hardware.ram_budget_mb is None
    assert cfg.hardware.placement == {}
    assert cfg.hardware.batch_size == {}
    assert cfg.hardware.experimental_amd is False
    assert cfg.exports.captions == config.CaptionExport(enabled=True, folder=None)
    assert cfg.exports.embeddings == config.EmbeddingExport(
        enabled=False, folder=None, name_template="{stem}.embeddings.json", float16_b64=False
    )
    assert cfg.exports.raw == config.RawExport(enabled=False, container="npz", folder=None)
    assert cfg.mcp.binds == [config.McpBind(address="127.0.0.1", port=8765, enabled=True)]
    assert cfg.mcp.default_return == ["tags_csv", "tags"]
    assert config.AppConfig().to_dict()["config_version"] == 1


def test_validation_constants_mirror_the_pipeline_contract() -> None:
    from booru_dataset_tagger.core import pipeline

    assert config.DEFAULT_MAX_TAGS == pipeline.DEFAULT_MAX_TAGS == 75
    assert config.MIN_MAX_TAGS == pipeline.MIN_MAX_TAGS == 10
    assert config.MAX_MAX_TAGS == pipeline.MAX_MAX_TAGS == 300


# ---------------------------------------------------------------------------
# config_version
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [0, 2, 99, "1", 1.0, True, None, [1]])
def test_unknown_config_version_is_an_explicit_error(tmp_path: Path, version: object) -> None:
    path = _write(tmp_path / "config.json", {"config_version": version})
    with pytest.raises(config.ConfigVersionError) as info:
        config.load(path)
    assert isinstance(info.value, config.ConfigError)
    assert info.value.version == version
    assert str(version) in str(info.value)


def test_missing_config_version_is_reported_and_assumed_to_be_1(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.json", {"engine": {"mcut": True}})
    loaded, issues = config.load(path)
    assert loaded.config_version == 1
    assert loaded.engine.mcut is True
    assert _kinds(issues) == [config.ISSUE_INVALID]
    assert issues[0].path == "config_version"
    assert "1" in issues[0].message


def test_config_version_1_loads_without_issues(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.json", {"config_version": 1})
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded == config.AppConfig()


# ---------------------------------------------------------------------------
# save / load round-trip and the file contract
# ---------------------------------------------------------------------------


def test_save_load_round_trip_is_equal_for_every_section(tmp_path: Path) -> None:
    original = _full_config(tmp_path)
    target = tmp_path / "nested" / "config.json"
    written = original.save(target)
    assert written == target
    assert target.is_file()

    loaded, issues = config.load(target)
    assert issues == []
    assert loaded == original
    # every section survives (belt and braces: the equality above is section-wise)
    assert loaded.engine.thresholds == original.engine.thresholds
    assert loaded.engine.per_tag_layer == original.engine.per_tag_layer
    assert loaded.engine.mcut is True
    assert loaded.engine.categories == original.engine.categories
    assert loaded.engine.max_tags == 120
    assert loaded.dataset.recursive is False
    assert loaded.engine.negatives_file == str(tmp_path / "neg.txt")
    assert loaded.engine.positives == original.engine.positives
    assert loaded.engine.immunity == original.engine.immunity
    assert loaded.engine.preprocessing == original.engine.preprocessing
    assert loaded.hardware.devices == original.hardware.devices
    assert loaded.hardware.cpu_threads == 8
    assert loaded.hardware.ram_budget_mb == 60000
    assert loaded.hardware.placement == original.hardware.placement
    assert loaded.hardware.batch_size == original.hardware.batch_size
    assert loaded.hardware.experimental_amd is True
    assert loaded.exports == original.exports
    assert loaded.mcp.binds == original.mcp.binds
    assert loaded.mcp.default_return == original.mcp.default_return
    assert loaded.dataset.root == str(tmp_path / "dataset")


def test_default_config_round_trips(tmp_path: Path) -> None:
    original = config.AppConfig()
    path = original.save(tmp_path / "config.json")
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded == original


def test_save_is_deterministic_and_ends_with_a_newline(tmp_path: Path) -> None:
    cfg = _full_config(tmp_path)
    first = cfg.save(tmp_path / "a.json").read_text(encoding="utf-8")
    second = cfg.save(tmp_path / "b.json").read_text(encoding="utf-8")
    assert first == second
    assert first.endswith("\n")
    assert first == json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n"
    # no temporary file is left behind
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["a.json", "b.json"]


def test_save_creates_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c" / "config.json"
    config.AppConfig().save(target)
    assert target.is_file()


def test_save_uses_the_default_path_when_none_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOORU_TAGGER_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = config.AppConfig()
    written = cfg.save()
    assert written == paths.config_file()
    assert written == tmp_path / "cfg" / "config.json"
    loaded, issues = config.load()
    assert issues == []
    assert loaded == cfg


def test_load_missing_file_returns_defaults_without_issues(tmp_path: Path) -> None:
    loaded, issues = config.load(tmp_path / "nope.json")
    assert issues == []
    assert loaded == config.AppConfig()


def test_load_missing_file_with_probe_validates_the_default_devices(tmp_path: Path) -> None:
    loaded, issues = config.load(tmp_path / "nope.json", probe=cpu_only_probe())
    assert issues == []
    assert loaded == config.AppConfig()


def test_load_invalid_json_raises_config_read_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(config.ConfigReadError) as info:
        config.load(path)
    assert isinstance(info.value, config.ConfigError)
    assert "not valid JSON" in str(info.value)


def test_load_non_object_document_raises_config_read_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.json", [1, 2, 3])
    with pytest.raises(config.ConfigReadError):
        config.load(path)


def test_load_unreadable_path_raises_config_read_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigReadError):
        config.load(tmp_path)  # a directory, not a file


def test_load_non_utf8_bytes_raises_config_read_error(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"\xff\xfe\x00{")
    with pytest.raises(config.ConfigReadError):
        config.load(path)


def test_load_accepts_a_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("\ufeff" + json.dumps({"config_version": 1, "engine": {"mcut": True}}), encoding="utf-8")
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded.engine.mcut is True


def test_path_valued_fields_are_saved_as_strings(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.dataset.root = tmp_path / "ds"  # type: ignore[assignment]
    cfg.engine.negatives_file = tmp_path / "neg.txt"  # type: ignore[assignment]
    cfg.exports.captions.folder = tmp_path / "caps"  # type: ignore[assignment]
    loaded, issues = config.load(cfg.save(tmp_path / "config.json"))
    assert issues == []
    assert loaded.dataset.root == str(tmp_path / "ds")
    assert loaded.engine.negatives_file == str(tmp_path / "neg.txt")
    assert loaded.exports.captions.folder == str(tmp_path / "caps")


def test_save_reports_a_non_serialisable_config_as_config_error(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.engine.preprocessing = {"wd-vit-v3": {"bad": object()}}
    with pytest.raises(config.ConfigError):
        cfg.save(tmp_path / "config.json")


def test_validation_issue_str_and_kinds() -> None:
    issue = config.ValidationIssue(path="engine.max_tags", message="bad", kind=config.ISSUE_INVALID)
    assert str(issue) == "engine.max_tags: bad"
    assert str(config.ValidationIssue(path="", message="top")) == "top"
    assert issubclass(config.ConfigVersionError, config.ConfigError)
    assert issubclass(config.ConfigReadError, config.ConfigError)


# ---------------------------------------------------------------------------
# missing fields take defaults; invalid values are reported and defaulted
# ---------------------------------------------------------------------------


def test_missing_fields_take_defaults(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "dataset": {"recursive": False},
        "engine": {"mcut": True, "max_tags": 40},
        "hardware": {"cpu_threads": 4},
        "exports": {"embeddings": {"enabled": True}},
        "mcp": {"default_return": ["tags"]},
    }
    path = _write(tmp_path / "config.json", document)
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded.dataset.recursive is False
    assert loaded.dataset.root is None
    assert loaded.dataset.filter == ""
    assert loaded.engine.mcut is True
    assert loaded.engine.max_tags == 40
    assert loaded.engine.model_storage_dir == str(paths.default_model_dir())
    assert loaded.engine.categories == {c: True for c in CANONICAL_CATEGORIES}
    assert loaded.hardware.cpu_threads == 4
    assert loaded.hardware.devices == [{"id": "cpu", "enabled": True, "priority": 0}]
    assert loaded.hardware.experimental_amd is False
    assert loaded.exports.embeddings.enabled is True
    assert loaded.exports.embeddings.name_template == "{stem}.embeddings.json"
    assert loaded.exports.captions.enabled is True
    assert loaded.exports.raw.container == "npz"
    assert loaded.mcp.default_return == ["tags"]
    assert loaded.mcp.binds == [config.McpBind()]


def test_invalid_sections_fall_back_to_defaults_with_issues(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "dataset": [],
        "engine": "nope",
        "hardware": 3,
        "exports": None,
        "mcp": [],
    }
    path = _write(tmp_path / "config.json", document)
    loaded, issues = config.load(path)
    assert loaded == config.AppConfig()
    assert _paths_of(issues) == ["dataset", "engine", "hardware", "exports", "mcp"]
    assert set(_kinds(issues)) == {config.ISSUE_INVALID}


@pytest.mark.parametrize(
    "document, path, expected_default",
    [
        ({"engine": {"max_tags": 5}}, "engine.max_tags", 75),
        ({"engine": {"max_tags": 301}}, "engine.max_tags", 75),
        ({"engine": {"max_tags": "75"}}, "engine.max_tags", 75),
        ({"engine": {"max_tags": True}}, "engine.max_tags", 75),
        ({"engine": {"mcut": "yes"}}, "engine.mcut", False),
        ({"dataset": {"recursive": 1}}, "dataset.recursive", True),
        ({"dataset": {"filter": 3}}, "dataset.filter", ""),
        ({"dataset": {"root": 3}}, "dataset.root", None),
        ({"engine": {"model_storage_dir": ""}}, "engine.model_storage_dir", str(paths.default_model_dir())),
        ({"engine": {"negatives_file": ""}}, "engine.negatives_file", str(paths.config_dir() / "negatives.txt")),
        ({"hardware": {"cpu_threads": 0}}, "hardware.cpu_threads", None),
        ({"hardware": {"cpu_threads": True}}, "hardware.cpu_threads", None),
        ({"hardware": {"ram_budget_mb": -1}}, "hardware.ram_budget_mb", None),
        ({"hardware": {"ram_budget_mb": "big"}}, "hardware.ram_budget_mb", None),
        ({"hardware": {"experimental_amd": "on"}}, "hardware.experimental_amd", False),
        ({"exports": {"captions": {"enabled": "no"}}}, "exports.captions.enabled", True),
        ({"exports": {"embeddings": {"name_template": ""}}}, "exports.embeddings.name_template", "{stem}.embeddings.json"),
        ({"exports": {"raw": {"container": "csv"}}}, "exports.raw.container", "npz"),
    ],
)
def test_invalid_values_are_reported_and_defaulted(
    tmp_path: Path, document: dict, path: str, expected_default: object
) -> None:
    document = {"config_version": 1, **document}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert _kinds(issues) == [config.ISSUE_INVALID]
    assert issues[0].path == path
    current: object = loaded.to_dict()
    for part in path.split("."):
        current = current[part]
    assert current == expected_default


def test_invalid_thresholds_and_category_ids_are_dropped(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "thresholds": {
                "wd-vit-v3": {
                    "general": 0.35,
                    "character": 1.5,
                    "rating": -0.1,
                    "meta": "high",
                    "bogus_category": 0.4,
                    "artist": 0.2,
                },
                "bad_slug": "nope",
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.thresholds == {"wd-vit-v3": {"general": 0.35, "artist": 0.2}}
    assert _paths_of(issues) == [
        "engine.thresholds.wd-vit-v3.character",
        "engine.thresholds.wd-vit-v3.rating",
        "engine.thresholds.wd-vit-v3.meta",
        "engine.thresholds.wd-vit-v3.bogus_category",
        "engine.thresholds.bad_slug",
    ]
    assert set(_kinds(issues)) == {config.ISSUE_INVALID}


def test_thresholds_accept_the_extra_categories_and_the_0_1_bounds(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "thresholds": {"wd-vit-v3": {"general": 0.0, "artist": 1.0, "style": 0.5, "year": 0.25}}
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert issues == []
    assert loaded.engine.thresholds == {
        "wd-vit-v3": {"general": 0.0, "artist": 1.0, "style": 0.5, "year": 0.25}
    }


def test_categories_toggles_and_unknown_ids(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "categories": {
                "general": False,
                "rating": False,
                "artist": False,
                "bogus": True,
                "meta": "off",
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.categories["general"] is False
    assert loaded.engine.categories["rating"] is False
    assert loaded.engine.categories["artist"] is False
    assert loaded.engine.categories["meta"] is True  # invalid -> default True
    assert "bogus" not in loaded.engine.categories
    assert _paths_of(issues) == ["engine.categories.bogus", "engine.categories.meta"]
    assert _kinds(issues) == [config.ISSUE_UNKNOWN_KEY, config.ISSUE_INVALID]


def test_per_tag_layer_batch_size_placement_and_preprocessing_validation(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "per_tag_layer": {"cl-tagger-v2": True, "wd-vit-v3": "on", "": True},
            "preprocessing": {"wd-vit-v3": {"resize": "letterbox"}, "bad": 3, "": {}},
            "active_models": ["wd-vit-v3", "wd-vit-v3", 7, ""],
        },
        "hardware": {
            "placement": {
                "wd-vit-v3": ["cuda:0", "cpu", "cuda:0", 5],
                "empty": [],
                "notalist": "cpu",
            },
            "batch_size": {"wd-vit-v3": 4, "zero": 0, "text": "2"},
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.per_tag_layer == {"cl-tagger-v2": True}
    assert loaded.engine.preprocessing == {"wd-vit-v3": {"resize": "letterbox"}}
    assert loaded.engine.active_models == ["wd-vit-v3"]
    assert loaded.hardware.placement == {"wd-vit-v3": ["cuda:0", "cpu"]}
    assert loaded.hardware.batch_size == {"wd-vit-v3": 4}
    assert _paths_of(issues) == [
        "engine.active_models[1]",
        "engine.active_models[2]",
        "engine.active_models[3]",
        "engine.per_tag_layer.wd-vit-v3",
        "engine.per_tag_layer.",
        "engine.preprocessing.bad",
        "engine.preprocessing.",
        "hardware.placement.wd-vit-v3[2]",
        "hardware.placement.wd-vit-v3[3]",
        "hardware.placement.empty",
        "hardware.placement.notalist",
        "hardware.batch_size.zero",
        "hardware.batch_size.text",
    ]
    assert set(_kinds(issues)) == {config.ISSUE_INVALID}


def test_device_entries_are_validated_and_kept_in_order(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "hardware": {
            "devices": [
                {"id": "cpu", "enabled": True, "priority": 0, "junk": 1},
                {"id": "cuda:0", "enabled": "yes", "priority": "first"},
                {"id": "cuda:0", "enabled": True, "priority": 2},
                {"enabled": True},
                "not-an-object",
                {"id": "cuda:1", "enabled": False},
            ]
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.hardware.devices == [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "cuda:0", "enabled": True, "priority": 1},
        {"id": "cuda:1", "enabled": False, "priority": 5},
    ]
    assert _paths_of(issues) == [
        "hardware.devices[0].junk",
        "hardware.devices[1].enabled",
        "hardware.devices[1].priority",
        "hardware.devices[2]",
        "hardware.devices[3]",
        "hardware.devices[4]",
    ]
    assert _kinds(issues) == [
        config.ISSUE_UNKNOWN_KEY,
        config.ISSUE_INVALID,
        config.ISSUE_INVALID,
        config.ISSUE_INVALID,
        config.ISSUE_INVALID,
        config.ISSUE_INVALID,
    ]


def test_empty_or_invalid_device_list_uses_the_default_cpu_entry(tmp_path: Path) -> None:
    for devices in ([], "cpu", [{"enabled": True}]):
        document = {"config_version": 1, "hardware": {"devices": devices}}
        loaded, issues = config.load(_write(tmp_path / "config.json", document))
        assert loaded.hardware.devices == [{"id": "cpu", "enabled": True, "priority": 0}]
        assert any(issue.kind == config.ISSUE_INVALID for issue in issues)


# ---------------------------------------------------------------------------
# unknown keys are reported, never silently dropped, never copied into a save
# ---------------------------------------------------------------------------


def test_unknown_keys_are_reported_at_every_level(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "mystery": 1,
        "dataset": {"root": None, "depth": 3},
        "engine": {
            "mcut": False,
            "future_flag": True,
            "positives": [{"tag": "1girl", "coefficient": 1.0, "note": "x"}],
            "immunity": {"sub": {"immune_negatives": True, "immune_everything": True}},
        },
        "hardware": {"devices": [{"id": "cpu", "enabled": True, "priority": 0, "name": "x"}], "gpu": 1},
        "exports": {
            "captions": {"enabled": True, "prefix": ""},
            "embeddings": {"enabled": False, "precision": 6},
            "raw": {"enabled": False, "dtype": "f16"},
            "extra": {},
        },
        "mcp": {"binds": [{"address": "127.0.0.1", "port": 8765, "enabled": True, "tls": False}]},
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    unknown = [issue for issue in issues if issue.kind == config.ISSUE_UNKNOWN_KEY]
    assert _paths_of(unknown) == [
        "mystery",
        "dataset.depth",
        "engine.future_flag",
        "engine.positives[0].note",
        "engine.immunity.sub.immune_everything",
        "hardware.gpu",
        "hardware.devices[0].name",
        "exports.extra",
        "exports.captions.prefix",
        "exports.embeddings.precision",
        "exports.raw.dtype",
        "mcp.binds[0].tls",
    ]
    # the known fields still load
    assert loaded.engine.positives == [{"tag": "1girl", "coefficient": 1.0}]
    assert loaded.engine.immunity == {"sub": {"immune_negatives": True}}
    assert loaded.mcp.binds == [config.McpBind()]


def test_unknown_keys_are_not_copied_into_a_saved_document(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {"mcut": True, "legacy_threshold": 0.4},
        "experimental_feature": {"enabled": True},
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert _kinds(issues) == [config.ISSUE_UNKNOWN_KEY, config.ISSUE_UNKNOWN_KEY]
    saved = loaded.save(tmp_path / "saved.json").read_text(encoding="utf-8")
    assert "legacy_threshold" not in saved
    assert "experimental_feature" not in saved
    assert loaded.engine.mcut is True


# ---------------------------------------------------------------------------
# D-022 — no HF token field ever exists or is written
# ---------------------------------------------------------------------------


def _all_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key))
            keys |= _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            keys |= _all_keys(item)
    return keys


def test_the_schema_has_no_token_field() -> None:
    keys = _all_keys(config.AppConfig().to_dict())
    assert not any("token" in key.lower() for key in keys)
    assert not any("token" in name.lower() for name in dir(config.AppConfig()))


def test_a_stray_token_key_is_reported_and_never_written(tmp_path: Path) -> None:
    token = "hf_STRAY_sentinel_token_0009"
    document = {
        "config_version": 1,
        "hf_token": token,
        "engine": {"mcut": True, "token": token},
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert [(issue.path, issue.kind) for issue in issues] == [
        ("hf_token", config.ISSUE_UNKNOWN_KEY),
        ("engine.token", config.ISSUE_UNKNOWN_KEY),
    ]
    assert token not in json.dumps(loaded.to_dict())
    saved = loaded.save(tmp_path / "saved.json").read_text(encoding="utf-8")
    assert token not in saved
    assert "token" not in saved


# ---------------------------------------------------------------------------
# D-021 — devices are validated against an injectable probe, never dropped
# ---------------------------------------------------------------------------


def test_stale_device_is_reported_kept_and_marked_unavailable(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.hardware.devices = [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "cuda:1", "enabled": True, "priority": 1},
    ]
    path = cfg.save(tmp_path / "config.json")

    loaded, issues = config.load(path, probe=cpu_only_probe())
    assert [(issue.path, issue.kind) for issue in issues] == [
        ("hardware.devices[1].id", config.ISSUE_STALE_DEVICE)
    ]
    assert "cuda:1" in issues[0].message
    # kept in the config and in the saved document
    assert [entry["id"] for entry in loaded.hardware.devices] == ["cpu", "cuda:1"]
    assert loaded.to_dict()["hardware"]["devices"][1] == {
        "id": "cuda:1",
        "enabled": True,
        "priority": 1,
    }
    # marked unavailable in the DeviceList, never dropped
    devices, device_issues = config.device_list(loaded, cpu_only_probe())
    stale = devices.get("cuda:1")
    assert stale is not None
    assert stale.available is False
    assert stale.enabled is True
    assert [issue.kind for issue in device_issues] == [config.ISSUE_STALE_DEVICE]
    assert device_issues[0].path == "hardware.devices[1].id"


def test_available_devices_produce_no_stale_issue(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.hardware.devices = [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "cuda:0", "enabled": True, "priority": 1},
    ]
    path = cfg.save(tmp_path / "config.json")
    loaded, issues = config.load(path, probe=two_cuda_probe())
    assert issues == []
    devices, device_issues = config.device_list(loaded, two_cuda_probe())
    assert device_issues == []
    assert devices.get("cuda:0").available is True
    # detected but unconfigured devices are appended by DeviceList.from_config
    assert [entry.id for entry in devices] == ["cpu", "cuda:0", "cuda:1"]
    assert devices.get("cuda:1").enabled is True


def test_load_without_a_probe_does_no_hardware_validation(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.hardware.devices = [{"id": "cuda:7", "enabled": True, "priority": 0}]
    path = cfg.save(tmp_path / "config.json")
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded.hardware.devices == [{"id": "cuda:7", "enabled": True, "priority": 0}]


def test_device_list_accepts_a_probe_result_directly(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    devices, issues = config.device_list(cfg, cpu_only_probe().result)
    assert issues == []
    assert [entry.id for entry in devices] == ["cpu"]


def test_device_list_falls_back_to_the_probe_for_a_structurally_invalid_config() -> None:
    cfg = config.AppConfig()
    cfg.hardware.devices = [{"no_id": True}]  # hand-built, bypasses load()
    devices, issues = config.device_list(cfg, cpu_only_probe())
    assert [issue.kind for issue in issues] == [config.ISSUE_INVALID]
    assert issues[0].path == "hardware.devices"
    assert [entry.id for entry in devices] == ["cpu"]


def test_amd_devices_are_hidden_until_the_experimental_flag_is_on(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.hardware.devices = [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "rocm:0", "enabled": True, "priority": 1},
    ]
    cfg.hardware.experimental_amd = False
    path = cfg.save(tmp_path / "config.json")

    loaded, issues = config.load(path, probe=rocm_probe())
    assert issues == []  # hidden, not stale
    devices, _ = config.device_list(loaded, rocm_probe())
    assert devices.get("rocm:0") is None
    # the config keeps the entry
    assert [entry["id"] for entry in loaded.hardware.devices] == ["cpu", "rocm:0"]

    loaded.hardware.experimental_amd = True
    devices, issues = config.device_list(loaded, rocm_probe())
    assert issues == []
    assert devices.get("rocm:0") is not None
    assert devices.get("rocm:0").experimental is True


# ---------------------------------------------------------------------------
# D-001 — immunity: relative keys, shape, compaction
# ---------------------------------------------------------------------------


def test_immunity_round_trips_in_the_documented_shape(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "immunity": {
                "sub/dir": {"immune_negatives": True, "immune_positives": False},
                "sub/dir/img.png": {"immune_negatives": False, "immune_positives": True},
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert issues == []
    assert loaded.engine.immunity == document["engine"]["immunity"]
    reloaded, issues = config.load(loaded.save(tmp_path / "saved.json"))
    assert issues == []
    assert reloaded.engine.immunity == document["engine"]["immunity"]


def test_immunity_keys_are_relative_to_the_dataset_root(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "immunity": {
                "/abs/path": {"immune_negatives": True},
                "C:/win/path": {"immune_negatives": True},
                "../escape": {"immune_negatives": True},
                "sub\\dir": {"immune_negatives": True},
                "": {"immune_positives": True},
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    # backslashes normalise to the POSIX relative form; absolute and escaping keys are dropped
    assert loaded.engine.immunity == {
        "sub/dir": {"immune_negatives": True},
        "": {"immune_positives": True},
    }
    assert _paths_of(issues) == [
        "engine.immunity./abs/path",
        "engine.immunity.C:/win/path",
        "engine.immunity.../escape",
    ]
    assert set(_kinds(issues)) == {config.ISSUE_INVALID}


def test_immunity_duplicate_after_normalisation_is_reported_and_the_first_wins(
    tmp_path: Path,
) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "immunity": {
                "sub": {"immune_negatives": True},
                "./sub/": {"immune_negatives": False},
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.immunity == {"sub": {"immune_negatives": True}}
    assert _paths_of(issues) == ["engine.immunity../sub/"]
    assert "duplicate" in issues[0].message


def test_immunity_flag_values_must_be_booleans(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "immunity": {
                "sub": {"immune_negatives": "yes", "immune_positives": True},
                "other": "nope",
            }
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.immunity == {"sub": {"immune_positives": True}}
    assert _paths_of(issues) == [
        "engine.immunity.sub.immune_negatives",
        "engine.immunity.other",
    ]


def test_immunity_resolves_with_pipeline_effective_flags() -> None:
    immunity = {
        "sub": {"immune_negatives": True},
        "sub/dir": {"immune_positives": True},
        "sub/dir/img.png": {"immune_negatives": False},
    }
    assert effective_flags("sub/dir/img.png", immunity) == ImmunityFlags(False, True)
    assert effective_flags("sub/other.png", immunity) == ImmunityFlags(True, False)
    assert effective_flags("x/y.png", immunity) == ImmunityFlags(False, False)


def test_compact_immunity_keeps_only_the_nodes_that_differ() -> None:
    raw = {
        "sub": {"immune_negatives": True},
        "sub/dir": {"immune_negatives": True, "immune_positives": False},
        "other": {"immune_negatives": False, "immune_positives": True},
        "": {"immune_negatives": False},
    }
    assert config.compact_immunity(raw) == {
        "other": {"immune_positives": True},
        "sub": {"immune_negatives": True},
    }


def test_compact_immunity_keeps_an_explicit_override_of_a_folder() -> None:
    raw = {
        "sub": {"immune_negatives": True, "immune_positives": True},
        "sub/dir": {"immune_negatives": False},
        "sub/dir/deep": {"immune_negatives": False, "immune_positives": True},
    }
    compacted = config.compact_immunity(raw)
    assert compacted == {
        "sub": {"immune_negatives": True, "immune_positives": True},
        "sub/dir": {"immune_negatives": False},
    }


IMMUNITY_CASES = [
    {},
    {"sub": {"immune_negatives": True}},
    {
        "sub": {"immune_negatives": True, "immune_positives": False},
        "sub/dir": {"immune_negatives": True, "immune_positives": False},
        "sub/dir/img.png": {"immune_negatives": False, "immune_positives": True},
    },
    {
        "": {"immune_negatives": True},
        "a": {"immune_negatives": True},
        "a/b": {"immune_positives": True},
        "a/b/c": {"immune_negatives": False, "immune_positives": True},
        "a/b/c/d.png": {"immune_positives": False},
        "z": {"immune_positives": False},
    },
    {
        "a/b": {"immune_negatives": True},
        "a": {"immune_negatives": True},
        "a/b/c": {"immune_negatives": True},
    },
]

IMMUNITY_PATHS = [
    "",
    "a",
    "a/b",
    "a/b/c",
    "a/b/c/d.png",
    "a/b/other.png",
    "a/x.png",
    "sub",
    "sub/dir",
    "sub/dir/img.png",
    "sub/other.png",
    "z",
    "z/child.png",
    "unrelated/file.png",
]


@pytest.mark.parametrize("raw", IMMUNITY_CASES)
def test_compact_immunity_is_a_fixed_point_and_preserves_effective_flags(raw: dict) -> None:
    compacted = config.compact_immunity(raw)
    assert config.compact_immunity(compacted) == compacted
    for path in IMMUNITY_PATHS:
        assert effective_flags(path, raw) == effective_flags(path, compacted), path
    # every kept flag differs from the inherited value
    for node, flags in compacted.items():
        parent = node.rsplit("/", 1)[0] if "/" in node else ""
        inherited = ImmunityFlags() if node == "" else effective_flags(parent, compacted)
        for flag, value in flags.items():
            assert value != getattr(inherited, flag), (node, flag)


def test_compact_immunity_accepts_immunity_flags_and_absolute_paths(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    raw = {
        str(root / "sub"): ImmunityFlags(True, False),
        str(root / "sub" / "img.png"): ImmunityFlags(True, False),
        str(root / "sub" / "deep"): ImmunityFlags(False, True),
    }
    assert config.compact_immunity(raw, root=root) == {
        "sub": {"immune_negatives": True},
        "sub/deep": {"immune_negatives": False, "immune_positives": True},
    }
    with pytest.raises(ValueError, match="relative"):
        config.compact_immunity({str(root / "sub"): {"immune_negatives": True}})
    with pytest.raises(ValueError):
        config.compact_immunity({str(tmp_path / "outside"): {"immune_negatives": True}}, root=root)
    with pytest.raises(ValueError):
        config.compact_immunity({"sub": {"immune_everything": True}})
    with pytest.raises(TypeError):
        config.compact_immunity({"sub": 3})


def test_compacted_immunity_round_trips_through_the_config(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.engine.immunity = config.compact_immunity(
        {
            "sub": {"immune_negatives": True},
            "sub/dir": {"immune_negatives": True},
            "sub/dir/deep": {"immune_negatives": False},
        }
    )
    loaded, issues = config.load(cfg.save(tmp_path / "config.json"))
    assert issues == []
    assert loaded.engine.immunity == {
        "sub": {"immune_negatives": True},
        "sub/dir/deep": {"immune_negatives": False},
    }
    assert config.compact_immunity(loaded.engine.immunity) == loaded.engine.immunity


# ---------------------------------------------------------------------------
# positives — [{"tag": ..., "coefficient": ...}]
# ---------------------------------------------------------------------------


def test_positives_round_trip_as_tag_coefficient_objects(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.engine.positives = [
        {"tag": "1girl", "coefficient": 1.0},
        {"tag": "solo", "coefficient": 0.25},
        {"tag": "1girl", "coefficient": 2.0},  # duplicates are kept in order
    ]
    loaded, issues = config.load(cfg.save(tmp_path / "config.json"))
    assert issues == []
    assert loaded.engine.positives == cfg.engine.positives
    assert loaded.to_dict()["engine"]["positives"] == [
        {"tag": "1girl", "coefficient": 1.0},
        {"tag": "solo", "coefficient": 0.25},
        {"tag": "1girl", "coefficient": 2.0},
    ]


def test_positives_accept_integer_coefficients_and_store_floats(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {"positives": [{"tag": "1girl", "coefficient": 2}]},
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert issues == []
    assert loaded.engine.positives == [{"tag": "1girl", "coefficient": 2.0}]


def test_invalid_positive_entries_are_reported_and_dropped(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "engine": {
            "positives": [
                {"tag": "1girl", "coefficient": 1.0},
                {"tag": "no_coefficient"},
                {"tag": "negative", "coefficient": -1},
                {"tag": "text", "coefficient": "big"},
                {"coefficient": 1.0},
                {"tag": "", "coefficient": 1.0},
                "not-an-object",
                {"tag": "solo", "coefficient": 0.5},
            ]
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.positives == [
        {"tag": "1girl", "coefficient": 1.0},
        {"tag": "solo", "coefficient": 0.5},
    ]
    assert _paths_of(issues) == [
        "engine.positives[1]",
        "engine.positives[2]",
        "engine.positives[3]",
        "engine.positives[4]",
        "engine.positives[5]",
        "engine.positives[6]",
    ]
    assert set(_kinds(issues)) == {config.ISSUE_INVALID}


def test_positives_not_a_list_is_reported_and_defaults_to_empty(tmp_path: Path) -> None:
    document = {"config_version": 1, "engine": {"positives": {"tag": "1girl"}}}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.engine.positives == []
    assert _paths_of(issues) == ["engine.positives"]


# ---------------------------------------------------------------------------
# MCP bind list + the default return set (D-009, SPEC §1.2 *MCP HTTP server*)
# ---------------------------------------------------------------------------


def test_mcp_binds_and_default_return_round_trip(tmp_path: Path) -> None:
    cfg = config.AppConfig()
    cfg.mcp.binds = [
        config.McpBind(address="127.0.0.1", port=8765, enabled=True),
        config.McpBind(address="::1", port=8766, enabled=False),
        config.McpBind(address="0.0.0.0", port=8765, enabled=True),
    ]
    cfg.mcp.default_return = ["tags_csv", "tags", "embeddings", "raw"]
    loaded, issues = config.load(cfg.save(tmp_path / "config.json"))
    assert issues == []
    assert loaded.mcp.binds == cfg.mcp.binds
    assert loaded.mcp.default_return == cfg.mcp.default_return
    assert loaded.to_dict()["mcp"]["binds"][0] == {
        "address": "127.0.0.1",
        "port": 8765,
        "enabled": True,
    }


def test_mcp_bind_port_range_is_validated(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "mcp": {
            "binds": [
                {"address": "127.0.0.1", "port": 1, "enabled": True},
                {"address": "127.0.0.1", "port": 65535, "enabled": True},
                {"address": "127.0.0.1", "port": 0, "enabled": True},
                {"address": "127.0.0.1", "port": 65536, "enabled": True},
                {"address": "127.0.0.1", "port": "8765", "enabled": True},
                {"address": "127.0.0.1", "port": True, "enabled": True},
            ]
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert [bind.port for bind in loaded.mcp.binds] == [1, 65535, 8765, 8765, 8765, 8765]
    assert _paths_of(issues) == [
        "mcp.binds[2].port",
        "mcp.binds[3].port",
        "mcp.binds[4].port",
        "mcp.binds[5].port",
    ]


def test_mcp_bind_address_enabled_and_entry_defaults(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "mcp": {
            "binds": [
                {"port": 9000},
                {"address": "", "port": 9001, "enabled": "yes"},
                "not-an-object",
            ]
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.mcp.binds == [
        config.McpBind(address="127.0.0.1", port=9000, enabled=True),
        config.McpBind(address="127.0.0.1", port=9001, enabled=True),
    ]
    assert _paths_of(issues) == [
        "mcp.binds[1].address",
        "mcp.binds[1].enabled",
        "mcp.binds[2]",
    ]


def test_mcp_default_return_must_be_a_subset_of_the_four_fields(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "mcp": {"default_return": ["tags_csv", "scores", "tags", "tags", 3]},
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.mcp.default_return == ["tags_csv", "tags"]
    assert _paths_of(issues) == [
        "mcp.default_return[1]",
        "mcp.default_return[3]",
        "mcp.default_return[4]",
    ]


def test_mcp_default_return_invalid_or_empty_uses_the_default(tmp_path: Path) -> None:
    for value in ("tags_csv", ["scores"], []):
        document = {"config_version": 1, "mcp": {"default_return": value}}
        loaded, issues = config.load(_write(tmp_path / "config.json", document))
        assert loaded.mcp.default_return == ["tags_csv", "tags"]
        assert any(issue.kind == config.ISSUE_INVALID for issue in issues)


def test_mcp_binds_all_invalid_use_the_default_loopback_bind(tmp_path: Path) -> None:
    document = {"config_version": 1, "mcp": {"binds": ["nope", 3]}}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.mcp.binds == [config.McpBind()]
    assert "mcp.binds" in _paths_of(issues)


def test_mcp_empty_bind_list_is_accepted(tmp_path: Path) -> None:
    document = {"config_version": 1, "mcp": {"binds": []}}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.mcp.binds == []
    assert issues == []


def test_mcp_binds_not_a_list_uses_the_default(tmp_path: Path) -> None:
    document = {"config_version": 1, "mcp": {"binds": {"address": "127.0.0.1"}}}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert loaded.mcp.binds == [config.McpBind()]
    assert _paths_of(issues) == ["mcp.binds"]


# ---------------------------------------------------------------------------
# thresholds per model x category, per-tag layer, MCut, categories, max_tags,
# recursive scan, negatives file path — the checklist's engine/hardware fields
# ---------------------------------------------------------------------------


def test_thresholds_per_tag_layer_mcut_categories_max_tags_recursive_and_negatives_file(
    tmp_path: Path,
) -> None:
    document = {
        "config_version": 1,
        "dataset": {"root": str(tmp_path / "ds"), "recursive": False, "filter": "*.jpg"},
        "engine": {
            "thresholds": {
                "wd-vit-v3": {"general": 0.35, "character": 0.47, "rating": 0.39},
                "cl-tagger-v2": {"general": 0.1234, "artist": 0.5},
            },
            "per_tag_layer": {"cl-tagger-v2": True},
            "mcut": True,
            "categories": {"general": True, "rating": False, "artist": False},
            "max_tags": 300,
            "negatives_file": str(tmp_path / "negatives.txt"),
        },
    }
    path = _write(tmp_path / "config.json", document)
    loaded, issues = config.load(path)
    assert issues == []
    assert loaded.engine.thresholds == document["engine"]["thresholds"]
    assert loaded.engine.per_tag_layer == {"cl-tagger-v2": True}
    assert loaded.engine.mcut is True
    assert loaded.engine.categories["rating"] is False
    assert loaded.engine.categories["artist"] is False
    assert loaded.engine.categories["general"] is True
    assert loaded.engine.max_tags == 300
    assert loaded.dataset.recursive is False
    assert loaded.dataset.filter == "*.jpg"
    assert loaded.engine.negatives_file == str(tmp_path / "negatives.txt")

    reloaded, issues = config.load(loaded.save(tmp_path / "saved.json"))
    assert issues == []
    assert reloaded == loaded


def test_negatives_file_null_is_accepted(tmp_path: Path) -> None:
    document = {"config_version": 1, "engine": {"negatives_file": None}}
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert issues == []
    assert loaded.engine.negatives_file is None
    assert loaded.to_dict()["engine"]["negatives_file"] is None
    reloaded, issues = config.load(loaded.save(tmp_path / "saved.json"))
    assert issues == []
    assert reloaded.engine.negatives_file is None


def test_max_tags_bounds_are_inclusive(tmp_path: Path) -> None:
    for value in (10, 75, 300):
        document = {"config_version": 1, "engine": {"max_tags": value}}
        loaded, issues = config.load(_write(tmp_path / "config.json", document))
        assert issues == []
        assert loaded.engine.max_tags == value
    for value in (9, 301):
        document = {"config_version": 1, "engine": {"max_tags": value}}
        loaded, issues = config.load(_write(tmp_path / "config.json", document))
        assert loaded.engine.max_tags == 75
        assert _paths_of(issues) == ["engine.max_tags"]


def test_hardware_numeric_fields_round_trip(tmp_path: Path) -> None:
    document = {
        "config_version": 1,
        "hardware": {
            "cpu_threads": 6,
            "ram_budget_mb": 60000,
            "experimental_amd": True,
            "placement": {"wd-vit-v3": ["cuda:0", "cpu"]},
            "batch_size": {"wd-vit-v3": 4},
        },
    }
    loaded, issues = config.load(_write(tmp_path / "config.json", document))
    assert issues == []
    assert loaded.hardware.cpu_threads == 6
    assert loaded.hardware.ram_budget_mb == 60000
    assert loaded.hardware.experimental_amd is True
    assert loaded.hardware.placement == {"wd-vit-v3": ["cuda:0", "cpu"]}
    assert loaded.hardware.batch_size == {"wd-vit-v3": 4}
    reloaded, issues = config.load(loaded.save(tmp_path / "saved.json"))
    assert issues == []
    assert reloaded.hardware == loaded.hardware


def test_ram_budget_accepts_zero_and_floats_and_rejects_nan(tmp_path: Path) -> None:
    for value in (0, 0.0, 1234.5):
        document = {"config_version": 1, "hardware": {"ram_budget_mb": value}}
        loaded, issues = config.load(_write(tmp_path / "config.json", document))
        assert issues == []
        assert loaded.hardware.ram_budget_mb == value
    # NaN cannot be written as strict JSON but can reach from_dict directly
    loaded, issues = config.AppConfig.from_dict(
        {"config_version": 1, "hardware": {"ram_budget_mb": float("nan")}}
    )
    assert loaded.hardware.ram_budget_mb is None
    assert _paths_of(issues) == ["hardware.ram_budget_mb"]


# ---------------------------------------------------------------------------
# the negative list .txt
# ---------------------------------------------------------------------------


def test_negatives_round_trip_one_substring_per_line(tmp_path: Path) -> None:
    path = tmp_path / "negatives.txt"
    negatives = ["watermark", "text", "signature", "用户名", "lowres"]
    written = config.save_negatives(path, negatives)
    assert written == path
    text = path.read_text(encoding="utf-8")
    assert text == "watermark\ntext\nsignature\n用户名\nlowres\n"
    assert config.load_negatives(path) == negatives


def test_negatives_blank_lines_and_whitespace_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "negatives.txt"
    path.write_text("\n  watermark  \n\n\ttext\n   \n\nsignature", encoding="utf-8")
    assert config.load_negatives(path) == ["watermark", "text", "signature"]
    # save skips blank entries and strips
    config.save_negatives(path, [" watermark ", "", "   ", "text"])
    assert path.read_text(encoding="utf-8") == "watermark\ntext\n"


def test_negatives_missing_file_returns_an_empty_list(tmp_path: Path) -> None:
    assert config.load_negatives(tmp_path / "missing.txt") == []


def test_negatives_empty_list_writes_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "negatives.txt"
    config.save_negatives(path, [])
    assert path.read_text(encoding="utf-8") == ""
    assert config.load_negatives(path) == []


def test_negatives_creates_parent_directories_and_is_utf8(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "negatives.txt"
    config.save_negatives(path, ["émoji-🎈"])
    assert config.load_negatives(path) == ["émoji-🎈"]
    assert path.read_bytes() == "émoji-🎈\n".encode()


def test_negatives_rejects_non_string_entries(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        config.save_negatives(tmp_path / "negatives.txt", ["ok", 3])  # type: ignore[list-item]


def test_negatives_unreadable_path_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError):
        config.load_negatives(tmp_path)  # a directory


def test_negatives_default_path_is_next_to_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOORU_TAGGER_CONFIG_DIR", str(tmp_path / "cfg"))
    assert config.default_negatives_file() == tmp_path / "cfg" / "negatives.txt"
    config.save_negatives(None, ["watermark"])
    assert (tmp_path / "cfg" / "negatives.txt").read_text(encoding="utf-8") == "watermark\n"
    assert config.load_negatives() == ["watermark"]


# ---------------------------------------------------------------------------
# QSettings — the last-used config path (D-021), isolated in tmp_path
# ---------------------------------------------------------------------------


def test_last_config_path_is_remembered_in_qsettings(isolated_settings) -> None:
    assert config.last_config_path(settings=isolated_settings) is None
    target = Path("/data/configs/my-config.json")
    config.set_last_config_path(target, settings=isolated_settings)
    assert config.last_config_path(settings=isolated_settings) == target

    other = Path("/data/configs/other.json")
    config.set_last_config_path(other, settings=isolated_settings)
    assert config.last_config_path(settings=isolated_settings) == other

    config.set_last_config_path(None, settings=isolated_settings)
    assert config.last_config_path(settings=isolated_settings) is None


def test_last_config_path_is_stored_absolute(
    isolated_settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config.set_last_config_path("relative.json", settings=isolated_settings)
    assert config.last_config_path(settings=isolated_settings) == tmp_path / "relative.json"


def test_last_config_path_survives_a_fresh_settings_object(
    tmp_path: Path, qapp
) -> None:
    from PySide6.QtCore import QSettings

    settings_file = tmp_path / "settings.ini"
    first = QSettings(str(settings_file), QSettings.Format.IniFormat)
    config.set_last_config_path(tmp_path / "config.json", settings=first)
    second = QSettings(str(settings_file), QSettings.Format.IniFormat)
    assert config.last_config_path(settings=second) == tmp_path / "config.json"


def test_default_settings_uses_the_application_name(qapp) -> None:
    store = config._default_settings()
    assert store.organizationName() == paths.APP_NAME
    assert store.applicationName() == paths.APP_NAME
    assert config.SETTINGS_ORGANIZATION == paths.APP_NAME
    assert config.SETTINGS_APPLICATION == paths.APP_NAME


# ---------------------------------------------------------------------------
# lazy Qt import — core/config.py imports no PySide6 at module level
# ---------------------------------------------------------------------------


def test_config_import_does_not_import_qt_or_the_heavy_runtimes() -> None:
    script = (
        "import sys;"
        "import booru_dataset_tagger.core.config as c;"
        "print(int('PySide6' in sys.modules), int('torch' in sys.modules),"
        " int('onnxruntime' in sys.modules), int('psutil' in sys.modules),"
        " int(hasattr(c, 'QSettings')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=paths.workspace_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0 0 0 0 0"
