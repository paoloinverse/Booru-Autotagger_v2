"""Application path helper tests."""

from __future__ import annotations

import sys

from booru_dataset_tagger import paths


def test_workspace_root_finds_project() -> None:
    root = paths.workspace_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "booru_dataset_tagger").is_dir()


def test_workspace_root_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BOORU_TAGGER_WORKSPACE", str(tmp_path))
    assert paths.workspace_root() == tmp_path.resolve()


def test_default_model_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BOORU_TAGGER_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("BOORU_TAGGER_MODEL_DIR", raising=False)
    assert paths.default_model_dir() == tmp_path.resolve() / "models"


def test_default_model_dir_override(monkeypatch, tmp_path) -> None:
    target = tmp_path / "custom-models"
    monkeypatch.setenv("BOORU_TAGGER_MODEL_DIR", str(target))
    assert paths.default_model_dir() == target.resolve()


def test_config_dir_override(monkeypatch, tmp_path) -> None:
    target = tmp_path / "cfg"
    monkeypatch.setenv("BOORU_TAGGER_CONFIG_DIR", str(target))
    assert paths.config_dir() == target.resolve()
    assert paths.config_file() == target.resolve() / paths.CONFIG_FILENAME


def test_config_dir_xdg_default(monkeypatch, tmp_path) -> None:
    if not sys.platform.startswith("linux"):
        return
    monkeypatch.delenv("BOORU_TAGGER_CONFIG_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert paths.config_dir() == tmp_path.resolve() / paths.APP_NAME


def test_log_dir_override(monkeypatch, tmp_path) -> None:
    target = tmp_path / "logs"
    monkeypatch.setenv("BOORU_TAGGER_LOG_DIR", str(target))
    assert paths.log_dir() == target.resolve()
    assert paths.log_file() == target.resolve() / paths.LOG_FILENAME


def test_log_dir_xdg_default(monkeypatch, tmp_path) -> None:
    if not sys.platform.startswith("linux"):
        return
    monkeypatch.delenv("BOORU_TAGGER_LOG_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert paths.log_dir() == tmp_path.resolve() / paths.APP_NAME / "logs"


def test_ensure_dir(tmp_path) -> None:
    target = tmp_path / "a" / "b"
    assert paths.ensure_dir(target) == target
    assert target.is_dir()
