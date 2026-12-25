"""Skeleton smoke tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from booru_dataset_tagger import __version__, app, paths


def test_version_constant() -> None:
    assert __version__ == "0.1.0"


def test_module_version_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "booru_dataset_tagger", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout


def test_console_script_version_command() -> None:
    script = shutil.which("booru-tagger")
    if script is None:
        pytest.skip("booru-tagger console script is not on PATH")
    result = subprocess.run(
        [script, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout


def test_main_version_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert app.main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_qt_offscreen() -> None:
    import PySide6  # noqa: F401
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    assert application is not None
    assert application.platformName() == "offscreen"


def test_main_builds_qt_application_offscreen() -> None:
    from PySide6.QtWidgets import QApplication

    assert app.main([]) == 0
    assert QApplication.instance() is not None


def test_package_tree() -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "booru_dataset_tagger"
    for relative in (
        "core",
        "core/backends",
        "mcp",
        "gui",
        "gui/panels",
        "data",
    ):
        directory = package / relative
        assert directory.is_dir(), directory
        assert (directory / "__init__.py").is_file(), directory


def test_pyproject_declares_console_script_and_package_data() -> None:
    root = paths.workspace_root()
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["booru-tagger"] == "booru_dataset_tagger.app:main"
    package_data = data["tool"]["setuptools"]["package-data"]
    assert "booru_dataset_tagger" in package_data
    assert any("data/" in pattern for pattern in package_data["booru_dataset_tagger"])
