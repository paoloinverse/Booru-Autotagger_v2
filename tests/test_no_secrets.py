"""Guard against token values leaking into tracked files or git history."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from booru_dataset_tagger import paths

WORKSPACE = paths.workspace_root()
TOKEN_FILES = ("HF_token.txt", "GITHUB_token.txt")


def _token_values() -> list[tuple[str, bytes]]:
    values: list[tuple[str, bytes]] = []
    for name in TOKEN_FILES:
        token_file = WORKSPACE / name
        if not token_file.is_file():
            continue
        value = token_file.read_text(encoding="utf-8").strip()
        if value:
            values.append((name, value.encode("utf-8")))
    return values


def _tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "-C", str(WORKSPACE), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    return [
        WORKSPACE / entry
        for entry in result.stdout.decode("utf-8").split("\0")
        if entry
    ]


def _has_commits() -> bool:
    result = subprocess.run(
        ["git", "-C", str(WORKSPACE), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def test_no_token_value_in_tracked_files() -> None:
    tokens = _token_values()
    if not tokens:
        pytest.skip("no token files present in the workspace")
    tracked = _tracked_files()
    assert tracked, "git ls-files returned no tracked files; cannot verify"

    for token_name, token_bytes in tokens:
        for path in tracked:
            if not path.is_file():
                continue
            content = path.read_bytes()
            assert token_bytes not in content, (
                f"token from {token_name} found in tracked file "
                f"{path.relative_to(WORKSPACE)}"
            )


def test_no_token_value_in_git_history() -> None:
    tokens = _token_values()
    if not tokens:
        pytest.skip("no token files present in the workspace")
    if not _has_commits():
        pytest.skip("no git commit yet")

    result = subprocess.run(
        ["git", "-C", str(WORKSPACE), "log", "--all", "-p"],
        capture_output=True,
        check=True,
    )
    for token_name, token_bytes in tokens:
        assert token_bytes not in result.stdout, (
            f"token from {token_name} found in git history"
        )
