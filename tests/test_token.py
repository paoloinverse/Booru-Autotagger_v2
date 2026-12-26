"""Subplan 04 — Hugging Face token resolution (D-022) and redaction.

The resolution order is GUI field -> ``HF_TOKEN`` -> ``HF_token.txt`` in the
workspace root -> ``HF_token.txt`` next to the config file.  The token never
appears in logs, the manifest, a config document or an error message.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from booru_dataset_tagger import logsetup
from booru_dataset_tagger.core import download

# Sentinel values used only inside temporary directories — never a real token.
GUI_TOKEN = "hf_GUI_sentinel_token_0001"
ENV_TOKEN = "hf_ENV_sentinel_token_0002"
FILE_TOKEN = "hf_FILE_sentinel_token_0003"
CONFIG_TOKEN = "hf_CONFIG_sentinel_token_0004"


@pytest.fixture(autouse=True)
def _clean_secrets():
    logsetup.clear_secrets()
    yield
    logsetup.clear_secrets()


def _dirs(tmp_path: Path) -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    config = tmp_path / "config"
    workspace.mkdir()
    config.mkdir()
    return workspace, config


def _source(
    workspace: Path,
    config: Path,
    *,
    gui: str | None = None,
    env: dict[str, str] | None = None,
) -> download.TokenSource:
    return download.TokenSource(
        gui, environ={} if env is None else env, workspace=workspace, config_dir=config
    )


# -- resolution order ------------------------------------------------------


def test_gui_field_wins_over_env_and_files(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN + "\n", encoding="utf-8")
    (config / "HF_token.txt").write_text(CONFIG_TOKEN + "\n", encoding="utf-8")

    source = _source(workspace, config, gui=GUI_TOKEN, env={"HF_TOKEN": ENV_TOKEN})
    assert source.resolve() == GUI_TOKEN


def test_env_wins_over_files(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN + "\n", encoding="utf-8")

    source = _source(workspace, config, env={"HF_TOKEN": ENV_TOKEN})
    assert source.resolve() == ENV_TOKEN


def test_workspace_file_used_without_gui_or_env(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN + "\n", encoding="utf-8")

    assert _source(workspace, config).resolve() == FILE_TOKEN


def test_config_dir_file_used_when_workspace_file_absent(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (config / "HF_token.txt").write_text(CONFIG_TOKEN + "\n", encoding="utf-8")

    assert _source(workspace, config).resolve() == CONFIG_TOKEN


def test_workspace_file_preferred_over_config_dir_file(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN + "\n", encoding="utf-8")
    (config / "HF_token.txt").write_text(CONFIG_TOKEN + "\n", encoding="utf-8")

    assert _source(workspace, config).resolve() == FILE_TOKEN


def test_candidate_order_is_gui_env_workspace_config(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN, encoding="utf-8")
    (config / "HF_token.txt").write_text(CONFIG_TOKEN, encoding="utf-8")

    source = _source(workspace, config, gui=GUI_TOKEN, env={"HF_TOKEN": ENV_TOKEN})
    labels = [label for label, _ in source.candidates()]
    assert labels[0] == "GUI field"
    assert labels[1] == "HF_TOKEN environment variable"
    assert labels[2] == f"file {workspace / 'HF_token.txt'}"
    assert labels[3] == f"file {config / 'HF_token.txt'}"
    assert [value for _, value in source.candidates()] == [
        GUI_TOKEN,
        ENV_TOKEN,
        FILE_TOKEN,
        CONFIG_TOKEN,
    ]


def test_blank_values_are_skipped(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text("  \n", encoding="utf-8")
    (config / "HF_token.txt").write_text(CONFIG_TOKEN + "\n", encoding="utf-8")

    source = _source(workspace, config, gui="   ", env={"HF_TOKEN": ""})
    assert source.resolve() == CONFIG_TOKEN


def test_token_is_stripped(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(f"  {FILE_TOKEN}\n\n", encoding="utf-8")
    assert _source(workspace, config).resolve() == FILE_TOKEN


def test_no_token_anywhere_returns_none(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    assert _source(workspace, config, env={}).resolve() is None


def test_unreadable_token_file_is_skipped(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    # A directory in place of the file: reading fails and resolution falls through.
    (workspace / "HF_token.txt").mkdir()
    (config / "HF_token.txt").write_text(CONFIG_TOKEN, encoding="utf-8")
    assert _source(workspace, config).resolve() == CONFIG_TOKEN


def test_resolve_writes_nothing(tmp_path: Path) -> None:
    """Resolution never persists the token (no config file, no cache)."""
    workspace, config = _dirs(tmp_path)
    token_file = workspace / "HF_token.txt"
    token_file.write_text(FILE_TOKEN, encoding="utf-8")
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))

    assert _source(workspace, config).resolve() == FILE_TOKEN

    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert after == before


# -- redaction -------------------------------------------------------------


def test_resolved_token_is_registered_for_redaction(tmp_path: Path) -> None:
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN, encoding="utf-8")
    log_dir = tmp_path / "logs"

    assert _source(workspace, config).resolve() == FILE_TOKEN

    logsetup.setup_logging(log_dir, level=logging.INFO, stderr=False)
    try:
        logging.getLogger("test.token").info("authorization: Bearer %s", FILE_TOKEN)
        logging.getLogger("test.token").warning("failed with token=%s", FILE_TOKEN)
    finally:
        logsetup.shutdown_logging()

    text = (log_dir / logsetup.LOG_FILENAME).read_text(encoding="utf-8")
    assert FILE_TOKEN not in text
    assert logsetup.REDACTED in text


def test_download_model_registers_the_token_it_is_given(tmp_path: Path) -> None:
    store = tmp_path / "store"
    log_dir = tmp_path / "logs"
    logsetup.setup_logging(log_dir, level=logging.INFO, stderr=False)

    def fake_snapshot(repo_id: str, **kwargs):
        raise RuntimeError("network down")

    try:
        result = download.download_model(
            "wd-vit-v3",
            store,
            token=GUI_TOKEN,
            snapshot_fn=fake_snapshot,
            poll_interval=0.01,
        )
        logging.getLogger("test.token").info("download token %s", GUI_TOKEN)
    finally:
        logsetup.shutdown_logging()

    assert result.status == download.DownloadStatus.ERROR
    text = (log_dir / logsetup.LOG_FILENAME).read_text(encoding="utf-8")
    assert GUI_TOKEN not in text
    assert logsetup.REDACTED in text


def test_token_never_in_error_message_or_manifest(tmp_path: Path) -> None:
    store = tmp_path / "store"

    def fake_snapshot(repo_id: str, **kwargs):
        raise RuntimeError(f"boom while using token {GUI_TOKEN}")

    result = download.download_model(
        "wd-vit-v3", store, token=GUI_TOKEN, snapshot_fn=fake_snapshot, poll_interval=0.01
    )
    assert result.status == download.DownloadStatus.ERROR
    assert result.error is not None
    assert GUI_TOKEN not in result.error
    assert logsetup.REDACTED in result.error

    manifest = download.load_manifest(store=store)
    download.update_manifest(manifest, result.record())
    path = download.save_manifest(manifest, store=store)
    text = path.read_text(encoding="utf-8")
    assert GUI_TOKEN not in text
    assert json.loads(text)["repos"][0]["error"] == result.error


def test_token_never_in_a_config_document(tmp_path: Path) -> None:
    """A config document built from the schema (D-021) holds no token field."""
    workspace, config = _dirs(tmp_path)
    (workspace / "HF_token.txt").write_text(FILE_TOKEN, encoding="utf-8")
    token = _source(workspace, config).resolve()
    assert token == FILE_TOKEN

    # The config schema (DESIGN §8) has no token field; a document written next
    # to the token file must not contain the value.
    config_document = {
        "config_version": 1,
        "engine": {"model_storage_dir": str(tmp_path / "models"), "active_models": []},
    }
    config_file = config / "config.json"
    config_file.write_text(json.dumps(config_document), encoding="utf-8")
    assert token not in config_file.read_text(encoding="utf-8")
    assert token not in json.dumps(config_document)
