"""Logging and secret-redaction tests."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

import pytest

from booru_dataset_tagger import logsetup


@pytest.fixture(autouse=True)
def _clean_logging() -> None:
    logsetup.clear_secrets()
    yield
    logsetup.clear_secrets()
    logsetup.shutdown_logging()


def _flush(logger: logging.Logger) -> None:
    for handler in logger.handlers:
        handler.flush()


def test_logging_writes_stderr_and_rotating_file(tmp_path, capsys) -> None:
    logger = logsetup.setup_logging(tmp_path, max_bytes=1024, backup_count=2)
    logging.getLogger("booru_dataset_tagger.test").info("hello skeleton")
    _flush(logger)

    captured = capsys.readouterr()
    assert "hello skeleton" in captured.err

    log_file = tmp_path / logsetup.LOG_FILENAME
    assert log_file.is_file()
    assert "hello skeleton" in log_file.read_text(encoding="utf-8")

    rotating = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
    assert len(rotating) == 1
    assert rotating[0].maxBytes == 1024
    assert rotating[0].backupCount == 2


def test_registered_secret_never_appears(tmp_path, capsys) -> None:
    secret = "hf_this-is-a-test-secret-0123456789"
    logsetup.register_secret(secret)
    logger = logsetup.setup_logging(tmp_path)

    logging.getLogger("booru_dataset_tagger.test").warning("token=%s", secret)
    _flush(logger)

    captured = capsys.readouterr()
    log_text = (tmp_path / logsetup.LOG_FILENAME).read_text(encoding="utf-8")
    assert secret not in captured.err
    assert secret not in log_text
    assert logsetup.REDACTED in captured.err
    assert logsetup.REDACTED in log_text


def test_secret_in_exception_never_appears(tmp_path) -> None:
    secret = "ghp_this-is-another-test-secret-9876543210"
    logsetup.register_secret(secret)
    logger = logsetup.setup_logging(tmp_path, stderr=False)

    try:
        raise RuntimeError(f"failed with {secret}")
    except RuntimeError:
        logging.getLogger("booru_dataset_tagger.test").exception("boom")
    _flush(logger)

    log_text = (tmp_path / logsetup.LOG_FILENAME).read_text(encoding="utf-8")
    assert secret not in log_text
    assert logsetup.REDACTED in log_text


def test_rotating_file_rotates(tmp_path) -> None:
    logger = logsetup.setup_logging(tmp_path, max_bytes=200, backup_count=1, stderr=False)
    log = logging.getLogger("booru_dataset_tagger.test")
    for index in range(20):
        log.info("rotation message %02d %s", index, "x" * 50)
    _flush(logger)

    names = {p.name for p in tmp_path.iterdir()}
    assert logsetup.LOG_FILENAME in names
    assert any(name.startswith(logsetup.LOG_FILENAME + ".") for name in names)
