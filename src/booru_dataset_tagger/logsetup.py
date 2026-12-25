"""Logging configuration with secret redaction.

Secrets registered through :func:`register_secret` are replaced by
``[REDACTED]`` in every message handled by the stream and rotating-file
handlers installed here.  Token values must never reach a log file or stderr.
"""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import paths

REDACTED = "[REDACTED]"
LOG_FILENAME = paths.LOG_FILENAME
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

_secrets: set[str] = set()
_secrets_lock = threading.Lock()
_HANDLER_MARKER = "_booru_dataset_tagger_handler"


def register_secret(secret: str | None) -> None:
    """Register a value that must never appear in log output."""
    if secret is None:
        return
    value = str(secret).strip()
    if not value:
        return
    with _secrets_lock:
        _secrets.add(value)


def clear_secrets() -> None:
    """Forget all registered secrets (used by tests)."""
    with _secrets_lock:
        _secrets.clear()


def _redact(text: str) -> str:
    with _secrets_lock:
        secrets = sorted(_secrets, key=len, reverse=True)
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, REDACTED)
    return text


class RedactionFilter(logging.Filter):
    """Replace every registered secret in a log record with ``[REDACTED]``."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not _secrets:
            return True

        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        redacted = _redact(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()

        if record.exc_info:
            try:
                exc_text = "".join(traceback.format_exception(*record.exc_info))
            except Exception:
                exc_text = str(record.exc_info)
            record.exc_text = _redact(exc_text)

        if record.stack_info:
            record.stack_info = _redact(str(record.stack_info))

        return True


def _remove_our_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()


def setup_logging(
    log_dir: str | Path | None = None,
    *,
    level: int | str = logging.INFO,
    filename: str = LOG_FILENAME,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    stderr: bool = True,
) -> logging.Logger:
    """Configure stderr and rotating-file logging and return the root logger."""
    logger = logging.getLogger()
    logger.setLevel(level)
    _remove_our_handlers(logger)

    formatter = logging.Formatter(LOG_FORMAT)
    redactor = RedactionFilter()

    if stderr:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(redactor)
        setattr(stream_handler, _HANDLER_MARKER, True)
        logger.addHandler(stream_handler)

    directory = Path(log_dir) if log_dir is not None else paths.log_dir()
    directory.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        directory / filename,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)
    setattr(file_handler, _HANDLER_MARKER, True)
    logger.addHandler(file_handler)

    return logger


def shutdown_logging() -> None:
    """Remove and close the handlers installed by :func:`setup_logging`."""
    _remove_our_handlers(logging.getLogger())
