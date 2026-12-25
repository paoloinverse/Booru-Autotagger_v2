"""Application path helpers.

The defaults follow the platform conventions for a desktop application:

* config: ``$XDG_CONFIG_HOME/booru-dataset-tagger`` (Linux),
  ``~/Library/Application Support/booru-dataset-tagger`` (macOS),
  ``%APPDATA%/booru-dataset-tagger`` (Windows);
* logs: ``$XDG_STATE_HOME/booru-dataset-tagger/logs`` (Linux),
  ``~/Library/Logs/booru-dataset-tagger`` (macOS),
  ``%LOCALAPPDATA%/booru-dataset-tagger/logs`` (Windows);
* default model directory: ``<workspace>/models``.

Every helper honours a dedicated environment override, which keeps the app
and the tests away from the user's real directories.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "booru-dataset-tagger"
CONFIG_FILENAME = "config.json"
LOG_FILENAME = "booru-tagger.log"

_ENV_WORKSPACE = "BOORU_TAGGER_WORKSPACE"
_ENV_CONFIG_DIR = "BOORU_TAGGER_CONFIG_DIR"
_ENV_LOG_DIR = "BOORU_TAGGER_LOG_DIR"
_ENV_MODEL_DIR = "BOORU_TAGGER_MODEL_DIR"


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    if not value:
        return None
    return Path(value).expanduser().resolve()


def _workspace_from(start: Path) -> Path | None:
    for parent in start.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
            return parent
    return None


def workspace_root() -> Path:
    """Return the project workspace root.

    Resolution order: ``BOORU_TAGGER_WORKSPACE``, then the nearest ancestor of
    this package (or of the current directory) containing ``pyproject.toml``
    and ``src/``, then the current working directory.
    """
    override = _env_path(_ENV_WORKSPACE)
    if override is not None:
        return override

    here = Path(__file__).resolve()
    found = _workspace_from(here)
    if found is not None:
        return found.resolve()

    cwd = Path.cwd().resolve()
    found = _workspace_from(cwd)
    if found is not None:
        return found.resolve()

    return cwd


def config_dir() -> Path:
    """Return the application configuration directory."""
    override = _env_path(_ENV_CONFIG_DIR)
    if override is not None:
        return override

    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base).expanduser() / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME

    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / APP_NAME


def config_file() -> Path:
    """Return the default configuration file path."""
    return config_dir() / CONFIG_FILENAME


def log_dir() -> Path:
    """Return the application log directory."""
    override = _env_path(_ENV_LOG_DIR)
    if override is not None:
        return override

    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(
            Path.home() / "AppData" / "Local"
        )
        return Path(base).expanduser() / APP_NAME / "logs"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / APP_NAME

    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return base / APP_NAME / "logs"


def log_file() -> Path:
    """Return the default rotating log file path."""
    return log_dir() / LOG_FILENAME


def default_model_dir() -> Path:
    """Return the default model storage directory (``<workspace>/models``)."""
    override = _env_path(_ENV_MODEL_DIR)
    if override is not None:
        return override
    return workspace_root() / "models"


def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and parents) if needed and return it as a ``Path``."""
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result
