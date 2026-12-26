"""Model downloads: token resolution, resumable snapshot download, per-file verification.

The module owns three things (``SPEC.md`` §1.2 *Models: fetching, storage,
inspection*; ``DESIGN.md`` §7.2):

* :class:`TokenSource` — the Hugging Face token, resolved in the order fixed by
  D-022: the token typed into the GUI (session only) -> ``HF_TOKEN`` ->
  ``HF_token.txt`` in the workspace root -> ``HF_token.txt`` next to the config
  file.  Every resolved token is registered with the log redaction filter and
  never appears in logs, the config, the manifest or an error message.
* :func:`verify_model` — per-file verification of a downloaded repo against the
  bundled ``data/hf_inventory.json`` (the only source of per-file sizes;
  ``download_manifest.json`` is aggregate-only).  It produces the handoff
  manifest's record shape (``files_expected``, ``files_present``, ``files_ok``,
  ``bytes_expected``, ``bytes_on_disk``, ``missing``, ``size_mismatches``,
  ``extra``, ``error``, ``excluded_patterns``) with the app's status names
  ``ok`` / ``incomplete`` / ``error`` (+ ``gated_denied``).  ``extra`` is
  informational and never fails a download.
* :func:`download_model` — one repo via
  ``huggingface_hub.snapshot_download(repo_id, local_dir=<store>/<slug>,
  allow_patterns=..., token=..., cache_dir=<store>/.hf_cache)`` in a worker
  thread, with a ``progress(bytes_done, bytes_total)`` callback, a ``cancel()``
  hook and a ``gated_denied`` outcome with an actionable message on 401/403.

Cache layout with huggingface_hub 1.33.0 (D-023, D-032)
--------------------------------------------------------
``snapshot_download(local_dir=...)`` does *not* use ``cache_dir`` for the file
contents: it replicates the repo into ``local_dir`` and keeps its own metadata
and ``*.incomplete`` files under ``<local_dir>/.cache/huggingface/``.  It still
writes ``<cache_dir>/models--<org>--<repo>/refs/<revision>``, and the xet chunk
cache defaults to ``$HF_HOME/xet``.  Both are therefore pointed at the model
storage directory explicitly (``cache_dir=<store>/.hf_cache`` and
``HF_XET_CACHE=<store>/.hf_cache/xet``) so nothing ever writes into
``$HF_HOME`` (which this sandbox sets to ``<workspace>/.cache/huggingface``).
``ModelStore`` ignores the ``.cache/`` folder inside a model directory.

HTTP is the default transport (D-032): ``download_environment()`` patches
``constants.HF_HUB_DISABLE_XET`` to True for the duration of a download, so the
plain HTTP CDN path is used unless ``use_xet=True`` (CLI: ``--xet``) asks for
the xet transport, which stays fully supported.

Resumability: a completed file is skipped on the next run (its metadata records
the commit hash / etag), so an interrupted download resumes without re-fetching
finished files.  huggingface_hub 1.33.0 restarts the *interrupted* file itself
(its temporary name is unique to the run; there is no cross-run Range resume for
``local_dir`` HTTP downloads).
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download as _hf_snapshot_download
from huggingface_hub.errors import GatedRepoError

from .. import logsetup, paths
from . import registry
from .model_store import expected_file_sizes, size_within_tolerance

logger = logging.getLogger(__name__)

TOKEN_ENV_VAR = "HF_TOKEN"
TOKEN_FILENAME = "HF_token.txt"
CACHE_DIRNAME = ".hf_cache"
MANIFEST_FILENAME = "download_manifest.json"

#: Glob patterns whose files are not downloaded and not expected on disk.
#: Empty by default, like the handoff run (``excluded_patterns: []``).
DEFAULT_EXCLUDE_PATTERNS: tuple[str, ...] = ()

#: The handoff's download order — small repos first, which validates the
#: pipeline before the giants (``scripts/download_models.py``).
DOWNLOAD_ORDER: tuple[str, ...] = (
    "wd-vit-v3",
    "wd-convnext-v3",
    "wd-swinv2-v3",
    "ashen-wd-eva02-2026-canary",
    "wd-vit-large-v3",
    "wd-eva02-large-v3",
    "animetimm-swinv2-base-256",
    "animetimm-caformer-b36",
    "animetimm-eva02-large-448",
    "animetimm-convnextv2-huge",
    "animetimm-eva-giant-560",
    "animetimm-vit-giantopt-siglip-384",
    "danbooru-tagger-v1",
    "camie-tagger-v2",
    "cl-tagger",
    "pixai-tagger-v1",
    "cl-tagger-v2",
)

#: App status -> the handoff manifest's status name (documented in DESIGN §7.2).
HANDOFF_STATUS: dict[str, str] = {
    "ok": "ok",
    "incomplete": "partial",
    "error": "partial",
    "gated_denied": "blocked",
}

GATED_DENIED_HINT = (
    "access denied (HTTP {status}): this repository is gated or private. "
    "Accept the model's terms on huggingface.co, then provide a read token: "
    "type it in the Models panel (kept for the session only), set the HF_TOKEN "
    "environment variable, or put it in HF_token.txt in the workspace root or "
    "next to the config file."
)

ProgressCallback = Callable[[int, int], None]
CancelCallback = Callable[[], bool]


class DownloadStatus(StrEnum):
    """Outcome of one download / verification (``DESIGN.md`` §7.2)."""

    OK = "ok"
    INCOMPLETE = "incomplete"
    ERROR = "error"
    GATED_DENIED = "gated_denied"


class DownloadCancelled(Exception):
    """Raised inside a download thread when ``cancel()`` asked to stop."""


# ---------------------------------------------------------------------------
# Token resolution (D-022)
# ---------------------------------------------------------------------------


def clean_token(value: str | None) -> str | None:
    """Strip a token value; blank values are treated as absent."""
    if value is None:
        return None
    token = str(value).strip()
    return token or None


def redact(text: str, token: str | None = None) -> str:
    """Replace *token* in *text* with the redaction marker."""
    token = clean_token(token)
    if token:
        text = text.replace(token, logsetup.REDACTED)
    return text


class TokenSource:
    """Resolve the Hugging Face token in the D-022 order.

    1. the token typed into the GUI (kept in memory for the session only);
    2. the ``HF_TOKEN`` environment variable;
    3. ``HF_token.txt`` in the workspace root;
    4. ``HF_token.txt`` next to the config file.

    ``resolve()`` registers the token with :func:`logsetup.register_secret` so
    the redaction filter scrubs it from every log record.  The value is never
    logged, written to the config, the manifest or an error message.
    """

    def __init__(
        self,
        gui_token: str | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        workspace: str | Path | None = None,
        config_dir: str | Path | None = None,
        filename: str = TOKEN_FILENAME,
    ) -> None:
        self.gui_token = gui_token
        self._environ = os.environ if environ is None else environ
        self.workspace = (
            Path(workspace).expanduser()
            if workspace is not None
            else paths.workspace_root()
        )
        self.config_dir = (
            Path(config_dir).expanduser()
            if config_dir is not None
            else paths.config_dir()
        )
        self.filename = filename

    # -- candidate sources ------------------------------------------------

    def candidate_paths(self) -> list[Path]:
        """The ``HF_token.txt`` locations, in order (workspace, then config)."""
        candidates = [self.workspace / self.filename]
        config_candidate = self.config_dir / self.filename
        if config_candidate != candidates[0]:
            candidates.append(config_candidate)
        return candidates

    def _read_file(self, path: Path) -> str | None:
        try:
            if not path.is_file():
                return None
            return clean_token(path.read_text(encoding="utf-8"))
        except OSError:
            return None

    def candidates(self) -> list[tuple[str, str | None]]:
        """Return ``(source label, token value)`` pairs in resolution order."""
        entries: list[tuple[str, str | None]] = [
            ("GUI field", clean_token(self.gui_token)),
            (f"{TOKEN_ENV_VAR} environment variable", clean_token(self._environ.get(TOKEN_ENV_VAR))),
        ]
        for path in self.candidate_paths():
            entries.append((f"file {path}", self._read_file(path)))
        return entries

    def resolve(self) -> str | None:
        """Return the first available token and register it for redaction."""
        for label, token in self.candidates():
            if token:
                logsetup.register_secret(token)
                logger.info("Hugging Face token resolved from %s", label)
                return token
        logger.info(
            "no Hugging Face token found (GUI field, %s, %s)",
            TOKEN_ENV_VAR,
            TOKEN_FILENAME,
        )
        return None


# ---------------------------------------------------------------------------
# Verification (per file, against the bundled hf_inventory.json)
# ---------------------------------------------------------------------------


def now_utc() -> str:
    """UTC timestamp in the handoff manifest's format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def matches_any(relpath: str, patterns: Sequence[str]) -> bool:
    """Whether *relpath* matches any glob in *patterns*."""
    return any(fnmatch.fnmatch(relpath, pattern) for pattern in patterns)


def expected_files(
    repo: str, exclude_patterns: Sequence[str] = DEFAULT_EXCLUDE_PATTERNS
) -> list[tuple[str, int]]:
    """The repo's ``(rfilename, size)`` pairs from the inventory minus excludes.

    Raises ``KeyError`` when *repo* is not in the bundled inventory.
    """
    sizes = expected_file_sizes().get(repo)
    if sizes is None:
        raise KeyError(f"repo {repo!r} is not in the bundled hf_inventory.json")
    return [
        (rel, size)
        for rel, size in sizes.items()
        if not matches_any(rel, exclude_patterns)
    ]


def scan_local_files(base: str | Path) -> dict[str, int]:
    """Return ``relative path -> size`` for every file under *base*.

    The huggingface_hub metadata folder (``.cache/``) is not part of the model
    and is skipped, exactly like the handoff's ``scan_local``.
    """
    base = Path(base)
    files: dict[str, int] = {}
    if not base.is_dir():
        return files
    for entry in base.rglob("*"):
        if not entry.is_file():
            continue
        rel = entry.relative_to(base).as_posix()
        if rel == ".cache" or rel.startswith(".cache/"):
            continue
        try:
            files[rel] = entry.stat().st_size
        except OSError:
            continue
    return files


@dataclass(frozen=True)
class VerificationResult:
    """Per-file verification of one model folder (handoff manifest model)."""

    slug: str
    repo: str
    files_expected: int = 0
    files_present: int = 0
    files_ok: int = 0
    bytes_expected: int = 0
    bytes_on_disk: int = 0
    missing: tuple[str, ...] = ()
    size_mismatches: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    extra: tuple[str, ...] = ()
    excluded_patterns: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when every expected file is present with a matching size."""
        return self.error is None and not self.missing and not self.size_mismatches

    @property
    def status(self) -> DownloadStatus:
        if self.error is not None:
            return DownloadStatus.ERROR
        if self.missing or self.size_mismatches:
            return DownloadStatus.INCOMPLETE
        return DownloadStatus.OK


def verify_model(
    slug: str,
    store: str | Path | None = None,
    *,
    exclude_patterns: Sequence[str] = DEFAULT_EXCLUDE_PATTERNS,
) -> VerificationResult:
    """Verify ``<store>/<slug>`` file by file against the bundled inventory.

    ``ModelStore`` validates only the *required* files of a model; download
    verification compares the **full** inventory file list (minus
    ``exclude_patterns``), like the handoff's ``verify_repo``.  ``extra`` files
    are reported for information and never fail the verification.
    """
    spec = registry.get(slug)
    root = Path(store).expanduser() if store is not None else paths.default_model_dir()
    excluded = tuple(exclude_patterns)
    base = root / slug

    try:
        expected = expected_files(spec.repo, excluded)
    except KeyError as exc:
        return VerificationResult(
            slug=slug,
            repo=spec.repo,
            excluded_patterns=excluded,
            error=str(exc),
        )

    local = scan_local_files(base)
    expected_map = dict(expected)
    missing = [rel for rel, _ in expected if rel not in local]
    size_mismatches: dict[str, dict[str, int]] = {}
    for rel, size in expected:
        if rel in local and not size_within_tolerance(local[rel], size):
            size_mismatches[rel] = {"expected": size, "actual": local[rel]}
    files_ok = len(expected) - len(missing) - len(size_mismatches)
    extra = sorted(set(local) - set(expected_map))

    return VerificationResult(
        slug=slug,
        repo=spec.repo,
        files_expected=len(expected),
        files_present=len(expected) - len(missing),
        files_ok=files_ok,
        bytes_expected=sum(size for _, size in expected),
        bytes_on_disk=sum(local.values()),
        missing=tuple(missing),
        size_mismatches=size_mismatches,
        extra=tuple(extra),
        excluded_patterns=excluded,
    )


# ---------------------------------------------------------------------------
# Manifest (the app's own, outside the handoff)
# ---------------------------------------------------------------------------


def manifest_path(store: str | Path | None = None) -> Path:
    """Return ``<store>/download_manifest.json`` — the app's manifest."""
    root = Path(store).expanduser() if store is not None else paths.default_model_dir()
    return root / MANIFEST_FILENAME


def build_record(
    slug: str,
    *,
    status: DownloadStatus | str,
    verification: VerificationResult | None = None,
    started: str | None = None,
    finished: str | None = None,
    error: str | None = None,
    excluded_patterns: Sequence[str] = (),
) -> dict[str, Any]:
    """Build one manifest record with the handoff ``download_manifest.json`` shape.

    ``log`` is kept for shape compatibility and is always ``None``: the app
    logs centrally through :mod:`logsetup` (no per-repo subprocess log).
    """
    spec = registry.get(slug)
    v = verification
    return {
        "slug": slug,
        "repo": spec.repo,
        "status": str(status),
        "started": started,
        "finished": finished,
        "bytes_expected": v.bytes_expected if v is not None else 0,
        "bytes_on_disk": v.bytes_on_disk if v is not None else 0,
        "files_expected": v.files_expected if v is not None else 0,
        "files_present": v.files_present if v is not None else 0,
        "files_ok": v.files_ok if v is not None else 0,
        "missing": list(v.missing) if v is not None else [],
        "size_mismatches": dict(v.size_mismatches) if v is not None else {},
        "extra": list(v.extra) if v is not None else [],
        "error": error,
        "log": None,
        "excluded_patterns": list(excluded_patterns),
    }


def load_manifest(
    path: str | Path | None = None, *, store: str | Path | None = None
) -> dict[str, Any]:
    """Load the app manifest, or start a fresh one when absent/unreadable."""
    manifest_file = (
        Path(path) if path is not None else manifest_path(store)
    )
    if manifest_file.is_file():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("repos"), list):
                return data
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    return {"generated": now_utc(), "repos": []}


def save_manifest(
    manifest: dict[str, Any],
    path: str | Path | None = None,
    *,
    store: str | Path | None = None,
) -> Path:
    """Write the manifest atomically, repos in download order, counts updated."""
    manifest_file = Path(path) if path is not None else manifest_path(store)
    manifest["updated"] = now_utc()
    by_slug = {
        record["slug"]: record
        for record in manifest.get("repos", [])
        if isinstance(record, Mapping) and isinstance(record.get("slug"), str)
    }
    manifest["repos"] = [by_slug[slug] for slug in DOWNLOAD_ORDER if slug in by_slug] + [
        record for slug, record in by_slug.items() if slug not in DOWNLOAD_ORDER
    ]
    manifest["download_order"] = list(DOWNLOAD_ORDER)
    manifest.setdefault("exclude_patterns", [])
    manifest["status_counts"] = {
        status.value: sum(1 for r in manifest["repos"] if r.get("status") == status.value)
        for status in DownloadStatus
    }
    manifest["total_bytes_expected"] = sum(
        int(r.get("bytes_expected") or 0) for r in manifest["repos"]
    )
    manifest["total_bytes_on_disk"] = sum(
        int(r.get("bytes_on_disk") or 0) for r in manifest["repos"]
    )
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_file.with_name(manifest_file.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_file)
    return manifest_file


def update_manifest(manifest: dict[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Insert or replace one record (by slug) in *manifest*."""
    repos = [
        r
        for r in manifest.get("repos", [])
        if not (isinstance(r, Mapping) and r.get("slug") == record.get("slug"))
    ]
    repos.append(dict(record))
    manifest["repos"] = repos
    return manifest


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of :func:`download_model`."""

    slug: str
    repo: str
    status: DownloadStatus
    path: Path
    verification: VerificationResult | None = None
    error: str | None = None
    cancelled: bool = False
    started: str | None = None
    finished: str | None = None
    excluded_patterns: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == DownloadStatus.OK

    def record(self) -> dict[str, Any]:
        """The manifest record for this result."""
        return build_record(
            self.slug,
            status=self.status,
            verification=self.verification,
            started=self.started,
            finished=self.finished,
            error=self.error,
            excluded_patterns=self.excluded_patterns,
        )


def model_dir_for(slug: str, store: str | Path | None = None) -> Path:
    """Return ``<store>/<slug>`` — the local-dir download target."""
    root = Path(store).expanduser() if store is not None else paths.default_model_dir()
    return root / slug


def cache_dir_for(store: str | Path | None = None) -> Path:
    """Return ``<store>/.hf_cache`` — the cache derived from the store (D-023)."""
    root = Path(store).expanduser() if store is not None else paths.default_model_dir()
    return root / CACHE_DIRNAME


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def is_auth_error(exc: BaseException) -> bool:
    """True when *exc* (or its cause chain) is an HTTP 401/403 / gated denial."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, GatedRepoError):
            return True
        if _http_status(current) in (401, 403):
            return True
        current = current.__cause__ or current.__context__
    return False


def describe_exception(exc: BaseException, token: str | None = None) -> str:
    """A one-line, token-free description of *exc*."""
    message = " ".join(f"{type(exc).__name__}: {exc}".split())
    message = redact(message, token)
    if len(message) > 400:
        message = message[:397] + "..."
    return message


def gated_denied_message(exc: BaseException, token: str | None = None) -> str:
    """The actionable message for a 401/403 denial."""
    status = _http_status(exc) or 403
    detail = describe_exception(exc, token)
    return f"{GATED_DENIED_HINT.format(status=status)} [{detail}]"


def _bytes_done(local_dir: Path, expected: Sequence[tuple[str, int]]) -> int:
    """Bytes of the expected files already on disk (finished + in-progress)."""
    done = 0
    for rel, size in expected:
        path = local_dir / rel
        try:
            if path.is_file():
                done += min(path.stat().st_size, size)
        except OSError:
            continue
    incomplete_dir = local_dir / ".cache" / "huggingface" / "download"
    if incomplete_dir.is_dir():
        try:
            for entry in incomplete_dir.rglob("*.incomplete"):
                try:
                    if entry.is_file():
                        done += entry.stat().st_size
                except OSError:
                    continue
        except OSError:
            pass
    total = sum(size for _, size in expected)
    return min(done, total)


#: Transport preference (D-032): HTTP by default, xet on request (``use_xet``).
DEFAULT_USE_XET = False


@contextlib.contextmanager
def download_environment(cache_dir: Path, *, use_xet: bool = DEFAULT_USE_XET):
    """Point every download cache at the model store, never at ``HF_HOME``.

    ``huggingface_hub`` derives several runtime paths from ``HF_HOME`` at import
    time (this sandbox sets ``HF_HOME=<workspace>/.cache/huggingface``): the xet
    chunk cache (``HF_XET_CACHE``, default ``$HF_HOME/xet``) and the AI-agent
    registry cache (``constants.AGENT_HARNESSES_PATH``, written by
    ``build_hf_headers`` -> ``detect_agent()`` on the first request).  Both are
    redirected to the store's cache directory for the duration of the download,
    and telemetry/agent detection is disabled (``constants.HF_HUB_DISABLE_TELEMETRY``
    is read at call time) so no request goes anywhere but the Hub API itself.

    **HTTP is the default transport (D-032):** ``constants.HF_HUB_DISABLE_XET``
    (read at call time) is patched to True unless *use_xet* is true, so the
    plain HTTP CDN path is used; the xet transport stays supported behind
    ``use_xet=True`` (CLI ``--xet``).  Everything is restored afterwards.

    Note that huggingface_hub's xet session is created once per process, so the
    first xet download in a process pins the xet cache directory.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    updates = {
        "HF_XET_CACHE": str(cache_dir / "xet"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_XET": "0" if use_xet else "1",
    }
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)

    from huggingface_hub import constants as hf_constants

    patched = {
        "AGENT_HARNESSES_PATH": str(cache_dir / ".agent_harnesses.json"),
        "HF_HUB_DISABLE_TELEMETRY": True,
        "HF_HUB_DISABLE_XET": not use_xet,
    }
    previous_constants = {name: getattr(hf_constants, name) for name in patched}
    for name, value in patched.items():
        setattr(hf_constants, name, value)
    try:
        yield cache_dir
    finally:
        for name, value in previous_constants.items():
            setattr(hf_constants, name, value)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _abort_xet() -> None:
    """Cancel in-flight xet downloads (best effort; a no-op without a session)."""
    try:
        from huggingface_hub.utils._xet import abort_xet_session

        abort_xet_session()
    except Exception:  # pragma: no cover - best effort only
        logger.debug("could not abort the xet session", exc_info=True)


def _in_xet_progress_callback() -> bool:
    """Whether the current call comes from hf_xet's Python progress callback.

    hf_xet calls the callback from Rust; an exception raised there is printed by
    PyO3 (noisy) and does not abort the download.  The xet path is cancelled
    through :func:`_abort_xet` instead; the HTTP path raises
    :class:`DownloadCancelled` from the progress bar's ``update()``.
    """
    frame = sys._getframe(1)
    for _ in range(12):
        if frame is None:
            break
        if (
            frame.f_globals.get("__name__")
            == "huggingface_hub.utils._xet_progress_reporting"
        ):
            return True
        frame = frame.f_back
    return False


def _cancel_bar_class(stop_event: threading.Event) -> type:
    """A minimal tqdm-compatible bar handed to ``snapshot_download``.

    huggingface_hub aggregates per-file progress into the bars created from
    this class and calls ``update()`` from the download threads.  On the HTTP
    path raising :class:`DownloadCancelled` from ``update()`` aborts the
    in-flight download cleanly; on the xet path the monitor thread calls
    :func:`_abort_xet` instead (see :func:`_in_xet_progress_callback`).  The
    partial file stays in ``<local_dir>/.cache/huggingface/`` and is
    resumed/skipped on the next run.
    """

    class _CancelBar:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.n = int(kwargs.get("initial", 0) or 0)
            self.total = int(kwargs.get("total", 0) or 0)
            self.format_dict: dict[str, Any] = {"rate": None}

        def __enter__(self) -> "_CancelBar":
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

        def close(self) -> None:
            pass

        def refresh(self) -> None:
            pass

        def update(self, n: int | float = 1) -> None:
            if stop_event.is_set() and not _in_xet_progress_callback():
                raise DownloadCancelled()
            self.n += int(n or 0)

        def update_transfer(self, n: int | float = 1) -> None:
            if stop_event.is_set() and not _in_xet_progress_callback():
                raise DownloadCancelled()

        def set_postfix_str(self, *args: Any, **kwargs: Any) -> None:
            pass

        def set_description(self, *args: Any, **kwargs: Any) -> None:
            pass

        def set_description_str(self, *args: Any, **kwargs: Any) -> None:
            pass

    return _CancelBar


def _default_snapshot_download(repo_id: str, **kwargs: Any) -> Any:
    return _hf_snapshot_download(repo_id, **kwargs)


def download_model(
    slug: str,
    store: str | Path | None = None,
    token: str | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelCallback | None = None,
    *,
    exclude_patterns: Sequence[str] = DEFAULT_EXCLUDE_PATTERNS,
    snapshot_fn: Callable[..., Any] | None = None,
    use_xet: bool = DEFAULT_USE_XET,
    poll_interval: float = 0.2,
    cancel_grace: float = 2.0,
) -> DownloadResult:
    """Download one model into ``<store>/<slug>`` and verify it per file.

    ``snapshot_fn`` defaults to :func:`huggingface_hub.snapshot_download` and
    is injectable for tests.  ``progress`` is called with
    ``(bytes_done, bytes_total)`` while the download runs; ``cancel`` is polled
    and, once it returns True, the download is stopped (a resumable partial
    state is left behind) and the result is ``cancelled``.  The transport is
    HTTP by default; pass ``use_xet=True`` for the xet transport (D-032).
    """
    spec = registry.get(slug)
    root = Path(store).expanduser() if store is not None else paths.default_model_dir()
    local_dir = root / slug
    cache_dir = root / CACHE_DIRNAME
    excluded = tuple(exclude_patterns)
    started = now_utc()

    if token:
        logsetup.register_secret(token)

    try:
        expected = expected_files(spec.repo, excluded)
    except KeyError:
        verification = verify_model(slug, root, exclude_patterns=excluded)
        return DownloadResult(
            slug=slug,
            repo=spec.repo,
            status=DownloadStatus.ERROR,
            path=local_dir,
            verification=verification,
            error=verification.error,
            cancelled=False,
            started=started,
            finished=now_utc(),
            excluded_patterns=excluded,
        )

    bytes_total = sum(size for _, size in expected)

    if cancel is not None and cancel():
        verification = verify_model(slug, root, exclude_patterns=excluded)
        return DownloadResult(
            slug=slug,
            repo=spec.repo,
            status=verification.status,
            path=local_dir,
            verification=verification,
            cancelled=True,
            started=started,
            finished=now_utc(),
            excluded_patterns=excluded,
        )

    local_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    outcome: dict[str, Any] = {}
    allow_patterns = [rel for rel, _ in expected]

    def _worker() -> None:
        fn = snapshot_fn or _default_snapshot_download
        try:
            outcome["path"] = fn(
                spec.repo,
                local_dir=str(local_dir),
                cache_dir=str(cache_dir),
                token=token,
                allow_patterns=allow_patterns,
                tqdm_class=_cancel_bar_class(stop_event),
            )
        except BaseException as exc:  # noqa: BLE001 - reported through the result
            outcome["error"] = exc

    if progress is not None:
        progress(_bytes_done(local_dir, expected), bytes_total)

    cancelled = False
    cancel_deadline: float | None = None
    with download_environment(cache_dir, use_xet=use_xet):
        worker = threading.Thread(target=_worker, name=f"download-{slug}", daemon=True)
        worker.start()
        last_emit = time.monotonic()
        while worker.is_alive():
            now = time.monotonic()
            if progress is not None and (now - last_emit) >= poll_interval:
                progress(_bytes_done(local_dir, expected), bytes_total)
                last_emit = now
            if not cancelled and cancel is not None and cancel():
                cancelled = True
                stop_event.set()
                _abort_xet()
                cancel_deadline = now + cancel_grace
            worker.join(timeout=poll_interval)
            if (
                cancelled
                and cancel_deadline is not None
                and time.monotonic() >= cancel_deadline
            ):
                break
        worker.join(timeout=0)

    if progress is not None:
        progress(_bytes_done(local_dir, expected), bytes_total)

    error_exc = outcome.get("error")
    if isinstance(error_exc, DownloadCancelled):
        cancelled = True
        error_exc = None
    if cancelled:
        # A cancel aborts the transport with an error of its own; the outcome is
        # reported as cancelled/incomplete, not as a failure.
        error_exc = None

    verification = verify_model(slug, root, exclude_patterns=excluded)
    error_text: str | None = None
    if verification.error is not None:
        status = DownloadStatus.ERROR
        error_text = verification.error
    elif verification.ok:
        status = DownloadStatus.OK
    elif error_exc is not None and is_auth_error(error_exc):
        status = DownloadStatus.GATED_DENIED
        error_text = gated_denied_message(error_exc, token)
    elif error_exc is not None:
        status = DownloadStatus.ERROR
        error_text = describe_exception(error_exc, token)
    else:
        status = DownloadStatus.INCOMPLETE

    if error_text is not None:
        logger.warning("%s: download %s: %s", slug, status.value, error_text)
    else:
        logger.info(
            "%s: download %s (%d/%d files ok)",
            slug,
            status.value,
            verification.files_ok,
            verification.files_expected,
        )

    return DownloadResult(
        slug=slug,
        repo=spec.repo,
        status=status,
        path=local_dir,
        verification=verification,
        error=error_text,
        cancelled=cancelled,
        started=started,
        finished=now_utc(),
        excluded_patterns=excluded,
    )


__all__ = [
    "CACHE_DIRNAME",
    "DEFAULT_EXCLUDE_PATTERNS",
    "DEFAULT_USE_XET",
    "DOWNLOAD_ORDER",
    "DownloadCancelled",
    "DownloadResult",
    "DownloadStatus",
    "HANDOFF_STATUS",
    "MANIFEST_FILENAME",
    "TOKEN_ENV_VAR",
    "TOKEN_FILENAME",
    "TokenSource",
    "VerificationResult",
    "build_record",
    "cache_dir_for",
    "clean_token",
    "describe_exception",
    "download_environment",
    "download_model",
    "expected_files",
    "gated_denied_message",
    "is_auth_error",
    "load_manifest",
    "manifest_path",
    "matches_any",
    "model_dir_for",
    "now_utc",
    "redact",
    "save_manifest",
    "scan_local_files",
    "update_manifest",
    "verify_model",
]
