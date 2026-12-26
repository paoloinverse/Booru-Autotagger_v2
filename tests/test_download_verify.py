"""Subplan 04 — download verification, progress/cancel hooks, cache derivation, gating.

Verification runs against a temporary fake repo tree (sparse files for the real
bundled inventory sizes) and against a small monkeypatched inventory.  The
download hooks are driven through an injected ``snapshot_fn`` — no network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from booru_dataset_tagger import logsetup, paths
from booru_dataset_tagger.core import download, registry
from booru_dataset_tagger.core.model_store import size_within_tolerance

SLUG = "wd-vit-v3"
REPO = registry.get(SLUG).repo
SCRIPT = paths.workspace_root() / "scripts" / "download_models.py"

FAKE_SIZES = {"small.bin": 1000, "tags.csv": 200, "nested/info.json": 50}

HANDOFF_RECORD_KEYS = {
    "slug",
    "repo",
    "status",
    "started",
    "finished",
    "bytes_expected",
    "bytes_on_disk",
    "files_expected",
    "files_present",
    "files_ok",
    "missing",
    "size_mismatches",
    "extra",
    "error",
    "log",
    "excluded_patterns",
}


@pytest.fixture(autouse=True)
def _clean_secrets():
    logsetup.clear_secrets()
    yield
    logsetup.clear_secrets()


def _sparse(path: Path, size: int) -> None:
    """Create a sparse file of *size* bytes (no disk blocks allocated)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)


def _materialise(store: Path, slug: str = SLUG) -> dict[str, int]:
    sizes = dict(download.expected_file_sizes()[registry.get(slug).repo])
    for rel, size in sizes.items():
        _sparse(store / slug / rel, size)
    return sizes


def _use_fake_inventory(
    monkeypatch: pytest.MonkeyPatch,
    slug: str = SLUG,
    sizes: dict[str, int] | None = None,
) -> dict[str, int]:
    fake = dict(FAKE_SIZES if sizes is None else sizes)
    inventory = {registry.get(slug).repo: fake}
    monkeypatch.setattr(download, "expected_file_sizes", lambda: inventory)
    return fake


def _http_error(cls, status: int):
    request = httpx.Request("GET", "https://huggingface.co/api/models/x")
    return cls("denied", response=httpx.Response(status, request=request))


# -- constants and status names -------------------------------------------


def test_download_order_covers_the_17_models() -> None:
    assert len(download.DOWNLOAD_ORDER) == 17
    assert set(download.DOWNLOAD_ORDER) == set(registry.all_slugs())
    assert download.DOWNLOAD_ORDER[0] == "wd-vit-v3"
    assert download.DOWNLOAD_ORDER[-1] == "cl-tagger-v2"


def test_status_names_follow_the_plan_and_map_to_the_handoff() -> None:
    assert [status.value for status in download.DownloadStatus] == [
        "ok",
        "incomplete",
        "error",
        "gated_denied",
    ]
    assert download.HANDOFF_STATUS == {
        "ok": "ok",
        "incomplete": "partial",
        "error": "partial",
        "gated_denied": "blocked",
    }


def test_cache_and_model_dirs_are_derived_from_the_store(tmp_path: Path) -> None:
    store = tmp_path / "models"
    assert download.cache_dir_for(store) == store / ".hf_cache"
    assert download.model_dir_for(SLUG, store) == store / SLUG
    assert download.manifest_path(store) == store / "download_manifest.json"


# -- verification against the bundled inventory (real sizes, sparse files) --


def test_verify_ok_against_bundled_inventory(tmp_path: Path) -> None:
    sizes = _materialise(tmp_path)
    result = download.verify_model(SLUG, tmp_path)

    assert result.ok and result.status == download.DownloadStatus.OK
    assert result.files_expected == len(sizes) == 8
    assert result.files_present == 8
    assert result.files_ok == 8
    assert result.bytes_expected == sum(sizes.values()) == 1_135_674_940
    assert result.bytes_on_disk == result.bytes_expected
    assert result.missing == ()
    assert dict(result.size_mismatches) == {}
    assert result.extra == ()
    assert result.error is None


def test_verify_missing_file_reports_missing(tmp_path: Path) -> None:
    sizes = _materialise(tmp_path)
    (tmp_path / SLUG / "selected_tags.csv").unlink()

    result = download.verify_model(SLUG, tmp_path)
    assert result.status == download.DownloadStatus.INCOMPLETE
    assert result.missing == ("selected_tags.csv",)
    assert result.files_expected == 8
    assert result.files_present == 7
    assert result.files_ok == 7
    assert result.bytes_expected == sum(sizes.values())
    assert result.bytes_on_disk == sum(sizes.values()) - sizes["selected_tags.csv"]


def test_verify_size_mismatch_reports_expected_and_actual(tmp_path: Path) -> None:
    sizes = _materialise(tmp_path)
    expected = sizes["model.onnx"]
    _sparse(tmp_path / SLUG / "model.onnx", expected - 4096)

    result = download.verify_model(SLUG, tmp_path)
    assert result.status == download.DownloadStatus.INCOMPLETE
    assert dict(result.size_mismatches) == {
        "model.onnx": {"expected": expected, "actual": expected - 4096}
    }
    assert result.files_ok == 7
    assert result.missing == ()


def test_verify_extra_files_are_informational(tmp_path: Path) -> None:
    sizes = _materialise(tmp_path)
    (tmp_path / SLUG / "notes.txt").write_bytes(b"hello")

    result = download.verify_model(SLUG, tmp_path)
    assert result.ok and result.status == download.DownloadStatus.OK
    assert result.extra == ("notes.txt",)
    assert result.bytes_on_disk == sum(sizes.values()) + 5


def test_verify_exclude_patterns_remove_expected_files(tmp_path: Path) -> None:
    sizes = _materialise(tmp_path)
    result = download.verify_model(
        SLUG, tmp_path, exclude_patterns=["*.md", ".gitattributes"]
    )
    assert result.ok
    assert result.files_expected == len(sizes) - 2
    assert set(result.extra) == {"README.md", ".gitattributes"}
    assert result.excluded_patterns == ("*.md", ".gitattributes")


def test_verify_missing_folder_is_incomplete_with_all_files_missing(tmp_path: Path) -> None:
    result = download.verify_model(SLUG, tmp_path / "nowhere")
    assert result.status == download.DownloadStatus.INCOMPLETE
    assert result.files_expected == 8
    assert result.files_present == 0
    assert result.files_ok == 0
    assert len(result.missing) == 8
    assert result.bytes_on_disk == 0


def test_verify_ignores_the_huggingface_metadata_cache_dir(tmp_path: Path) -> None:
    _materialise(tmp_path)
    meta = tmp_path / SLUG / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "abc.etag.incomplete").write_bytes(b"x" * 10)

    result = download.verify_model(SLUG, tmp_path)
    assert result.ok
    assert result.extra == ()
    assert result.bytes_on_disk == result.bytes_expected


def test_verify_uses_size_within_tolerance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_fake_inventory(monkeypatch, sizes={"big.bin": 4_000_000})
    path = tmp_path / SLUG / "big.bin"
    _sparse(path, 4_000_000)
    assert download.verify_model(SLUG, tmp_path).ok

    # allowed = max(0, int(4_000_000 * 1e-6)) = 4 bytes
    assert size_within_tolerance(4_000_004, 4_000_000)
    _sparse(path, 4_000_004)
    assert download.verify_model(SLUG, tmp_path).ok

    _sparse(path, 4_000_010)
    result = download.verify_model(SLUG, tmp_path)
    assert not result.ok
    assert result.size_mismatches["big.bin"] == {"expected": 4_000_000, "actual": 4_000_010}


def test_verify_unknown_repo_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(download, "expected_file_sizes", lambda: {})
    result = download.verify_model(SLUG, tmp_path)
    assert result.status == download.DownloadStatus.ERROR
    assert result.error is not None and "hf_inventory.json" in result.error


def test_verify_is_read_only(tmp_path: Path) -> None:
    _materialise(tmp_path)

    def snapshot() -> dict[str, tuple[int, int]]:
        return {
            p.relative_to(tmp_path).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    before = snapshot()
    download.verify_model(SLUG, tmp_path)
    assert snapshot() == before


# -- manifest record shape -------------------------------------------------


def test_record_has_the_handoff_manifest_shape(tmp_path: Path) -> None:
    verification = download.verify_model(SLUG, tmp_path)
    record = download.build_record(
        SLUG,
        status=download.DownloadStatus.INCOMPLETE,
        verification=verification,
        started="2026-12-26T00:00:00Z",
        finished="2026-12-26T00:00:01Z",
        error=None,
        excluded_patterns=(),
    )
    assert set(record) == HANDOFF_RECORD_KEYS
    assert record["slug"] == SLUG
    assert record["repo"] == REPO
    assert record["status"] == "incomplete"
    assert record["files_expected"] == 8
    assert record["log"] is None
    assert record["excluded_patterns"] == []

    handoff = (
        paths.workspace_root()
        / "booru_taggers_abstraction_layer_handoff"
        / "reports"
        / "download_manifest.json"
    )
    if handoff.is_file():
        handoff_keys = set(json.loads(handoff.read_text(encoding="utf-8"))["repos"][0])
        assert set(record) == handoff_keys


def test_manifest_roundtrip_orders_repos_and_counts_statuses(tmp_path: Path) -> None:
    store = tmp_path / "models"
    manifest = download.load_manifest(store=store)
    assert manifest["repos"] == []

    download.update_manifest(manifest, download.build_record("cl-tagger-v2", status="incomplete"))
    download.update_manifest(manifest, download.build_record("wd-vit-v3", status="ok"))
    path = download.save_manifest(manifest, store=store)

    assert path == store / "download_manifest.json"
    assert not (store / "download_manifest.json.tmp").exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [record["slug"] for record in data["repos"]] == ["wd-vit-v3", "cl-tagger-v2"]
    assert data["status_counts"] == {"ok": 1, "incomplete": 1, "error": 0, "gated_denied": 0}
    assert data["total_bytes_expected"] == 0
    assert data["download_order"] == list(download.DOWNLOAD_ORDER)
    assert download.load_manifest(store=store)["repos"][0]["slug"] == "wd-vit-v3"


# -- download hooks: progress, cancel, cache derivation --------------------


def test_download_model_passes_the_store_paths_and_verifies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sizes = _use_fake_inventory(monkeypatch)
    store = tmp_path / "models"
    seen: dict[str, object] = {}

    def fake_snapshot(repo_id: str, **kwargs):
        seen["repo_id"] = repo_id
        seen.update(kwargs)
        local = Path(kwargs["local_dir"])
        for rel, size in sizes.items():
            _sparse(local / rel, size)
        return str(local)

    result = download.download_model(
        SLUG, store, token="hf_test", snapshot_fn=fake_snapshot, poll_interval=0.01
    )

    assert result.status == download.DownloadStatus.OK
    assert result.ok and result.verification is not None and result.verification.ok
    assert result.error is None
    assert result.path == store / SLUG
    assert seen["repo_id"] == REPO
    assert seen["local_dir"] == str(store / SLUG)
    assert seen["cache_dir"] == str(store / ".hf_cache")
    assert seen["token"] == "hf_test"
    assert seen["allow_patterns"] == list(sizes)
    assert callable(seen["tqdm_class"])
    assert (store / ".hf_cache").is_dir()
    assert result.record()["status"] == "ok"
    assert result.record()["files_ok"] == 3


def test_progress_callback_reports_bytes_done_and_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sizes = _use_fake_inventory(monkeypatch, sizes={"a.bin": 4000, "b.bin": 6000})
    store = tmp_path / "models"
    calls: list[tuple[int, int]] = []

    def fake_snapshot(repo_id: str, **kwargs):
        local = Path(kwargs["local_dir"])
        local.mkdir(parents=True, exist_ok=True)
        for rel, size in sizes.items():
            with (local / rel).open("wb") as handle:
                for _ in range(4):
                    handle.write(b"x" * (size // 4))
                    handle.flush()
                    time.sleep(0.05)
        return str(local)

    result = download.download_model(
        SLUG,
        store,
        progress=lambda done, total: calls.append((done, total)),
        snapshot_fn=fake_snapshot,
        poll_interval=0.02,
    )

    assert result.ok
    assert calls, "progress was never called"
    assert all(total == 10_000 for _, total in calls)
    dones = [done for done, _ in calls]
    assert dones == sorted(dones)
    assert dones[0] == 0
    assert dones[-1] == 10_000
    assert len(set(dones)) >= 2


def test_cancel_hook_stops_the_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fake_inventory(monkeypatch, sizes={"a.bin": 4000})
    store = tmp_path / "models"
    started = threading.Event()
    release = threading.Event()

    def fake_snapshot(repo_id: str, **kwargs):
        local = Path(kwargs["local_dir"])
        local.mkdir(parents=True, exist_ok=True)
        with (local / "a.bin").open("wb") as handle:
            handle.write(b"x" * 1000)
            handle.flush()
            started.set()
            release.wait(5)
        return str(local)

    t0 = time.monotonic()
    result = download.download_model(
        SLUG,
        store,
        cancel=started.is_set,
        snapshot_fn=fake_snapshot,
        poll_interval=0.02,
        cancel_grace=0.2,
    )
    elapsed = time.monotonic() - t0
    release.set()

    assert result.cancelled is True
    assert result.status == download.DownloadStatus.INCOMPLETE
    assert result.error is None
    assert elapsed < 2.0
    # the partial file is left behind for the next (resumable) run
    assert (store / SLUG / "a.bin").stat().st_size == 1000


def test_cancel_bar_raises_outside_the_xet_progress_callback() -> None:
    event = threading.Event()
    bar = download._cancel_bar_class(event)(total=10)
    bar.update(3)  # no cancel requested -> a plain progress update
    assert bar.n == 3
    event.set()
    with pytest.raises(download.DownloadCancelled):
        bar.update(1)


def test_cancel_before_start_skips_the_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fake_inventory(monkeypatch)
    store = tmp_path / "models"
    calls: list[str] = []

    result = download.download_model(
        SLUG,
        store,
        cancel=lambda: True,
        snapshot_fn=lambda *args, **kwargs: calls.append("called"),
        poll_interval=0.01,
    )

    assert calls == []
    assert result.cancelled is True
    assert result.status == download.DownloadStatus.INCOMPLETE


def test_cache_is_derived_from_the_store_and_hf_home_is_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from huggingface_hub import constants as hf_constants

    sizes = _use_fake_inventory(monkeypatch)
    store = tmp_path / "models"
    workspace_cache = tmp_path / "workspace" / ".cache" / "huggingface"
    workspace_cache.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(workspace_cache))
    monkeypatch.delenv("HF_XET_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    original_agent_path = hf_constants.AGENT_HARNESSES_PATH
    original_telemetry = hf_constants.HF_HUB_DISABLE_TELEMETRY
    original_xet = hf_constants.HF_HUB_DISABLE_XET
    seen: dict[str, str | None] = {}

    def fake_snapshot(repo_id: str, **kwargs):
        seen["cache_dir"] = kwargs["cache_dir"]
        seen["xet_cache"] = os.environ.get("HF_XET_CACHE")
        seen["agent_path"] = hf_constants.AGENT_HARNESSES_PATH
        seen["telemetry_disabled"] = str(hf_constants.HF_HUB_DISABLE_TELEMETRY)
        seen["xet_disabled"] = str(hf_constants.HF_HUB_DISABLE_XET)
        seen["xet_env"] = os.environ.get("HF_HUB_DISABLE_XET")
        local = Path(kwargs["local_dir"])
        for rel, size in sizes.items():
            _sparse(local / rel, size)
        return str(local)

    result = download.download_model(SLUG, store, snapshot_fn=fake_snapshot, poll_interval=0.01)

    assert result.ok
    assert seen["cache_dir"] == str(store / ".hf_cache")
    assert seen["xet_cache"] == str(store / ".hf_cache" / "xet")
    assert seen["agent_path"] == str(store / ".hf_cache" / ".agent_harnesses.json")
    assert seen["telemetry_disabled"] == "True"
    # HTTP is the default transport (D-032)
    assert seen["xet_disabled"] == "True"
    assert seen["xet_env"] == "1"
    # nothing was written under the workspace HF_HOME / .cache tree
    assert list(workspace_cache.rglob("*")) == []
    # the process environment and huggingface_hub constants are restored
    assert os.environ.get("HF_XET_CACHE") is None
    assert os.environ.get("HF_HUB_DISABLE_XET") is None
    assert hf_constants.AGENT_HARNESSES_PATH == original_agent_path
    assert hf_constants.HF_HUB_DISABLE_TELEMETRY is original_telemetry
    assert hf_constants.HF_HUB_DISABLE_XET is original_xet


def test_xet_transport_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from huggingface_hub import constants as hf_constants

    _use_fake_inventory(monkeypatch)
    store = tmp_path / "models"
    original_xet = hf_constants.HF_HUB_DISABLE_XET
    seen: dict[str, str] = {}

    def fake_snapshot(repo_id: str, **kwargs):
        seen["xet_disabled"] = str(hf_constants.HF_HUB_DISABLE_XET)
        local = Path(kwargs["local_dir"])
        for rel, size in FAKE_SIZES.items():
            _sparse(local / rel, size)
        return str(local)

    result = download.download_model(
        SLUG, store, snapshot_fn=fake_snapshot, use_xet=True, poll_interval=0.01
    )

    assert result.ok
    assert seen["xet_disabled"] == "False"
    assert hf_constants.HF_HUB_DISABLE_XET is original_xet
    assert download.DEFAULT_USE_XET is False


def test_resume_keeps_finished_files_and_fetches_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fake_inventory(monkeypatch, sizes={"a.bin": 1000, "b.bin": 2000})
    store = tmp_path / "models"
    local = store / SLUG

    def first_attempt(repo_id: str, **kwargs):
        local.mkdir(parents=True, exist_ok=True)
        (local / "a.bin").write_bytes(b"a" * 1000)
        (local / "b.bin").write_bytes(b"b" * 500)  # interrupted: short file
        return str(local)

    first = download.download_model(SLUG, store, snapshot_fn=first_attempt, poll_interval=0.01)
    assert first.status == download.DownloadStatus.INCOMPLETE
    assert dict(first.verification.size_mismatches) == {
        "b.bin": {"expected": 2000, "actual": 500}
    }
    finished_stat = (local / "a.bin").stat()

    def second_attempt(repo_id: str, **kwargs):
        # The finished file is still there; only the interrupted one is fetched.
        assert (local / "a.bin").is_file()
        _sparse(local / "b.bin", 2000)
        return str(local)

    second = download.download_model(SLUG, store, snapshot_fn=second_attempt, poll_interval=0.01)
    assert second.ok
    assert (local / "a.bin").stat().st_mtime_ns == finished_stat.st_mtime_ns
    assert (local / "a.bin").read_bytes() == b"a" * 1000


# -- gated denial mapping ---------------------------------------------------


def test_gated_repo_denied_maps_to_gated_denied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fake_inventory(monkeypatch)
    store = tmp_path / "models"

    def fake_snapshot(repo_id: str, **kwargs):
        raise _http_error(GatedRepoError, 403)

    result = download.download_model(
        SLUG, store, snapshot_fn=fake_snapshot, poll_interval=0.01
    )

    assert result.status == download.DownloadStatus.GATED_DENIED
    assert result.error is not None
    assert "gated" in result.error.lower()
    assert "HF_TOKEN" in result.error
    assert "HF_token.txt" in result.error
    assert result.record()["status"] == "gated_denied"


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(401, "gated_denied"), (403, "gated_denied"), (500, "error")],
)
def test_http_status_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status_code: int, expected: str
) -> None:
    _use_fake_inventory(monkeypatch)

    def fake_snapshot(repo_id: str, **kwargs):
        raise _http_error(HfHubHTTPError, status_code)

    result = download.download_model(
        SLUG, tmp_path / "models", snapshot_fn=fake_snapshot, poll_interval=0.01
    )
    assert result.status == expected


def test_auth_error_is_found_in_the_exception_chain() -> None:
    request = httpx.Request("GET", "https://huggingface.co/api/models/x")
    inner = HfHubHTTPError("denied", response=httpx.Response(403, request=request))
    outer = RuntimeError("download failed")
    outer.__cause__ = inner
    assert download.is_auth_error(outer)
    assert not download.is_auth_error(RuntimeError("plain"))


def test_plain_error_maps_to_error_with_redacted_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fake_inventory(monkeypatch)
    token = "hf_SECRET_sentinel_0009"

    def fake_snapshot(repo_id: str, **kwargs):
        raise RuntimeError(f"connection reset while sending {token}")

    result = download.download_model(
        SLUG, tmp_path / "models", token=token, snapshot_fn=fake_snapshot, poll_interval=0.01
    )

    assert result.status == download.DownloadStatus.ERROR
    assert result.error is not None
    assert token not in result.error
    assert logsetup.REDACTED in result.error


# -- the CLI -----------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_verify_only_prints_the_per_repo_table(tmp_path: Path) -> None:
    store = tmp_path / "models"
    store.mkdir()
    proc = _run_cli("--verify-only", "--store", str(store))

    assert proc.returncode == 1  # nothing downloaded yet -> not all ok
    out = proc.stdout
    assert "slug" in out and "status" in out
    for slug in download.DOWNLOAD_ORDER:
        assert slug in out
    assert "model store:" in out
    assert (store / "download_manifest.json").is_file()
    data = json.loads((store / "download_manifest.json").read_text(encoding="utf-8"))
    assert len(data["repos"]) == 17
    assert data["status_counts"]["incomplete"] == 17


def test_cli_verify_only_single_slug_and_group(tmp_path: Path) -> None:
    store = tmp_path / "models"
    store.mkdir()

    single = _run_cli("--verify-only", "--slug", SLUG, "--store", str(store))
    assert single.returncode == 1
    assert SLUG in single.stdout
    assert "cl-tagger-v2" not in single.stdout.split("model store:")[0]

    group_c = _run_cli("--verify-only", "--group", "C", "--store", str(store))
    assert group_c.returncode == 1
    assert "pixai-tagger-v1" in group_c.stdout


def test_cli_verify_only_ok_when_files_match(tmp_path: Path) -> None:
    store = tmp_path / "models"
    _materialise(store, SLUG)
    proc = _run_cli("--verify-only", "--slug", SLUG, "--store", str(store))

    assert proc.returncode == 0
    assert "wd-vit-v3" in proc.stdout
    assert " ok " in proc.stdout
    data = json.loads((store / "download_manifest.json").read_text(encoding="utf-8"))
    assert data["repos"][0]["status"] == "ok"
    assert data["repos"][0]["files_ok"] == 8
    assert data["repos"][0]["bytes_on_disk"] == 1_135_674_940


def test_cli_rejects_an_unknown_slug(tmp_path: Path) -> None:
    proc = _run_cli("--slug", "not-a-model", "--verify-only", "--store", str(tmp_path))
    assert proc.returncode != 0
    assert "unknown slug" in (proc.stderr + proc.stdout)


def test_cli_help_documents_the_xet_opt_in() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0
    assert "--xet" in proc.stdout
    assert "HTTP" in proc.stdout


def test_cli_preflight_reports_the_disk_state(tmp_path: Path) -> None:
    store = tmp_path / "models"
    store.mkdir()
    proc = _run_cli("--verify-only", "--store", str(store))
    assert proc.returncode in (0, 1)
    assert "preflight:" in proc.stdout
    assert "free disk" in proc.stdout
