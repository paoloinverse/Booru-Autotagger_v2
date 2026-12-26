#!/usr/bin/env python3
"""Download the 17 booru-tagger repos into the model storage directory and verify them.

Usage::

    python scripts/download_models.py --all
    python scripts/download_models.py --group A
    python scripts/download_models.py --slug wd-vit-v3 --slug wd-convnext-v3
    python scripts/download_models.py --verify-only
    python scripts/download_models.py --slug wd-vit-v3 --time-budget 30

Notes:
  * Downloads go to ``<store>/<slug>/`` (default ``<workspace>/models``) via
    ``huggingface_hub.snapshot_download(local_dir=..., allow_patterns=...,
    cache_dir=<store>/.hf_cache)`` — resumable, with the cache derived from the
    model storage directory (D-023, D-032).
  * The transport is HTTP by default; ``--xet`` opts into the xet transport
    (D-032).
  * The token is resolved GUI field -> ``HF_TOKEN`` -> ``HF_token.txt`` (D-022)
    and never printed or logged.
  * Verification is per file against the bundled ``data/hf_inventory.json`` and
    matches the handoff manifest's record shape; the app's manifest is
    ``<store>/download_manifest.json`` (outside the handoff).
  * Exit code: 0 iff every selected repo ends with status ``ok``; 1 otherwise;
    2 when stopped on the time budget (re-run to resume).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import paths  # noqa: E402
from booru_dataset_tagger.core import download, registry  # noqa: E402
from booru_dataset_tagger.core.model_store import (  # noqa: E402
    ModelStatus,
    ModelStore,
    format_size,
)

MIN_FREE_GB_KEEP = 10.0
PROGRESS_PRINT_INTERVAL = 10.0

TABLE_COLUMNS = (
    "slug",
    "status",
    "files ok/expected",
    "bytes on disk / expected",
    "missing",
    "mismatches",
    "extra",
)


def _selected_slugs(args: argparse.Namespace) -> list[str]:
    if args.all:
        return list(download.DOWNLOAD_ORDER)
    if args.group:
        return [
            slug
            for slug in download.DOWNLOAD_ORDER
            if registry.get(slug).group == args.group
        ]
    if args.slug:
        unknown = [slug for slug in args.slug if slug not in registry.MODEL_REGISTRY]
        if unknown:
            raise SystemExit(f"unknown slug(s): {unknown}")
        wanted = set(args.slug)
        return [slug for slug in download.DOWNLOAD_ORDER if slug in wanted]
    if args.verify_only:
        return list(download.DOWNLOAD_ORDER)
    raise SystemExit("choose --all, --group, or --slug (or --verify-only for all)")


def _free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9


def _progress_printer(slug: str):
    state = {"last_time": 0.0, "last_bucket": -1}

    def _progress(done: int, total: int) -> None:
        now = time.monotonic()
        bucket = int(done * 10 / total) if total else 10
        if bucket != state["last_bucket"] or now - state["last_time"] >= PROGRESS_PRINT_INTERVAL:
            state["last_bucket"] = bucket
            state["last_time"] = now
            percent = (done * 100.0 / total) if total else 0.0
            print(
                f"    {slug}: {format_size(done)} / {format_size(total)} ({percent:.0f}%)",
                flush=True,
            )

    return _progress


def _summary_line(index: int, count: int, record: dict, elapsed: float) -> str:
    return (
        f"[{index:02d}/{count:02d}] {record['slug']:32s} {record['status']:12s} "
        f"{format_size(record['bytes_on_disk']):>10s}  "
        f"files {record['files_ok']}/{record['files_expected']}  {elapsed:7.1f}s"
    )


def _print_details(record: dict) -> None:
    missing = record.get("missing") or []
    mismatches = record.get("size_mismatches") or {}
    extra = record.get("extra") or []
    if missing:
        shown = ", ".join(missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        print(f"    missing ({len(missing)}): {shown}{suffix}")
    if mismatches:
        items = list(mismatches.items())[:5]
        text = ", ".join(
            f"{rel} (expected {info['expected']}, found {info['actual']})"
            for rel, info in items
        )
        print(f"    size_mismatches ({len(mismatches)}): {text}")
    if extra:
        shown = ", ".join(extra[:5])
        suffix = " ..." if len(extra) > 5 else ""
        print(f"    extra ({len(extra)}): {shown}{suffix}")
    if record.get("error"):
        print(f"    error: {record['error']}")


def format_verify_table(records: list[dict]) -> str:
    """Render the per-repo verification table (``--verify-only``)."""
    rows: list[list[str]] = []
    for record in records:
        rows.append(
            [
                record["slug"],
                record["status"],
                f"{record['files_ok']}/{record['files_expected']}",
                f"{format_size(record['bytes_on_disk'])} / {format_size(record['bytes_expected'])}",
                str(len(record.get("missing") or [])),
                str(len(record.get("size_mismatches") or {})),
                str(len(record.get("extra") or [])),
            ]
        )
    widths = [len(column) for column in TABLE_COLUMNS]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "  ".join(column.ljust(widths[i]) for i, column in enumerate(TABLE_COLUMNS)),
        "  ".join("-" * widths[i] for i in range(len(TABLE_COLUMNS))),
    ]
    for row in rows:
        lines.append(
            "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        )
    return "\n".join(lines)


def _model_store_summary(store: Path) -> str:
    states = ModelStore(store).inspect()
    counts = {status.value: 0 for status in ModelStatus}
    for slug, state in states.items():
        if slug.startswith("custom:"):
            continue
        counts[state.status.value] = counts.get(state.status.value, 0) + 1
    return (
        f"model store: ready={counts.get('ready', 0)} incomplete={counts.get('incomplete', 0)} "
        f"invalid={counts.get('invalid', 0)} unknown={counts.get('unknown', 0)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="all 17 repos in plan order")
    selection.add_argument("--group", choices=["A", "B", "C"], help="only repos of this final group")
    selection.add_argument("--slug", action="append", help="slug to process (repeatable)")
    parser.add_argument(
        "--verify-only", action="store_true", help="do not download; verify what is on disk"
    )
    parser.add_argument(
        "--store",
        default=None,
        metavar="DIR",
        help="model storage directory (default: <workspace>/models)",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="comma-separated glob patterns excluded from download and verification",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="stop after this many seconds (cancels the in-flight download; resumable; 0 = unlimited)",
    )
    parser.add_argument(
        "--xet",
        action="store_true",
        help="use the xet transport (default: HTTP, D-032)",
    )
    args = parser.parse_args(argv)

    store = Path(args.store).expanduser() if args.store else paths.default_model_dir()
    excluded = tuple(p.strip() for p in args.exclude.split(",") if p.strip())
    selected = _selected_slugs(args)

    deadline = time.time() + args.time_budget if args.time_budget > 0 else None

    # --- pre-flight --------------------------------------------------------
    need_bytes = 0
    for slug in selected:
        spec = registry.get(slug)
        try:
            expected = download.expected_files(spec.repo, excluded)
        except KeyError as exc:
            raise SystemExit(f"pre-flight: {exc}") from exc
        verification = download.verify_model(slug, store, exclude_patterns=excluded)
        already = 0
        for rel, size in expected:
            path = store / slug / rel
            if path.is_file() and path.stat().st_size == size:
                already += size
        need_bytes += max(0, sum(size for _, size in expected) - already)

    free = _free_gb(store)
    print(
        f"preflight: {len(selected)} repo(s) selected; ~{need_bytes / 1e9:.2f} GB to fetch; "
        f"free disk {free:.1f} GB; store {store}",
        flush=True,
    )
    if not args.verify_only and free - need_bytes / 1e9 < MIN_FREE_GB_KEEP:
        raise SystemExit(
            f"pre-flight: insufficient disk ({free:.1f} GB free, {need_bytes / 1e9:.2f} GB needed, "
            f"keep {MIN_FREE_GB_KEEP:.0f} GB) — refusing to fill the disk"
        )

    token = None
    if not args.verify_only:
        token = download.TokenSource().resolve()
        print(
            "token: found (never printed)" if token else "token: none — gated repos will be denied",
            flush=True,
        )

    manifest = download.load_manifest(store=store)
    manifest["exclude_patterns"] = list(excluded)
    previous = {
        r["slug"]: r for r in manifest.get("repos", []) if isinstance(r, dict) and "slug" in r
    }

    failures = 0
    budget_hit = False
    started_run = time.time()
    records: list[dict] = []

    for index, slug in enumerate(selected, 1):
        if deadline is not None and time.time() >= deadline:
            budget_hit = True
            print(f"time budget reached; stopping before {slug} (re-run to resume)")
            break

        verification = download.verify_model(slug, store, exclude_patterns=excluded)
        elapsed = 0.0
        t0 = time.time()

        if args.verify_only:
            record = download.build_record(
                slug,
                status=verification.status,
                verification=verification,
                started=previous.get(slug, {}).get("started"),
                finished=download.now_utc(),
                error=verification.error,
                excluded_patterns=excluded,
            )
            records.append(record)
            download.update_manifest(manifest, record)
            download.save_manifest(manifest, store=store)
            continue

        if verification.ok:
            print(
                f"[{index:02d}/{len(selected):02d}] {slug:32s} already complete on disk "
                f"({verification.files_ok}/{verification.files_expected} files) - skipping download"
            )
            record = download.build_record(
                slug,
                status=download.DownloadStatus.OK,
                verification=verification,
                started=previous.get(slug, {}).get("started") or download.now_utc(),
                finished=download.now_utc(),
                excluded_patterns=excluded,
            )
        else:
            result = download.download_model(
                slug,
                store,
                token=token,
                progress=_progress_printer(slug),
                cancel=(lambda: time.time() >= deadline) if deadline is not None else None,
                exclude_patterns=excluded,
                use_xet=args.xet,
            )
            record = result.record()
            if result.cancelled and deadline is not None and time.time() >= deadline:
                budget_hit = True
            elapsed = time.time() - t0

        records.append(record)
        download.update_manifest(manifest, record)
        download.save_manifest(manifest, store=store)
        print(_summary_line(index, len(selected), record, elapsed), flush=True)
        _print_details(record)
        if budget_hit:
            print(f"    stopped on {slug}: time budget reached; re-run to resume")
            break

    if args.verify_only:
        print(format_verify_table(records))
        print(_model_store_summary(store))
    else:
        statuses = manifest.get("status_counts", {})
        print(
            f"done: {len(records)} repo(s) in {time.time() - started_run:.1f}s; manifest statuses: "
            + " ".join(f"{key}={statuses.get(key, 0)}" for key in ("ok", "incomplete", "error", "gated_denied"))
            + f"; free disk {_free_gb(store):.1f} GB"
        )
        print(f"manifest: {download.manifest_path(store)}")

    failures = sum(1 for record in records if record["status"] != "ok")
    if budget_hit:
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
