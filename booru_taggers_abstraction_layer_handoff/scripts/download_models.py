#!/usr/bin/env python3
"""Download the 17 booru-tagger repos to models/<slug>/ and verify against recon/hf_inventory.json.

Subplan 02 (plan/02_p1_downloads.md).

Usage:
    python scripts/download_models.py --all
    python scripts/download_models.py --group A
    python scripts/download_models.py --slug wd-vit-v3 --slug wd-convnext-v3
    python scripts/download_models.py --verify-only
    python scripts/download_models.py --all --exclude "pytorch_model.bin,model.msgpack,events.out.tfevents.*"

Notes:
  - Per repo: `hf download <repo> --local-dir models/<slug> --token $HF_TOKEN` (resumable).
  - Token is read from HF_token.txt into the subprocess env only; never printed or logged.
  - HF_HOME is set to <root>/.hf_home so nothing touches the shared .cache/.
  - Writes/updates reports/download_manifest.json after every repo (atomic replace).
  - Exit code: 0 iff every selected repo ends with status == ok.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS_YAML = ROOT / "models.yaml"
INVENTORY = ROOT / "recon" / "hf_inventory.json"
TOKEN_FILE = ROOT / "HF_token.txt"
MANIFEST = ROOT / "reports" / "download_manifest.json"
LOG_DIR = ROOT / "logs"
MODELS_DIR = ROOT / "models"
HF_HOME = ROOT / ".hf_home"

# Download order from plan/02_p1_downloads.md (small first, validates the pipeline).
DOWNLOAD_ORDER = [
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
]

# Optional disk-pressure knob (all duplicates/junk; ~17.5 GB saved). Default: no exclusions.
DISK_PRESSURE_EXCLUDES = ["pytorch_model.bin", "model.msgpack", "events.out.tfevents.*"]

MIN_FREE_GB_WARN = 80.0
MIN_FREE_GB_KEEP = 40.0
MAX_FILE_GB = 16.0
MAX_ATTEMPTS = 4  # initial attempt + 3 retries on transient errors

AUTH_ERROR_RE = re.compile(
    r"(\b401\b|\b403\b|unauthorized|forbidden|gated|awaiting a review|access to this file is restricted|need to accept)",
    re.IGNORECASE,
)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def load_models() -> dict[str, dict]:
    data = yaml.safe_load(MODELS_YAML.read_text())
    models = {m["slug"]: m for m in data["models"]}
    if set(models) != set(DOWNLOAD_ORDER):
        missing = set(DOWNLOAD_ORDER) - set(models)
        extra = set(models) - set(DOWNLOAD_ORDER)
        raise SystemExit(f"models.yaml / DOWNLOAD_ORDER mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    return models


def load_inventory() -> dict[str, list[dict]]:
    inv = json.loads(INVENTORY.read_text())
    return {r["repo"]: r["siblings"] for r in inv["repos"]}


def read_token() -> str:
    token = TOKEN_FILE.read_text().strip()
    if not token:
        raise SystemExit("HF_token.txt is empty")
    return token


def matches_any(relpath: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(relpath, pat) for pat in patterns)


def expected_files(siblings: list[dict], exclude_patterns: list[str]) -> list[tuple[str, int]]:
    out = []
    for s in siblings:
        rel = s["rfilename"]
        if matches_any(rel, exclude_patterns):
            continue
        out.append((rel, int(s.get("size") or 0)))
    return out


def scan_local(slug: str) -> dict[str, int]:
    """All files under models/<slug>, excluding the hf metadata dir `.cache/`."""
    base = MODELS_DIR / slug
    files: dict[str, int] = {}
    if not base.is_dir():
        return files
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        if rel == ".cache" or rel.startswith(".cache/"):
            continue
        try:
            files[rel] = p.stat().st_size
        except OSError:
            continue
    return files


def verify_repo(slug: str, repo: str, siblings: list[dict], exclude_patterns: list[str]) -> dict:
    exp = expected_files(siblings, exclude_patterns)
    local = scan_local(slug)
    exp_map = dict(exp)
    missing = [rel for rel, _ in exp if rel not in local]
    size_mismatches = {
        rel: {"expected": size, "actual": local[rel]}
        for rel, size in exp
        if rel in local and local[rel] != size
    }
    files_ok = len(exp) - len(missing) - len(size_mismatches)
    extra = sorted(set(local) - set(exp_map))
    return {
        "files_expected": len(exp),
        "files_present": len(exp) - len(missing),
        "files_ok": files_ok,
        "bytes_expected": sum(size for _, size in exp),
        "bytes_on_disk": sum(local.values()),
        "missing": missing,
        "size_mismatches": size_mismatches,
        "extra": extra,
        "_ok": not missing and not size_mismatches,
    }


def load_manifest() -> dict:
    if MANIFEST.exists():
        try:
            data = json.loads(MANIFEST.read_text())
            if isinstance(data, dict) and isinstance(data.get("repos"), list):
                return data
        except Exception:
            pass
    return {"generated": now_utc(), "repos": []}


def save_manifest(manifest: dict) -> None:
    manifest["updated"] = now_utc()
    by_slug = {r["slug"]: r for r in manifest.get("repos", []) if isinstance(r, dict) and "slug" in r}
    manifest["repos"] = [by_slug[s] for s in DOWNLOAD_ORDER if s in by_slug] + [
        r for s, r in by_slug.items() if s not in DOWNLOAD_ORDER
    ]
    manifest["status_counts"] = {
        st: sum(1 for r in manifest["repos"] if r.get("status") == st)
        for st in ("ok", "partial", "blocked")
    }
    manifest["total_bytes_expected"] = sum(int(r.get("bytes_expected") or 0) for r in manifest["repos"])
    manifest["total_bytes_on_disk"] = sum(int(r.get("bytes_on_disk") or 0) for r in manifest["repos"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, MANIFEST)


def dir_bytes(path: Path) -> int:
    """Total size of all files under path (including .cache incomplete downloads)."""
    total = 0
    if not path.is_dir():
        return 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _terminate(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
    except Exception:
        return
    try:
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_hf_download(
    slug: str,
    repo: str,
    token: str,
    exclude_patterns: list[str],
    deadline: float | None = None,
    stall_timeout: float = 0.0,
) -> tuple[bool, bool, str | None, bool]:
    """Run `hf download` with retries + stall/budget watchdog.

    Returns (success, auth_blocked, error_tail, budget_hit).
    A killed attempt leaves the partial file in models/<slug>/.cache so the next
    invocation resumes (HTTP range / xet resume) instead of starting over.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{slug}.log"
    target = MODELS_DIR / slug

    env = os.environ.copy()
    env["HF_TOKEN"] = token  # subprocess only; never printed
    env["HF_HOME"] = str(HF_HOME)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"  # flaky network: be patient per request

    cmd = ["hf", "download", repo, "--local-dir", str(target), "--token", token]
    log_cmd = ["hf", "download", repo, "--local-dir", f"models/{slug}", "--token", "***"]
    for pat in exclude_patterns:
        cmd += ["--exclude", pat]
        log_cmd += ["--exclude", pat]

    auth_blocked = False
    error_tail: str | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if deadline is not None and time.time() >= deadline:
            return False, False, "time budget reached (resumable)", True

        with log_path.open("a", encoding="utf-8", errors="replace") as logf:
            logf.write(f"\n=== [{now_utc()}] attempt {attempt}/{MAX_ATTEMPTS}: {' '.join(log_cmd)}\n")
            logf.flush()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    bufsize=1,
                    env=env,
                    cwd=str(ROOT),
                )
            except FileNotFoundError as e:
                logf.write(f"ERROR: {e}\n")
                return False, False, f"hf CLI not found: {e}", False

            flags = {"budget": False, "stall": False}
            stop_evt = threading.Event()

            def _monitor() -> None:
                last_bytes = dir_bytes(target)
                last_change = time.time()
                while not stop_evt.wait(5.0):
                    if proc.poll() is not None:
                        return
                    now = time.time()
                    cur = dir_bytes(target)
                    if cur != last_bytes:
                        last_bytes = cur
                        last_change = now
                    if deadline is not None and now >= deadline:
                        flags["budget"] = True
                        _terminate(proc)
                        return
                    if stall_timeout and (now - last_change) >= stall_timeout:
                        flags["stall"] = True
                        _terminate(proc)
                        return

            mon = threading.Thread(target=_monitor, daemon=True)
            mon.start()

            tail: deque[str] = deque(maxlen=80)
            assert proc.stdout is not None
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                tail.append(line.rstrip("\n"))
            rc = proc.wait()
            stop_evt.set()
            mon.join(timeout=2)
            logf.write(
                f"=== [{now_utc()}] attempt {attempt} exit code {rc} "
                f"(budget={flags['budget']} stall={flags['stall']})\n"
            )
            logf.flush()

        if rc == 0:
            return True, False, None, False
        if flags["budget"]:
            return False, False, "time budget reached (resumable)", True
        if flags["stall"]:
            error_tail = f"stalled: no download progress for {stall_timeout:.0f}s"
        else:
            recent = "\n".join(list(tail)[-40:])
            error_tail = recent[-2000:] if recent else f"hf download exited with code {rc}"
            if AUTH_ERROR_RE.search(recent):
                auth_blocked = True
                break
        if attempt < MAX_ATTEMPTS:
            pause = min(30, 5 * 2 ** (attempt - 1))
            if deadline is not None and time.time() + pause >= deadline:
                return False, False, "time budget reached (resumable)", True
            time.sleep(pause)

    return False, auth_blocked, error_tail, False


def summary_line(idx: int, total: int, slug: str, rec: dict, elapsed: float) -> str:
    return (
        f"[{idx:02d}/{total:02d}] {slug:32s} {rec['status']:7s} "
        f"{rec['bytes_on_disk'] / 1e9:6.2f} GB  files {rec['files_present']}/{rec['files_expected']}  {elapsed:7.1f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--all", action="store_true", help="all 17 repos in plan order")
    sel.add_argument("--group", choices=["A", "B", "C"], help="only repos of this guide group")
    sel.add_argument("--slug", action="append", help="slug to process (repeatable)")
    ap.add_argument("--verify-only", action="store_true", help="do not download; verify what is on disk")
    ap.add_argument("--exclude", default="", help="comma-separated glob patterns passed to hf download --exclude")
    ap.add_argument(
        "--time-budget",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="stop after this many seconds (kills the in-flight hf download cleanly; resumable; 0 = unlimited)",
    )
    ap.add_argument(
        "--stall-timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="kill and retry an attempt if no bytes are written for this long (0 = disabled; default 300)",
    )
    args = ap.parse_args()
    deadline = time.time() + args.time_budget if args.time_budget > 0 else None

    models = load_models()
    inventory = load_inventory()

    exclude_patterns = [p.strip() for p in args.exclude.split(",") if p.strip()]

    # --- selection ---
    if args.all:
        selected = list(DOWNLOAD_ORDER)
    elif args.group:
        selected = [s for s in DOWNLOAD_ORDER if models[s].get("group_guide") == args.group]
    elif args.slug:
        unknown = [s for s in args.slug if s not in models]
        if unknown:
            raise SystemExit(f"unknown slug(s): {unknown}")
        selected = [s for s in DOWNLOAD_ORDER if s in set(args.slug)]
    elif args.verify_only:
        selected = list(DOWNLOAD_ORDER)
    else:
        ap.error("choose --all, --group, or --slug (or --verify-only for all)")

    if not selected:
        raise SystemExit("no repos selected")

    # --- pre-flight ---
    for s in selected:
        m = models[s]
        if m["repo"] not in inventory:
            raise SystemExit(f"repo missing from inventory: {m['repo']}")
        if int(m["max_file_bytes"]) >= MAX_FILE_GB * 1e9:
            raise SystemExit(f"max file cap violated: {s} {m['max_file_bytes']} bytes >= {MAX_FILE_GB} GB")
        inv_max = max((int(x.get("size") or 0) for x in inventory[m["repo"]]), default=0)
        if inv_max >= MAX_FILE_GB * 1e9:
            raise SystemExit(f"inventory max file cap violated: {s} {inv_max} bytes >= {MAX_FILE_GB} GB")

    token = read_token()
    if not shutil.which("hf"):
        raise SystemExit("hf CLI not found in PATH")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    HF_HOME.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    manifest.setdefault("generated", now_utc())
    manifest["download_order"] = DOWNLOAD_ORDER
    manifest["exclude_patterns"] = exclude_patterns
    prev_by_slug = {r["slug"]: r for r in manifest.get("repos", []) if isinstance(r, dict) and "slug" in r}

    need_bytes = 0
    for s in selected:
        exp = expected_files(inventory[models[s]["repo"]], exclude_patterns)
        already = sum(sz for rel, sz in exp if (MODELS_DIR / s / rel).is_file() and (MODELS_DIR / s / rel).stat().st_size == sz)
        need_bytes += max(0, sum(sz for _, sz in exp) - already)

    free = free_gb(ROOT)
    print(f"preflight: {len(selected)} repo(s) selected; ~{need_bytes / 1e9:.2f} GB to fetch; free disk {free:.1f} GB")
    if free < MIN_FREE_GB_WARN:
        print(f"WARNING: free disk {free:.1f} GB < {MIN_FREE_GB_WARN:.0f} GB pre-flight threshold")
    if not args.verify_only and not exclude_patterns and free - need_bytes / 1e9 < MIN_FREE_GB_KEEP:
        exclude_patterns = list(DISK_PRESSURE_EXCLUDES)
        manifest["exclude_patterns"] = exclude_patterns
        print(f"WARNING: projected free disk < {MIN_FREE_GB_KEEP:.0f} GB -> auto-applying disk-pressure excludes: {exclude_patterns}")
        need_bytes = sum(
            sum(sz for _, sz in expected_files(inventory[models[s]["repo"]], exclude_patterns)) for s in selected
        )

    failures = 0
    budget_exhausted = False
    t_run = time.time()
    for idx, slug in enumerate(selected, 1):
        if deadline is not None and time.time() >= deadline:
            budget_exhausted = True
            print(f"time budget reached; stopping before {slug} (re-run to resume)")
            break
        m = models[slug]
        repo = m["repo"]
        siblings = inventory[repo]
        log_path = LOG_DIR / f"{slug}.log"
        t0 = time.time()
        prev = prev_by_slug.get(slug)

        # Verify first: lets us skip already-complete repos and gives a clean post-state.
        ver = verify_repo(slug, repo, siblings, exclude_patterns)

        skip = False
        if args.verify_only:
            skip = True
        elif ver["_ok"]:
            skip = True
            print(f"[{idx:02d}/{len(selected):02d}] {slug:32s} already complete on disk ({ver['files_ok']}/{ver['files_expected']} files) - skipping download")

        started = (prev or {}).get("started") or now_utc()
        error: str | None = None
        blocked = False

        if not skip:
            if free_gb(ROOT) < MIN_FREE_GB_KEEP:
                error = f"insufficient disk: {free_gb(ROOT):.1f} GB free < {MIN_FREE_GB_KEEP:.0f} GB"
                blocked = False
            else:
                ok, blocked, err, budget_hit = run_hf_download(
                    slug, repo, token, exclude_patterns, deadline=deadline, stall_timeout=args.stall_timeout
                )
                if not ok:
                    error = err
                if budget_hit:
                    budget_exhausted = True
            ver = verify_repo(slug, repo, siblings, exclude_patterns)

        if ver["_ok"]:
            status = "ok"
            error = None
            blocked = False
        elif blocked:
            status = "blocked"
        else:
            status = "partial"

        if status != "ok":
            failures += 1

        rec = {
            "slug": slug,
            "repo": repo,
            "status": status,
            "started": started,
            "finished": now_utc(),
            "bytes_expected": ver["bytes_expected"],
            "bytes_on_disk": ver["bytes_on_disk"],
            "files_expected": ver["files_expected"],
            "files_present": ver["files_present"],
            "files_ok": ver["files_ok"],
            "missing": ver["missing"],
            "size_mismatches": ver["size_mismatches"],
            "extra": ver["extra"],
            "error": error,
            "log": f"logs/{slug}.log",
            "excluded_patterns": exclude_patterns,
        }
        prev_by_slug[slug] = rec
        manifest["repos"] = list(prev_by_slug.values())
        save_manifest(manifest)

        elapsed = time.time() - t0
        print(summary_line(idx, len(selected), slug, rec, elapsed), flush=True)
        if rec["missing"]:
            print(f"    missing ({len(rec['missing'])}): {rec['missing'][:5]}{' ...' if len(rec['missing']) > 5 else ''}")
        if rec["size_mismatches"]:
            print(f"    size_mismatches: {list(rec['size_mismatches'].items())[:5]}")
        if rec["extra"]:
            print(f"    extra ({len(rec['extra'])}): {rec['extra'][:5]}{' ...' if len(rec['extra']) > 5 else ''}")
        if rec["error"]:
            print(f"    error: {rec['error'].splitlines()[-1][:300] if rec['error'].strip() else rec['error'][:300]}")
        if budget_exhausted:
            print(f"    stopped on {slug}: time budget reached; re-run to resume")
            break

    total_t = time.time() - t_run
    counts = manifest.get("status_counts", {})
    print(
        f"done: {len(selected)} repo(s) in {total_t:.1f}s; "
        f"manifest statuses: ok={counts.get('ok', 0)} partial={counts.get('partial', 0)} blocked={counts.get('blocked', 0)}; "
        f"free disk {free_gb(ROOT):.1f} GB"
    )
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")
    if budget_exhausted:
        return 2  # more to do: re-run to resume
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
