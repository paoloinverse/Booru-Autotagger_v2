#!/usr/bin/env python3
"""run_all.py — run probe_model.py over a group or slug list, one subprocess per model.

Usage:
    python scripts/run_all.py --group A
    python scripts/run_all.py --slugs wd-vit-v3 animetimm-swinv2-base-256

Per-model timeout: 600 s default, 1800 s for the huge slugs (HUGE_SLUGS).
Each probe runs in its own subprocess with stdout/stderr in logs/<slug>.probe.log;
the subprocess timeout is the probe timeout + 60 s grace so probe_model.py can write
its timeout card. One line per model is appended to logs/probe_all.out (and stdout).
Failures are recorded and the loop continues.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "models.yaml"

DEFAULT_TIMEOUT = 600
HUGE_TIMEOUT = 1800
HUGE_SLUGS = {
    "animetimm-eva-giant-560",
    "animetimm-vit-giantopt-siglip-384",
    "animetimm-convnextv2-huge",
    "pixai-tagger-v1",
    "cl-tagger-v2",
    "cl-tagger",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def load_manifest() -> dict:
    import yaml

    data = yaml.safe_load(MANIFEST_PATH.read_text())
    return {m["slug"]: m for m in data["models"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", choices=["A", "B", "C"], help="run all slugs of this guide group")
    ap.add_argument("--slugs", nargs="+", help="explicit slug list (overrides --group)")
    ap.add_argument("--fixtures", default=None, help="passed through to probe_model.py (e.g. 01,02)")
    ap.add_argument("--no-embed", action="store_true", help="passed through to probe_model.py")
    ap.add_argument("--timeout", type=int, default=None, help="override per-model timeout (seconds)")
    ap.add_argument("--out", default=str(ROOT / "logs" / "probe_all.out"),
                    help="append one line per model to this file")
    args = ap.parse_args()

    if not args.group and not args.slugs:
        ap.error("give --group A|B|C or --slugs ...")

    manifest = load_manifest()
    if args.slugs:
        bad = [s for s in args.slugs if s not in manifest]
        if bad:
            ap.error(f"unknown slug(s): {bad}")
        slugs = list(args.slugs)
    else:
        slugs = [s for s, m in manifest.items() if str(m.get("group_guide")) == args.group]
        if not slugs:
            ap.error(f"no slugs for group {args.group}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{now_utc()}] run_all: {len(slugs)} model(s): {', '.join(slugs)}", flush=True)

    results = []
    for slug in slugs:
        timeout = args.timeout or (HUGE_TIMEOUT if slug in HUGE_SLUGS else DEFAULT_TIMEOUT)
        cmd = [sys.executable, str(ROOT / "scripts" / "probe_model.py"),
               "--slug", slug, "--timeout", str(timeout)]
        if args.fixtures:
            cmd += ["--fixtures", args.fixtures]
        if args.no_embed:
            cmd += ["--no-embed"]

        log_path = ROOT / "logs" / f"{slug}.probe.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rc = None
        status = None
        try:
            with open(log_path, "w") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                      timeout=timeout + 60)
            rc = proc.returncode
            status = "ok" if rc == 0 else f"exit={rc}"
        except subprocess.TimeoutExpired:
            rc = -9
            status = "timeout"
        elapsed = time.time() - t0

        extra = ""
        spec_path = ROOT / "reports" / "specs" / f"{slug}.json"
        if spec_path.exists():
            try:
                c = json.loads(spec_path.read_text())
                ld = c.get("loader", {})
                extra = f" framework={ld.get('framework')} load={ld.get('load_seconds')}s"
                ng = len(c.get("gotchas") or [])
                if ng:
                    extra += f" gotchas={ng}"
            except Exception:
                pass
        line = f"[{now_utc()}] {slug}: {status} in {elapsed:.0f}s{extra}"
        print(line, flush=True)
        with open(out_path, "a") as f:
            f.write(line + "\n")
        results.append((slug, status, elapsed))

    n_ok = sum(1 for _, s, _ in results if s == "ok")
    summary = f"[{now_utc()}] SUMMARY: {n_ok}/{len(results)} ok"
    print(summary, flush=True)
    with open(out_path, "a") as f:
        f.write(summary + "\n")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
