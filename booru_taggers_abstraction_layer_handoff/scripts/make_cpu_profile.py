#!/usr/bin/env python3
"""make_cpu_profile.py — summarise CPU-cost measurements from reports/specs/*.json.

Usage:
    python scripts/make_cpu_profile.py            # all spec cards
    python scripts/make_cpu_profile.py --slugs animetimm-eva-giant-560 ...

Writes reports/cpu_profile.json: per-model params, load CPU-s, CPU-s per image,
wall seconds per image, peak RSS — measured on the CPU-only sandbox (12 threads,
rusage utime+stime). Context: the sandbox enforces RLIMIT_CPU=600 s per process
(hard, not raisable), so probes of big models are split into --shard runs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECS = ROOT / "reports" / "specs"
OUT = ROOT / "reports" / "cpu_profile.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slugs", nargs="+", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    paths = ([SPECS / f"{s}.json" for s in args.slugs] if args.slugs
             else sorted(SPECS.glob("*.json")))
    models = {}
    for p in paths:
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        rt = c.get("runtime") or {}
        ld = c.get("loader") or {}
        models[c["slug"]] = {
            "repo": c.get("repo"),
            "arch": ld.get("arch"),
            "n_params": ld.get("n_params"),
            "load_seconds_wall": ld.get("load_seconds"),
            "load_cpu_seconds": rt.get("load_cpu_seconds"),
            "seconds_per_image_wall": rt.get("seconds_per_image"),
            "cpu_seconds_per_image": rt.get("cpu_seconds_per_image"),
            "peak_rss_mb": rt.get("peak_rss_mb"),
            "cpu_seconds_total_probe": rt.get("cpu_seconds_total"),
            "threads": rt.get("threads"),
            "shards": (rt.get("shards") or {}),
        }
    doc = {
        "schema": "cpu_profile/v1",
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "environment": {
            "device": "cpu",
            "threads": 12,
            "rlimit_cpu_seconds_per_process": 600,
            "rlimit_note": ("soft=hard=600 s, not raisable (no caps); a process burning 600 CPU-s "
                            "is SIGKILLed (exit=-9). 12 threads reach that in ~55-70 s wall."),
            "measurement": "resource.getrusage(RUSAGE_SELF) utime+stime; CPU-s per image = "
                           "(CPU after inference loop - CPU after load) / n_fixtures",
        },
        "models": models,
    }
    Path(args.out).write_text(json.dumps(doc, indent=2))
    print(f"wrote {args.out}: {len(models)} model(s)")
    for s, m in models.items():
        print(f"  {s}: {m['cpu_seconds_per_image']} CPU-s/img, "
              f"{m['seconds_per_image_wall']} s/img wall, load {m['load_cpu_seconds']} CPU-s, "
              f"{m['peak_rss_mb']} MB RSS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
