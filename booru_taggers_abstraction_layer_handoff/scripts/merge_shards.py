#!/usr/bin/env python3
"""merge_shards.py — merge probe shards (probe_model.py --shard TAG) into the final card.

Usage:
    python scripts/merge_shards.py --slug animetimm-eva02-large-448 --shards a,b --extras x

Primary shards (--shards) must partition the full fixture set (fixtures/fixtures.json):
their per-fixture probability rows are concatenated in fixture order into the final
reports/outputs/<slug>.npy and reports/outputs/<slug>.json is regenerated.

Extras shards (--extras) may re-run a subset to measure batching / channel-scale sanity;
they contribute only to card["batching"], card["parity"]["channel_scale_sanity"],
preprocess notes and gotchas — never to outputs or timing.

Why: the sandbox enforces RLIMIT_CPU=600 s per process (hard, not raisable); big models
must be split across processes to fit the CPU budget.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_model as PM  # noqa: E402

PARTS_SPECS = ROOT / "reports" / "specs" / ".parts"
PARTS_OUTS = ROOT / "reports" / "outputs" / ".parts"
SPECS_DIR = ROOT / "reports" / "specs"
OUTPUTS_DIR = ROOT / "reports" / "outputs"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _load_part(slug: str, tag: str):
    spec = PARTS_SPECS / f"{slug}.{tag}.json"
    if not spec.exists():
        raise SystemExit(f"missing part spec: {spec}")
    card = json.loads(spec.read_text())
    npy = PARTS_OUTS / f"{slug}.{tag}.npy"
    arr = np.load(npy) if npy.exists() else None
    return card, arr


def _dedupe(seq):
    out, seen = [], set()
    for x in seq:
        k = x if isinstance(x, str) else json.dumps(x, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--shards", required=True,
                    help="comma-separated primary shard tags (must partition the fixture set)")
    ap.add_argument("--extras", default="", help="comma-separated extras shard tags (batching/sanity only)")
    args = ap.parse_args()

    fixture_names = [f["name"] for f in
                     json.loads((ROOT / "fixtures" / "fixtures.json").read_text())]
    tags = [t.strip() for t in args.shards.split(",") if t.strip()]
    extras = [t.strip() for t in args.extras.split(",") if t.strip()]

    parts = [_load_part(args.slug, t) for t in tags]
    eparts = [_load_part(args.slug, t) for t in extras]

    covered = []
    for c, _ in parts:
        covered += list(c.get("probe_fixtures") or [])
    if sorted(covered) != sorted(fixture_names) or len(covered) != len(set(covered)):
        raise SystemExit(f"primary shards must partition {fixture_names}; got {covered}")

    card = copy.deepcopy(parts[0][0])

    # --- outputs: concatenate primary shards' probability matrices in fixture order
    rows = {}
    for c, arr in parts:
        if arr is None:
            raise SystemExit(f"primary shard without .npy outputs: {c.get('probe_fixtures')}")
        for i, name in enumerate(c["probe_fixtures"]):
            rows[name] = arr[i]
    probs = np.stack([rows[n] for n in fixture_names]).astype(np.float32)

    slug_dir = PM.MODELS_DIR / args.slug
    taginfo = PM.read_tags(slug_dir, PM.discover_files(slug_dir))
    post = (parts[0][0].get("output") or {}).get("postprocess") or ""

    # --- runtime: weighted means over primary shards, max RSS, sums over all parts
    def _wmean(key: str):
        vals = [(len(c["probe_fixtures"]), c["runtime"].get(key)) for c, _ in parts]
        vals = [(n, v) for n, v in vals if v is not None]
        if not vals:
            return None
        return round(sum(n * v for n, v in vals) / sum(n for n, _ in vals), 4)

    spi = _wmean("seconds_per_image")
    ppi = _wmean("preprocess_seconds_per_image")
    cpi = _wmean("cpu_seconds_per_image")
    allp = parts + eparts
    rt = copy.deepcopy(parts[0][0].get("runtime") or {})
    rt.update({
        "seconds_per_image": spi,
        "preprocess_seconds_per_image": ppi,
        "peak_rss_mb": max((c["runtime"].get("peak_rss_mb") or 0) for c, _ in allp),
        "total_probe_seconds": round(sum((c["runtime"].get("total_probe_seconds") or 0) for c, _ in allp), 1),
        "cpu_seconds_total": round(sum((c["runtime"].get("cpu_seconds_total") or 0) for c, _ in allp), 2),
        "load_cpu_seconds": round(sum((c["runtime"].get("load_cpu_seconds") or 0) for c, _ in allp) / len(allp), 2),
        "cpu_seconds_per_image": cpi,
        "shards": {"primary": tags, "extras": extras},
    })
    card["runtime"] = rt

    # --- observed logit range across primary shards
    los = [c["output"]["observed_range"][0] for c, _ in parts]
    his = [c["output"]["observed_range"][1] for c, _ in parts]
    card["output"]["observed_range"] = [min(los), max(his)]

    # --- per-fixture threshold counts (pixai family): merge across primary shards
    thr = (card.get("tags") or {}).get("thresholds") or {}
    if isinstance(thr.get("observed_counts_above_default_threshold"), dict):
        merged_counts = {}
        for c, _ in parts:
            src = (((c.get("tags") or {}).get("thresholds") or {})
                   .get("observed_counts_above_default_threshold") or {})
            for fname in c.get("probe_fixtures") or []:
                if fname in src:
                    merged_counts[fname] = src[fname]
        card["tags"]["thresholds"]["observed_counts_above_default_threshold"] = merged_counts

    # --- batching: from any part that measured it (extras preferred)
    batching_measured = False
    for c, _ in eparts + parts:
        b = c.get("batching") or {}
        if b.get("max_abs_diff_batch2_vs_single") is not None:
            card["batching"] = b
            batching_measured = True
            break

    # --- channel/scale sanity: from any part that measured it (extras preferred)
    sanity_saturated = None
    for c, _ in eparts + parts:
        s = (c.get("parity") or {}).get("channel_scale_sanity") or {}
        if "documented" in s:
            card["parity"]["channel_scale_sanity"] = s
            if "sanity(" in (c.get("preprocess") or {}).get("notes", ""):
                card["preprocess"]["notes"] = c["preprocess"]["notes"]
            v255 = ((s.get("variants") or {}).get("[0,255] (no /255)") or {}).get("top1_conf")
            if v255 is not None and float(v255) >= 0.9999:
                sanity_saturated = float(v255)
            break

    # --- ONNX parity: combine the primary shards that ran it
    # (animetimm parts use "logits_max_abs_diff"; wd_v3 parts use "max_abs_diff";
    #  danbooru stores the model_prob-vs-model ONNX variant parity under "onnx_variants")
    def _parity_block(c):
        par = c.get("parity") or {}
        for name in ("onnx_vs_torch", "onnx_variants"):
            pv = par.get(name)
            if not isinstance(pv, dict):
                continue
            for k in ("logits_max_abs_diff", "max_abs_diff"):
                if isinstance(pv.get(k), (int, float)):
                    return name, k
        return None

    onnx_parts = [c for c, _ in parts if _parity_block(c)]
    if onnx_parts:
        blk, diff_key = _parity_block(onnx_parts[0])
        base = copy.deepcopy(onnx_parts[0]["parity"][blk])
        overlaps, per_fix = [], []
        for p in onnx_parts:
            pv = p["parity"][blk]
            overlaps += list(pv.get("top10_overlap_per_fixture") or [])
            if "max_abs_diff_per_fixture" in pv:
                per_fix += list(pv["max_abs_diff_per_fixture"])
        base[diff_key] = max(
            p["parity"][blk][diff_key] for p in onnx_parts)
        if per_fix:
            base["max_abs_diff_per_fixture"] = per_fix
        base["top10_overlap_per_fixture"] = overlaps
        base["top10_overlap_min"] = min(overlaps)
        base["n_fixtures"] = sum(int(p["parity"][blk].get("n_fixtures", 0))
                                 for p in onnx_parts)
        base["pass"] = (all(bool(p["parity"][blk].get("pass")) for p in onnx_parts)
                        and len(overlaps) == len(fixture_names))
        for k in ("prediction_vs_sigmoid_logits_max_abs_diff", "embedding_max_abs_diff"):
            vals = [p["parity"][blk][k] for p in onnx_parts
                    if k in p["parity"][blk]]
            if vals:
                base[k] = max(vals)
        card["parity"][blk] = base

    # --- embeddings: from a part where they are available
    if not (card.get("embeddings") or {}).get("available"):
        for c, _ in parts + eparts:
            e = c.get("embeddings") or {}
            if e.get("available"):
                card["embeddings"] = e
                break

    card["gotchas"] = _dedupe([g for c, _ in allp for g in (c.get("gotchas") or [])])
    if batching_measured:
        card["gotchas"] = [g for g in card["gotchas"] if "batching test skipped" not in g]
    if "documented" in ((card.get("parity") or {}).get("channel_scale_sanity") or {}):
        card["gotchas"] = [g for g in card["gotchas"] if "channel/scale sanity skipped" not in g]
    if sanity_saturated is not None:
        card["gotchas"].append(
            f"channel/scale sanity: the [0,255] variant saturates (top1_conf={sanity_saturated:g}, "
            "out-of-distribution input) — compare only documented RGB vs BGR")
    card["open_questions"] = _dedupe([q for c, _ in allp for q in (c.get("open_questions") or [])])
    card["gotchas"].append(
        f"probe split into {len(tags)} primary shard(s) [{','.join(tags)}]"
        + (f" + extras [{','.join(extras)}]" if extras else "")
        + f" because the sandbox enforces RLIMIT_CPU=600 s per process (hard, not raisable); "
          f"measured ~{cpi} CPU-s/image on {PM.THREADS} threads")
    card["probe_fixtures"] = fixture_names

    PM.OUTPUTS_DIR = OUTPUTS_DIR
    PM.write_outputs(args.slug, card, [probs[i] for i in range(len(fixture_names))],
                     fixture_names, taginfo["names"], taginfo["rating_tags"],
                     [spi or 0.0] * len(fixture_names), [ppi or 0.0] * len(fixture_names), post,
                     extra_stats={"cpu_seconds_per_image": cpi,
                                  "shards": {"primary": tags, "extras": extras}})
    card["generated"] = now_utc()
    (SPECS_DIR / f"{args.slug}.json").write_text(json.dumps(card, indent=2))
    print(f"MERGED {args.slug}: primary={tags} extras={extras} -> "
          f"reports/specs/{args.slug}.json ({probs.shape[0]} fixtures x {probs.shape[1]} classes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
