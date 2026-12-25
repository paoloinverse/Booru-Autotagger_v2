#!/usr/bin/env python3
"""check_batching.py — batch-of-2 vs single-image check for one animetimm (timm) model.

Why: the full 6-fixture probes of `animetimm-eva-giant-560` and
`animetimm-vit-giantopt-siglip-384` ran in shards with `--light` (RLIMIT_CPU=600 s per process),
which skips the batch-of-2 test. This script re-runs just the batching check in one process:

  load timm model + model.safetensors (same code as the model-card snippet)
  preprocess fixtures 01_portrait.png and 02_landscape.png with preprocess.json ['test']
  single forward 01 -> raw_01, single forward 02 -> raw_02   (raw logits)
  batch-of-2 forward [01, 02] -> raw_b2
  max|Δ| = max(|raw_b2 - stack([raw_01, raw_02])|)           (same metric as other animetimm cards)

`--fast` (CPU-budget fallback): skip the single(02) forward; compare batch row 0 against
single(01) in logit space and batch row 1 against the recorded single-image probability row in
`reports/outputs/<slug>.npy` (cross-process).

Costs on 12 CPU threads (from the shard probes): load ~57 CPU-s + ~110 CPU-s/image for
eva-giant-560 -> ~500 CPU-s for the full check; load ~58 + ~89 CPU-s/image for
vit-giantopt-siglip-384 -> ~415 CPU-s. Both fit under the 600 CPU-s per-process cap.

Usage:
    python scripts/check_batching.py --slug animetimm-eva-giant-560
    python scripts/check_batching.py --slug animetimm-vit-giantopt-siglip-384
    python scripts/check_batching.py --slug animetimm-eva-giant-560 --fast
"""
from __future__ import annotations

import argparse
import inspect
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess_lib as P  # noqa: E402

THREADS = 12


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None


def _sigmoid(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64))).astype(np.float32)


def _create_timm(arch: str, n_classes: int, kwargs: dict):
    import timm

    try:
        return timm.create_model(arch, pretrained=False, num_classes=n_classes, **kwargs)
    except TypeError:
        cls = timm.models.model_entrypoint(arch)
        params = inspect.signature(cls.__init__).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = dict(kwargs)
        else:
            filtered = {k: v for k, v in kwargs.items() if k in params}
        return timm.create_model(arch, pretrained=False, num_classes=n_classes, **filtered)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--fast", action="store_true",
                    help="skip single(02); compare batch row 1 against the recorded npy row")
    ap.add_argument("--json", default=None, help="write the result JSON to this path")
    args = ap.parse_args()

    import pandas as pd
    import timm  # noqa: F401
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(THREADS)
    cpu_start = cpu_seconds()
    t_wall = time.time()

    slug = args.slug
    d = ROOT / "models" / slug
    cfg = json.loads((d / "config.json").read_text())
    tags = pd.read_csv(d / "selected_tags.csv")
    arch = (cfg.get("architecture") or cfg.get("model_name")
            or (cfg.get("pretrained_cfg") or {}).get("architecture"))
    model = _create_timm(arch, len(tags), dict(cfg.get("model_args") or {}))
    model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
    model.eval()
    cpu_after_load = cpu_seconds()

    pp = P.parse_preprocess_json(json.loads((d / "preprocess.json").read_text()), key="test")
    fx = json.loads((ROOT / "fixtures" / "fixtures.json").read_text())
    names = [f["name"] for f in fx]
    i01, i02 = names.index("01_portrait.png"), names.index("02_landscape.png")
    x01 = pp(P.load_rgb(str(ROOT / "fixtures" / "images" / "01_portrait.png")))
    x02 = pp(P.load_rgb(str(ROOT / "fixtures" / "images" / "02_landscape.png")))
    assert x01.shape == x02.shape, (x01.shape, x02.shape)

    def predict(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            out = model(torch.from_numpy(np.ascontiguousarray(batch)))
        return out.detach().cpu().numpy()

    raw01 = predict(x01[None])[0]
    raw02 = None if args.fast else predict(x02[None])[0]
    rawb = predict(np.stack([x01, x02]))  # batch of 2
    cpu_after_infer = cpu_seconds()

    row0_logit = float(np.abs(rawb[0] - raw01).max())
    if raw02 is not None:
        row1_logit = float(np.abs(rawb[1] - raw02).max())
        bdiff = max(row0_logit, row1_logit)
    else:
        row1_logit = None
        bdiff = row0_logit

    rec = np.load(ROOT / "reports" / "outputs" / f"{slug}.npy")
    p_b0 = _sigmoid(rawb[0])
    p_b1 = _sigmoid(rawb[1])
    p_s0 = _sigmoid(raw01)
    res = {
        "slug": slug,
        "arch": arch,
        "fixtures": ["01_portrait.png", "02_landscape.png"],
        "mode": "fast" if args.fast else "full",
        "n_classes": int(raw01.shape[0]),
        "max_abs_diff_batch2_vs_single_logits": bdiff,
        "row0_logits_max_abs_diff": row0_logit,
        "row1_logits_max_abs_diff": row1_logit,
        "row0_probs_max_abs_diff_vs_recorded": float(np.abs(p_b0 - rec[i01]).max()),
        "row1_probs_max_abs_diff_vs_recorded": float(np.abs(p_b1 - rec[i02]).max()),
        "single01_probs_max_abs_diff_vs_recorded": float(np.abs(p_s0 - rec[i01]).max()),
        "single02_probs_max_abs_diff_vs_recorded": (
            None if raw02 is None else float(np.abs(_sigmoid(raw02) - rec[i02]).max())),
        "cpu_seconds_load": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_infer": round(cpu_after_infer - cpu_after_load, 2),
        "cpu_seconds_total": round(cpu_seconds() - cpu_start, 2),
        "wall_seconds": round(time.time() - t_wall, 2),
        "peak_rss_mb": rss_mb(),
        "threads": THREADS,
    }
    print(json.dumps(res, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
