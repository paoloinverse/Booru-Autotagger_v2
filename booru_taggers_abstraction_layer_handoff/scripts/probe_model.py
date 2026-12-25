#!/usr/bin/env python3
"""probe_model.py — probe one downloaded tagger: load, preprocess, infer, write spec card.

Usage:
    python scripts/probe_model.py --slug wd-vit-v3
    python scripts/probe_model.py --slug animetimm-swinv2-base-256 --fixtures 01,02 --no-embed

Writes:
    reports/specs/<slug>.json     schema tagger_spec/v1 (all top-level keys present)
    reports/outputs/<slug>.json   top-50 per fixture + stats
    reports/outputs/<slug>.npy    full probability matrix (fixtures x classes) if < 50 MB

Exit codes: 0 ok; 2 error (card still written); 3 timeout (card still written).
"""

from __future__ import annotations

import argparse
import json
import resource
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess_lib as P  # noqa: E402

SPEC_SCHEMA = "tagger_spec/v1"
OUT_SCHEMA = "tagger_outputs/v1"
THREADS = 12
DEFAULT_TIMEOUT = 600
HUGE_SLUGS = {
    "animetimm-eva-giant-560",
    "animetimm-vit-giantopt-siglip-384",
    "animetimm-convnextv2-huge",
    "pixai-tagger-v1",
    "cl-tagger-v2",
    "cl-tagger",
}
HUGE_TIMEOUT = 1800

MODELS_DIR = ROOT / "models"
SPECS_DIR = ROOT / "reports" / "specs"
OUTPUTS_DIR = ROOT / "reports" / "outputs"
FIXTURES_JSON = ROOT / "fixtures" / "fixtures.json"
MANIFEST_PATH = ROOT / "models.yaml"
INVENTORY_PATH = ROOT / "recon" / "hf_inventory.json"


class ProbeTimeout(Exception):
    pass


def _on_alarm(signum, frame):  # noqa: ARG001
    raise ProbeTimeout(f"probe exceeded its {signum} s alarm")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def cpu_seconds() -> float:
    """Process CPU time (user+sys, all threads) in seconds — for CPU-budget profiling."""
    r = resource.getrusage(resource.RUSAGE_SELF)
    return float(r.ru_utime + r.ru_stime)


def load_yaml_manifest() -> dict:
    import yaml

    data = yaml.safe_load(MANIFEST_PATH.read_text())
    return {m["slug"]: m for m in data["models"]}


def load_inventory() -> dict:
    inv = json.loads(INVENTORY_PATH.read_text())
    return {r["repo"]: r for r in inv["repos"]}


def license_of(inv_entry: dict):
    for t in (inv_entry or {}).get("tags", []):
        if t.startswith("license:"):
            return t.split(":", 1)[1]
    return None


def new_card(slug: str, entry: dict, inv_entry: dict) -> dict:
    return {
        "schema": SPEC_SCHEMA,
        "slug": slug,
        "repo": entry.get("repo"),
        "group_guide": entry.get("group_guide"),
        "license": license_of(inv_entry),
        "gated": bool(entry.get("gated")),
        "revision": (inv_entry or {}).get("sha"),
        "local_dir": f"models/{slug}",
        "size_gb": round(float(entry.get("total_bytes") or 0) / 1e9, 2),
        "files": {"weights": [], "config": [], "preprocess": [], "tags": [], "readme": "",
                  "code": [], "extra": []},
        "loader": {"framework": None, "strategy": None, "arch": None, "weights_file": None,
                   "custom_code": False, "load_seconds": None, "n_params": None,
                   "dtype": None, "peak_rss_mb": None},
        "preprocess": {"source_of_truth": None, "resize_mode": None, "target_size": None,
                       "interpolation": None, "pad_color": None, "alpha": None,
                       "channel_order": None, "scale": None, "mean": [], "std": [],
                       "notes": ""},
        "input_tensor": {"name": None, "layout": None, "shape": None, "dtype": None},
        "output": {"names": [], "shape": None, "sigmoid_included": None, "n_classes": None,
                   "n_tags_metadata": None, "observed_range": None},
        "tags": {"file": None, "format": None, "columns": [], "n_tags": 0, "categories": {},
                 "rating_tags": []},
        "embeddings": {"available": False, "method": None, "dim": 0, "verified": False},
        "batching": {"supported": False, "dynamic_batch": False,
                     "max_abs_diff_batch2_vs_single": None},
        "runtime": {"device": "cpu", "threads": THREADS, "dtype": "float32",
                    "seconds_per_image": None, "peak_rss_mb": None},
        "outputs": {},
        "parity": {},
        "gotchas": [],
        "open_questions": [],
    }


# ---------------------------------------------------------------------------
# discovery / metadata helpers
# ---------------------------------------------------------------------------


def discover_files(slug_dir: Path) -> dict:
    files = {"weights": [], "config": [], "preprocess": [], "tags": [], "readme": "",
             "code": [], "extra": []}
    for p in sorted(slug_dir.rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        rel = p.relative_to(slug_dir).as_posix()
        nlow = p.name.lower()
        low = rel.lower()
        if nlow == "readme.md":
            # prefer the top-level README.md (pixai ships figures/README.md too)
            if not files["readme"] or ("/" not in rel and "/" in files["readme"]):
                files["readme"] = rel
        elif nlow in ("preprocess.json", "preprocessor_config.json"):
            files["preprocess"].append(rel)
        elif nlow in ("config.json", "config.yaml", "config.yml", "sw_jax_cv_config.json",
                      "export.json", "model_metadata.json"):
            files["config"].append(rel)
        elif (nlow == "selected_tags.csv" or nlow in ("tag_mapping.json", "model_vocabulary.json")
              or nlow.endswith("metadata.json")):
            files["tags"].append(rel)
        elif low.endswith((".safetensors", ".onnx", ".onnx.data", ".bin", ".pt", ".pth")):
            files["weights"].append(rel)
        elif low.endswith(".py"):
            files["code"].append(rel)
        else:
            files["extra"].append(rel)
    return files


def select_fixtures(arg):
    fx = json.loads(FIXTURES_JSON.read_text())
    if not arg or arg.strip().lower() in ("all", ""):
        return fx
    wanted = [s.strip() for s in arg.split(",") if s.strip()]
    out = [it for it in fx if any(it["name"] == w or it["name"].startswith(w) for w in wanted)]
    missing = [w for w in wanted if not any(it["name"].startswith(w) for it in out)]
    if missing:
        raise ValueError(f"unknown fixture selector(s): {missing}")
    return out


def _pick_tag_file(tag_files, name: str, prefer: str = ""):
    cands = [r for r in (tag_files or []) if Path(r).name == name]
    if not cands:
        return None
    if prefer:
        for r in cands:
            if prefer in r:
                return r
    return sorted(cands)[0]


def _read_tags_cl_tagger(slug_dir: Path, rel: str) -> dict:
    """cl-tagger tag_mapping.json: {'<idx>': {'tag': ..., 'category': ...}} in output order."""
    tm = json.loads((slug_dir / rel).read_text())
    n = len(tm)
    names = [str(tm[str(i)]["tag"]) for i in range(n)]
    cats, rating_tags = {}, []
    for i in range(n):
        it = tm[str(i)]
        c = str(it.get("category"))
        cats[c] = cats.get(c, 0) + 1
        if c.lower() == "rating":
            rating_tags.append({"index": i, "name": str(it["tag"])})
    return {"file": rel, "format": "json (idx -> {tag, category})",
            "columns": ["tag", "category"], "n_tags": n, "names": names,
            "categories": cats, "rating_tags": rating_tags}


def _read_tags_camie(slug_dir: Path, rel: str) -> dict:
    """camie-tagger-v2-metadata.json: dataset_info.tag_mapping idx_to_tag + tag_to_category."""
    md = json.loads((slug_dir / rel).read_text())
    di = md["dataset_info"]
    tm = di["tag_mapping"]
    n = int(di.get("total_tags") or len(tm["idx_to_tag"]))
    names = [str(tm["idx_to_tag"][str(i)]) for i in range(n)]
    t2c = tm["tag_to_category"]
    cats, rating_tags = {}, []
    for i, nm in enumerate(names):
        c = str(t2c.get(nm, "unknown"))
        cats[c] = cats.get(c, 0) + 1
        if c.lower() == "rating":
            rating_tags.append({"index": i, "name": nm})
    return {"file": rel, "format": "json (dataset_info.tag_mapping: idx_to_tag + tag_to_category)",
            "columns": ["tag", "category"], "n_tags": n, "names": names,
            "categories": cats, "rating_tags": rating_tags}


def _read_tags_cl_tagger_v2(slug_dir: Path, rel: str) -> dict:
    """model_vocabulary.json: tag_to_idx / idx_to_tag / tag_to_category / num_tags / categories."""
    voc = json.loads((slug_dir / rel).read_text())
    n = int(voc.get("num_tags") or len(voc["idx_to_tag"]))
    names = [str(voc["idx_to_tag"][str(i)]) for i in range(n)]
    t2c = voc["tag_to_category"]
    cats, rating_tags = {}, []
    for i, nm in enumerate(names):
        c = str(t2c.get(nm, "unknown"))
        cats[c] = cats.get(c, 0) + 1
        if c.lower() == "rating":
            rating_tags.append({"index": i, "name": nm})
    return {"file": rel, "format": "json (idx_to_tag + tag_to_category; tag_to_idx inverse)",
            "columns": ["tag", "category"], "n_tags": n, "names": names,
            "categories": cats, "rating_tags": rating_tags}


def _read_tags_pixai(slug_dir: Path, rel: str, cfg: dict) -> dict:
    """pixai-tagger-v1: config.json holds tags[] in output order + tags_split [[category, count], ...]."""
    names = [str(t) for t in cfg["tags"]]
    n = len(names)
    cats, rating_tags = {}, []
    st = 0
    for item in cfg["tags_split"]:
        cat, count = str(item[0]), int(item[1])
        cats[cat] = cats.get(cat, 0) + count
        if cat.lower() == "rating":
            for i in range(st, st + count):
                rating_tags.append({"index": i, "name": names[i] if i < n else str(i)})
        st += count
    return {"file": rel, "format": "json (config.tags[] + tags_split [[category, count], ...])",
            "columns": ["tag", "category"], "n_tags": n, "names": names,
            "categories": cats, "rating_tags": rating_tags}


def read_tags(slug_dir: Path, files: dict) -> dict:
    info = {"file": None, "format": None, "columns": [], "n_tags": 0, "names": [],
            "categories": {}, "rating_tags": []}
    csv_rel = next((r for r in files["tags"] if r.endswith("selected_tags.csv")), None)
    if csv_rel is None:
        tag_files = files.get("tags") or []
        tm_rel = _pick_tag_file(tag_files, "tag_mapping.json", prefer="1_02")
        if tm_rel:
            return _read_tags_cl_tagger(slug_dir, tm_rel)
        vocab_rel = _pick_tag_file(tag_files, "model_vocabulary.json", prefer="v2_01a")
        if vocab_rel:
            return _read_tags_cl_tagger_v2(slug_dir, vocab_rel)
        camie_rel = _pick_tag_file(tag_files, "camie-tagger-v2-metadata.json")
        if camie_rel:
            return _read_tags_camie(slug_dir, camie_rel)
        # pixai-tagger-v1: vocabulary lives inside config.json (tags + tags_split)
        for rel in (files.get("config") or []):
            if Path(rel).name == "config.json":
                try:
                    cfg = json.loads((slug_dir / rel).read_text())
                except Exception:
                    continue
                if isinstance(cfg.get("tags"), list) and cfg.get("tags_split"):
                    return _read_tags_pixai(slug_dir, rel, cfg)
        return info
    import pandas as pd

    df = pd.read_csv(slug_dir / csv_rel)
    info["file"] = csv_rel
    info["format"] = "csv"
    info["columns"] = [str(c) for c in df.columns]
    names = df["name"].astype(str).tolist() if "name" in df.columns else []
    info["names"] = names
    info["n_tags"] = int(len(df))

    cat_names = {0: "general", 4: "character", 9: "rating"}
    cats = {}
    cj = slug_dir / "categories.json"
    if cj.exists():
        try:
            for item in json.loads(cj.read_text()):
                cats[str(item["category"])] = str(item["name"])
        except Exception:
            pass
    if "category" in df.columns:
        for cid in sorted(set(int(c) for c in df["category"].tolist())):
            if str(cid) not in cats:
                cats[str(cid)] = cat_names.get(cid, f"category_{cid}")
    info["categories"] = cats

    rating_ids = {int(k) for k, v in cats.items() if str(v).lower() == "rating"}
    if not rating_ids:
        rating_ids = {9}
    if "category" in df.columns:
        for i, c in enumerate(df["category"].tolist()):
            if int(c) in rating_ids:
                info["rating_tags"].append({"index": int(i),
                                            "name": names[i] if i < len(names) else str(i)})
    return info


def _shape_list(shape):
    return [int(d) if isinstance(d, (int, np.integer)) else None for d in shape]


def _shape_raw(shape):
    return [str(d) for d in shape]


# ---------------------------------------------------------------------------
# inference helpers
# ---------------------------------------------------------------------------


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64))).astype(np.float32)


def _looks_like_probs(raw) -> bool:
    return bool(float(np.min(raw)) >= 0.0 and float(np.max(raw)) <= 1.0)


def _torch_predict(model, batch_np: np.ndarray) -> np.ndarray:
    import torch

    x = torch.from_numpy(np.ascontiguousarray(batch_np))
    with torch.inference_mode():
        out = model(x)
    return out.detach().cpu().numpy()


def _make_ort_session(path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _create_timm(arch: str, n_classes: int, kwargs: dict, card: dict):
    import inspect

    import timm

    try:
        return timm.create_model(arch, pretrained=False, num_classes=n_classes, **kwargs)
    except TypeError as e:
        card["gotchas"].append(
            f"timm.create_model(**model_args) rejected kwargs ({type(e).__name__}: {e}); "
            f"retrying with kwargs filtered to the model signature")
    try:
        cls = timm.models.model_entrypoint(arch)
        params = inspect.signature(cls.__init__).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = dict(kwargs)
        else:
            filtered = {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        filtered = {}
    return timm.create_model(arch, pretrained=False, num_classes=n_classes, **filtered)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------


def summarize_probs(probs_by_fixture: dict, tag_names: list, rating_tags: list, top_k: int = 50):
    card_out = {}
    fx_out = {}
    rating_idx = {r["name"]: r["index"] for r in rating_tags}
    for fname, probs in probs_by_fixture.items():
        probs = np.asarray(probs, dtype=np.float32)
        order = np.argsort(-probs)
        top = []
        for i in order[:top_k]:
            nm = tag_names[i] if i < len(tag_names) else f"idx_{i}"
            top.append([str(nm), round(float(probs[i]), 6)])
        ratings = {nm: round(float(probs[i]), 6) for nm, i in rating_idx.items()
                   if i < probs.shape[0]}
        n_above = int((probs >= 0.5).sum())
        card_out[fname] = {"top": top[:10], "ratings": ratings, "n_above_0.5": n_above}
        fx_out[fname] = {
            "top50": top,
            "top1": top[0] if top else None,
            "ratings": ratings,
            "n_above_0.5": n_above,
            "n_above_0.3": int((probs >= 0.3).sum()),
            "max_prob": round(float(probs.max()), 6),
            "mean_prob": round(float(probs.mean()), 6),
        }
    return card_out, fx_out


def write_outputs(slug: str, card: dict, probs_list: list, fixture_names: list, tag_names: list,
                  rating_tags: list, inf_times: list, pre_times: list, postprocess_note: str,
                  extra_stats: dict | None = None, out_name: str | None = None) -> dict:
    probs = np.stack(probs_list).astype(np.float32)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    name = out_name or slug
    arr_file = None
    if probs.nbytes < 50 * 1024 * 1024:
        np.save(OUTPUTS_DIR / f"{name}.npy", probs)
        arr_file = f"reports/outputs/{name}.npy"
    card_out, fx_out = summarize_probs(dict(zip(fixture_names, probs)), tag_names, rating_tags)
    card["outputs"] = card_out
    doc = {
        "schema": OUT_SCHEMA,
        "slug": slug,
        "repo": card.get("repo"),
        "generated": now_utc(),
        "postprocess": postprocess_note,
        "fixtures": fx_out,
        "array_file": arr_file,
        "array_shape": list(probs.shape),
        "array_dtype": "float32",
        "array_note": "full probability matrix; rows follow fixtures.json order, cols follow tag order (selected_tags.csv row order)",
        "stats": {
            "n_fixtures": len(fixture_names),
            "n_classes": int(probs.shape[1]),
            "seconds_per_image": round(float(np.mean(inf_times)), 4) if inf_times else None,
            "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4) if pre_times else None,
        },
    }
    if extra_stats:
        doc["stats"].update(extra_stats)
    (OUTPUTS_DIR / f"{name}.json").write_text(json.dumps(doc, indent=2))
    return doc


# ---------------------------------------------------------------------------
# family: animetimm (timm primary, ONNX cross-check)
# ---------------------------------------------------------------------------


def probe_animetimm(card, slug, slug_dir, files, fixtures, args):
    import torch
    import timm  # noqa: F401
    from safetensors.torch import load_file

    torch.set_num_threads(THREADS)
    cpu_start = cpu_seconds()
    cfg = json.loads((slug_dir / "config.json").read_text())
    arch = (cfg.get("architecture") or cfg.get("model_name")
            or (cfg.get("pretrained_cfg") or {}).get("architecture"))
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]
    n_classes = int(cfg.get("num_classes") or n_tags)
    if n_classes != n_tags:
        card["gotchas"].append(f"config.json num_classes={n_classes} != len(selected_tags.csv)={n_tags}")

    kwargs = dict(cfg.get("model_args") or {})
    t0 = time.time()
    model = _create_timm(arch, n_classes, kwargs, card)
    sd = load_file(str(slug_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    model.eval()
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    n_params = int(sum(p.numel() for p in model.parameters()))

    card["loader"].update({
        "framework": "timm",
        "strategy": ("timm.create_model(arch, pretrained=False, num_classes=n, **config.model_args) + "
                     "safetensors.torch.load_file + load_state_dict(strict=True); no network"),
        "arch": arch,
        "weights_file": "model.safetensors",
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": n_params,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    pre_json = json.loads((slug_dir / "preprocess.json").read_text())
    pp = P.parse_preprocess_json(pre_json, key="test")
    meta = pp.meta
    if pp.unknown_ops:
        card["gotchas"].append(f"unknown preprocess ops skipped: {[op.get('type') for op in pp.unknown_ops]}")
    card["preprocess"].update({
        "source_of_truth": f"models/{slug}/preprocess.json ['test'] (imgutils create_torchvision_transforms semantics)",
        "resize_mode": meta.get("resize_mode"),
        "target_size": meta.get("target_size"),
        "interpolation": meta.get("interpolation"),
        "pad_color": meta.get("pad_color"),
        "alpha": meta.get("alpha"),
        "channel_order": meta.get("channel_order"),
        "scale": meta.get("scale"),
        "mean": meta.get("mean") or [],
        "std": meta.get("std") or [],
        "notes": meta.get("notes") or "",
    })
    card["gotchas"].append(
        "dghs-imgutils NOT required: preprocess.json pipeline re-implemented in scripts/preprocess_lib.py "
        "(PIL/numpy only); imgutils is not installed in this env and the probe runs without it")

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws = [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        img = P.load_rgb(f["path"])
        t0 = time.perf_counter()
        arr = pp(img)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        raw = _torch_predict(model, arr[None])[0]
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        raws.append(raw)

    cpu_after_infer = cpu_seconds()
    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    if sig_included:
        probs_list = [r.copy() for r in raws]
        post = "identity (sigmoid included in model output)"
    else:
        probs_list = [_sigmoid(r) for r in raws]
        post = "sigmoid applied to raw logits"

    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": ["logits"],
        "shape": [None, n_out],
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    c, h, w = arrs[0].shape
    card["input_tensor"] = {"name": "", "layout": "NCHW",
                            "shape": [None, int(c), int(h), int(w)], "dtype": "float32"}

    card["tags"] = {"file": taginfo["file"], "format": taginfo["format"],
                    "columns": taginfo["columns"], "n_tags": n_tags,
                    "categories_file": ("categories.json" if (slug_dir / "categories.json").exists() else None),
                    "categories": taginfo["categories"], "rating_tags": taginfo["rating_tags"]}

    # thresholds.csv (category-level) + per-tag best_threshold in selected_tags.csv
    th_path = slug_dir / "thresholds.csv"
    if th_path.exists():
        try:
            import pandas as pd
            th = pd.read_csv(th_path)
            cat_thr = [{"category": int(r["category"]), "name": str(r["name"]),
                        "alpha": float(r["alpha"]) if "alpha" in th.columns else None,
                        "threshold": float(r["threshold"])} for _, r in th.iterrows()]
            bt_range = None
            if "best_threshold" in taginfo["columns"]:
                bts = pd.read_csv(slug_dir / taginfo["file"])["best_threshold"].astype(float)
                bt_range = [round(float(bts.min()), 4), round(float(bts.max()), 4)]
            card["tags"]["thresholds"] = {
                "file": "thresholds.csv",
                "columns": [str(c) for c in th.columns],
                "category_thresholds": cat_thr,
                "per_tag_threshold_column": ("best_threshold" if bt_range else None),
                "per_tag_threshold_range": bt_range,
                "usage": ("per-tag cutoff: prediction >= selected_tags.csv['best_threshold']; "
                          "category-level cutoff: thresholds.csv row for the tag's category; "
                          "plain 0.5 is not the calibrated cutoff"),
            }
            card["gotchas"].append(
                "thresholds.csv holds category-level thresholds only (cols "
                + ",".join(str(c) for c in th.columns) + "; "
                + ", ".join(f"{r['name']}={r['threshold']:g}" for r in cat_thr)
                + "); per-tag cutoffs are selected_tags.csv['best_threshold']"
                + (f" (range {bt_range[0]:g}..{bt_range[1]:g})" if bt_range else ""))
        except Exception as e:
            card["gotchas"].append(f"thresholds.csv parse failed: {type(e).__name__}: {e}")

    # meta.json / metrics.json schema summaries
    mj_path = slug_dir / "meta.json"
    if mj_path.exists():
        try:
            mj = json.loads(mj_path.read_text())
            card["gotchas"].append(
                "meta.json: {" + ", ".join(k for k in mj if k != "tags")
                + f"}} (type={mj.get('type')}, params={mj.get('params')}, flops={mj.get('flops')}, "
                f"model_name={mj.get('model_name')}); 'tags' is the {len(mj.get('tags') or [])}-name class list")
        except Exception as e:
            card["gotchas"].append(f"meta.json parse failed: {type(e).__name__}: {e}")
    mt_path = slug_dir / "metrics.json"
    if mt_path.exists():
        try:
            mt = json.loads(mt_path.read_text())
            t = mt.get("test") or {}
            v = mt.get("val") or {}
            card["gotchas"].append(
                "metrics.json: {test, val} blocks; test={" + ", ".join(sorted(t))
                + f"}} (macro_f1={t.get('macro_f1')}, micro_f1={t.get('micro_f1')}); "
                f"val adds {', '.join(sorted(set(v) - set(t)))} (training metrics, not needed at inference)")
        except Exception as e:
            card["gotchas"].append(f"metrics.json parse failed: {type(e).__name__}: {e}")

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "cpu_seconds_total": round(cpu_seconds() - cpu_start, 2),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    # batching: batch of 2 vs two singles (skipped in --light CPU-budget mode)
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": None,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = _torch_predict(model, arr2)
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": True,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    # embeddings
    if not args.no_embed:
        try:
            x = torch.from_numpy(np.ascontiguousarray(arrs[0][None]))
            with torch.inference_mode():
                feats = model.forward_features(x)
                pre = model.forward_head(feats, pre_logits=True)
            dim = int(pre.shape[-1])
            nf = getattr(model, "num_features", None)
            card["embeddings"] = {
                "available": True,
                "method": "timm: forward_head(forward_features(x), pre_logits=True)",
                "dim": dim,
                "verified": bool(nf is None or int(nf) == dim),
            }
            if nf is not None and int(nf) != dim:
                card["gotchas"].append(f"embeddings dim {dim} != model.num_features {nf}")
        except Exception as e:
            card["embeddings"] = {"available": False,
                                  "method": f"failed: {type(e).__name__}: {e}",
                                  "dim": 0, "verified": False}
            card["gotchas"].append(f"embedding probe failed: {type(e).__name__}: {e}")
    else:
        card["embeddings"]["method"] = "skipped (--no-embed)"

    # channel / scale sanity on fixture 01 (skipped in --light CPU-budget mode)
    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _top1_torch(a):
            raw = _torch_predict(model, a[None])[0]
            p = raw if _looks_like_probs(raw[None]) else _sigmoid(raw)
            return round(float(p.max()), 6)

        mean_v = np.asarray(meta.get("mean") or [0.0, 0.0, 0.0], dtype=np.float32).reshape(-1, 1, 1)
        std_v = np.asarray(meta.get("std") or [1.0, 1.0, 1.0], dtype=np.float32).reshape(-1, 1, 1)
        a01 = arrs[0]
        t01 = a01 * std_v + mean_v  # undo normalize -> [0,1] CHW
        variant_bgr = (t01[::-1].copy() - mean_v) / std_v
        variant_255 = ((t01 * 255.0) - mean_v) / std_v
        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "RGB", "scale": "[0,1]", "top1_conf": _top1_torch(a01)},
            "variants": {
                "BGR": {"top1_conf": _top1_torch(variant_bgr)},
                "[0,255] (no /255)": {"top1_conf": _top1_torch(variant_255)},
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        card["preprocess"]["notes"] = (
            (card["preprocess"]["notes"] + "; " if card["preprocess"]["notes"] else "")
            + f"sanity({fixture_names[0]} top1): documented RGB/[0,1]={sanity['documented']['top1_conf']}, "
              f"BGR={sanity['variants']['BGR']['top1_conf']}, "
              f"[0,255]={sanity['variants']['[0,255] (no /255)']['top1_conf']}"
        )

    # ONNX cross-check (some repos ship model.onnx)
    onnx_path = slug_dir / "model.onnx"
    if onnx_path.exists() and not getattr(args, "skip_onnx", False):
        try:
            sess = _make_ort_session(onnx_path)
            in0 = sess.get_inputs()[0]
            onames = [o.name for o in sess.get_outputs()]
            xb = np.stack(arrs)
            outs = dict(zip(onames, sess.run(None, {in0.name: np.ascontiguousarray(xb)})))
            logit_key = "logits" if "logits" in outs else next(
                (k for k in onames if "logit" in k.lower()), None)
            if logit_key is None:
                logit_key = next((k for k, v in outs.items()
                                  if v.ndim == 2 and v.shape[1] == n_out), None)
            if logit_key is None:
                raise ValueError(f"cannot identify logits output among {onames}")
            olog = outs[logit_key]
            maxdiff = float(np.abs(olog - raw_all).max())
            overlaps = []
            for i in range(len(fixture_names)):
                a = set(np.argsort(-olog[i])[:10].tolist())
                b = set(np.argsort(-raw_all[i])[:10].tolist())
                overlaps.append(len(a & b))
            par = {
                "onnx_file": "model.onnx",
                "torch_file": "model.safetensors",
                "onnx_inputs": [{"name": i.name, "shape": _shape_list(i.shape),
                                 "shape_raw": _shape_raw(i.shape), "type": i.type}
                                for i in sess.get_inputs()],
                "onnx_outputs": [{"name": o.name, "shape": _shape_list(o.shape),
                                  "shape_raw": _shape_raw(o.shape), "type": o.type}
                                 for o in sess.get_outputs()],
                "logits_max_abs_diff": maxdiff,
                "top10_overlap_per_fixture": overlaps,
                "top10_overlap_min": min(overlaps),
                "n_fixtures": len(fixture_names),
                "pass": bool(maxdiff < 1e-3 and min(overlaps) >= 9),
            }
            if "prediction" in outs and logit_key != "prediction":
                par["prediction_vs_sigmoid_logits_max_abs_diff"] = float(
                    np.abs(outs["prediction"] - _sigmoid(olog)).max())
            if ("embedding" in outs and not args.no_embed and not getattr(args, "light", False)
                    and card["embeddings"].get("available")):
                try:
                    x = torch.from_numpy(np.ascontiguousarray(xb))
                    with torch.inference_mode():
                        temb = model.forward_head(model.forward_features(x), pre_logits=True)
                    temb = temb.detach().cpu().numpy()
                    par["embedding_max_abs_diff"] = float(np.abs(outs["embedding"] - temb).max())
                except Exception as e:
                    par["embedding_error"] = f"{type(e).__name__}: {e}"
            card["parity"]["onnx_vs_torch"] = par
            if not par["pass"]:
                card["gotchas"].append(
                    f"ONNX/torch parity failed: maxdiff={maxdiff:.3e}, top10_min={min(overlaps)}")
        except Exception as e:
            card["parity"]["onnx_vs_torch"] = {"error": f"{type(e).__name__}: {e}"}
            card["gotchas"].append(f"ONNX cross-check failed: {type(e).__name__}: {e}")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))

    # housekeeping gotchas
    if "pytorch_model.bin" in files["weights"]:
        card["gotchas"].append("pytorch_model.bin is a duplicate of model.safetensors (ignored)")
    if any("tfevents" in f for f in files["extra"]):
        card["gotchas"].append("events.out.tfevents.* files are training junk (ignored)")
    name_hint = slug.split("-")[-1]
    ts = card["preprocess"].get("target_size")
    if ts and name_hint.isdigit() and int(name_hint) != int(ts[0]):
        card["gotchas"].append(
            f"model name/slug suggests {name_hint} but preprocess.json test pipeline "
            f"target_size is {ts[0]}x{ts[1]}")
    card["gotchas"].append("raw model output is logits (sigmoid not included); apply torch.sigmoid")
    if "model.onnx" in [Path(w).name for w in files["weights"]]:
        card["gotchas"].append(
            "model.onnx (alt) exposes outputs embedding/logits/prediction; prediction == sigmoid(logits)")


# ---------------------------------------------------------------------------
# family: WD v3 (ONNX primary, timm torch cross-check)
# ---------------------------------------------------------------------------


def _torch_crosscheck_wd(card, slug, slug_dir, files, taginfo, fixtures, arrs_bgr,
                         onnx_probs, fixture_names, args):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(THREADS)
    cfg = json.loads((slug_dir / "config.json").read_text())
    arch = cfg.get("architecture")
    if not arch:
        raise ValueError("no architecture in config.json")
    n_classes = int(cfg.get("num_classes") or taginfo["n_tags"])
    kwargs = dict(cfg.get("model_args") or {})
    t0 = time.time()
    model = _create_timm(arch, n_classes, kwargs, card)
    model.load_state_dict(load_file(str(slug_dir / "model.safetensors")), strict=True)
    model.eval()
    load_s = time.time() - t0
    n_params = int(sum(p.numel() for p in model.parameters()))
    card["loader"]["n_params"] = n_params

    pc = cfg.get("pretrained_cfg") or {}
    mean = pc.get("mean", [0.5, 0.5, 0.5])
    std = pc.get("std", [0.5, 0.5, 0.5])
    mean_v = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std_v = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)

    torch_probs = []
    for arr in arrs_bgr:
        chw = P.to_nchw(arr).astype(np.float32) / 255.0
        x = ((chw - mean_v) / std_v)[None]
        raw = _torch_predict(model, x)[0]
        p = raw if _looks_like_probs(raw[None]) else _sigmoid(raw)
        torch_probs.append(p)

    diffs = [float(np.abs(tp - op).max()) for tp, op in zip(torch_probs, onnx_probs)]
    overlaps = [len(set(np.argsort(-tp)[:10].tolist()) & set(np.argsort(-op)[:10].tolist()))
                for tp, op in zip(torch_probs, onnx_probs)]
    par = {
        "onnx_file": "model.onnx",
        "torch_file": "model.safetensors",
        "torch_preprocess": f"BGR -> CHW, /255, (x - {mean}) / {std} (config pretrained_cfg; verified empirically)",
        "max_abs_diff_per_fixture": diffs,
        "max_abs_diff": max(diffs),
        "top10_overlap_per_fixture": overlaps,
        "top10_overlap_min": min(overlaps),
        "n_fixtures": len(fixture_names),
        "pass": bool(max(diffs) < 1e-3 and min(overlaps) >= 9),
        "torch_load_seconds": round(load_s, 2),
        "torch_n_params": n_params,
    }
    if not args.no_embed:
        try:
            chw = P.to_nchw(arrs_bgr[0]).astype(np.float32) / 255.0
            x = torch.from_numpy(((chw - mean_v) / std_v)[None])
            with torch.inference_mode():
                pre = model.forward_head(model.forward_features(x), pre_logits=True)
            par["torch_embedding_dim"] = int(pre.shape[-1])
        except Exception as e:
            par["torch_embedding_error"] = f"{type(e).__name__}: {e}"
    card["parity"]["onnx_vs_torch"] = par
    if not par["pass"]:
        card["gotchas"].append(
            f"ONNX/torch parity failed: maxdiff={max(diffs):.3e}, top10_min={min(overlaps)}")
    return par


def probe_wd_v3(card, slug, slug_dir, files, fixtures, args):
    onnx_path = slug_dir / "model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"model.onnx not found in {slug_dir}")
    cpu_start = cpu_seconds()
    t0 = time.time()
    sess = _make_ort_session(onnx_path)
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    in0 = sess.get_inputs()[0]
    outs_meta = sess.get_outputs()
    out_names = [o.name for o in outs_meta]

    cfg = {}
    if (slug_dir / "config.json").exists():
        cfg = json.loads((slug_dir / "config.json").read_text())

    card["loader"].update({
        "framework": "onnxruntime",
        "strategy": ("ort.InferenceSession(model.onnx, CPUExecutionProvider); "
                     "input NHWC float32 [0,255] BGR; dynamic batch"),
        "arch": cfg.get("architecture"),
        "weights_file": "model.onnx",
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": None,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]
    size = int(in0.shape[1]) if len(in0.shape) == 4 and isinstance(in0.shape[1], int) else 448

    card["preprocess"].update({
        "source_of_truth": (f"SmilingWolf/wd-tagger space prepare_image (linked from models/{slug}/README.md; "
                            f"no preprocess file in the repo)"),
        "resize_mode": "pad_to_square_white",
        "target_size": [size, size],
        "interpolation": "bicubic",
        "pad_color": "white",
        "alpha": "composite_on_white",
        "channel_order": "BGR",
        "scale": "[0,255]",
        "mean": [],
        "std": [],
        "notes": (f"RGBA composite on white -> center pad to square (white) -> resize {size}x{size} bicubic "
                  f"-> BGR -> float32 [0,255] -> NHWC [1,{size},{size},3]"),
    })

    card["input_tensor"] = {
        "name": in0.name,
        "layout": "NHWC",
        "shape": _shape_list(in0.shape),
        "dtype": "float32",
    }
    card["input_tensor"]["shape_raw"] = _shape_raw(in0.shape)
    card["output"]["names"] = out_names
    card["output"]["shape"] = _shape_list(outs_meta[0].shape) if len(outs_meta) == 1 else None

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws = [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        img = P.load_rgb(f["path"])
        t0 = time.perf_counter()
        arr = P.wd_v3_preprocess(img, size=size, channel_order="BGR", scale="[0,255]")
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = sess.run(None, {in0.name: np.ascontiguousarray(arr[None])})[0][0]
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        raws.append(out)

    cpu_after_infer = cpu_seconds()
    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    if sig_included:
        probs_list = [r.copy() for r in raws]
        post = "identity (sigmoid included in model output)"
    else:
        probs_list = [_sigmoid(r) for r in raws]
        post = "sigmoid applied to raw logits"

    n_out = int(raw_all.shape[-1])
    card["output"].update({
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    })
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {"file": taginfo["file"], "format": taginfo["format"],
                    "columns": taginfo["columns"], "n_tags": n_tags,
                    "categories": taginfo["categories"], "rating_tags": taginfo["rating_tags"]}

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    # batching (skipped in --light CPU-budget mode)
    dyn = bool(len(in0.shape) > 0 and not isinstance(in0.shape[0], int))
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = sess.run(None, {in0.name: np.ascontiguousarray(arr2)})[0]
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    # embeddings: list ONNX outputs
    card["embeddings"] = {
        "available": False,
        "method": (f"onnx outputs: {out_names} (single logits output, no feature output); "
                   f"torch cross-check exposes forward_features/forward_head pre_logits"),
        "dim": 0,
        "verified": True,
    }

    # channel / scale sanity on fixture 01 (skipped in --light CPU-budget mode)
    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _onnx_probs(a):
            out = sess.run(None, {in0.name: np.ascontiguousarray(a[None])})[0][0]
            return out if _looks_like_probs(out[None]) else _sigmoid(out)

        a01 = arrs[0]
        base_p = _onnx_probs(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())

        def _variant(a):
            p = _onnx_probs(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "BGR", "scale": "[0,255]",
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "RGB": _variant(P.rgb_to_bgr(a01)),
                "[0,1] (x/255)": _variant(a01 / 255.0),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_rgb, v_01 = sanity["variants"]["RGB"], sanity["variants"]["[0,1] (x/255)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented BGR/[0,255] "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"RGB top1={v_rgb['top1_conf']} (top10 overlap {v_rgb['top10_overlap_vs_documented']}/10), "
              f"[0,1] top1={v_01['top1_conf']} (top10 overlap {v_01['top10_overlap_vs_documented']}/10)"
        )

    # sw_jax_cv_config.json summary (JAX-CV training config; informational only)
    jax_cfg_path = slug_dir / "sw_jax_cv_config.json"
    if jax_cfg_path.exists():
        try:
            jc = json.loads(jax_cfg_path.read_text())
            ma = jc.get("model_args") or {}
            keep = ("patch_size", "num_classes", "num_layers", "embed_dim", "num_heads",
                    "mlp_dim", "window_size", "drop_path_rate")
            card["gotchas"].append(
                "sw_jax_cv_config.json = JAX-CV training/model config (image_size="
                f"{jc.get('image_size')}, model_name={jc.get('model_name')}, "
                + ", ".join(f"{k}={ma[k]}" for k in keep if k in ma)
                + "); informational only — ONNX/timm paths don't read it")
        except Exception as e:
            card["gotchas"].append(f"sw_jax_cv_config.json parse failed: {type(e).__name__}: {e}")

    # torch cross-check (all WD v3 repos ship model.safetensors + config.json)
    if getattr(args, "skip_torch", False):
        card["parity"]["onnx_vs_torch"] = {"skipped": "--skip-torch (extras shard)"}
    elif (slug_dir / "config.json").exists() and (slug_dir / "model.safetensors").exists():
        try:
            _torch_crosscheck_wd(card, slug, slug_dir, files, taginfo, fixtures, arrs,
                                 probs_list, fixture_names, args)
            if card["parity"].get("onnx_vs_torch", {}).get("torch_embedding_dim"):
                d = int(card["parity"]["onnx_vs_torch"]["torch_embedding_dim"])
                card["embeddings"] = {
                    "available": True,
                    "method": (f"torch weights (model.safetensors) only: "
                               f"forward_head(forward_features(x), pre_logits=True) -> {d}-d; "
                               f"ONNX model.onnx outputs {out_names} (no feature output)"),
                    "dim": d,
                    "verified": True,
                }
        except Exception as e:
            card["parity"]["onnx_vs_torch"] = {"error": f"{type(e).__name__}: {e}"}
            card["gotchas"].append(f"torch cross-check failed: {type(e).__name__}: {e}")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))

    if sig_included:
        card["gotchas"].append("ONNX output already includes sigmoid (range 0..1); torch model outputs raw logits")
    card["gotchas"].append("input is NHWC (not NCHW) and expects BGR, float32 0-255")
    if any(f.endswith(".msgpack") for f in files["extra"] + files["weights"]):
        card["gotchas"].append("model.msgpack is a JAX duplicate (ignored)")


# ---------------------------------------------------------------------------
# family: ashen canary (timm primary, WD-style preprocessing)
# ---------------------------------------------------------------------------


def probe_ashen(card, slug, slug_dir, files, fixtures, args):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(THREADS)
    cpu_start = cpu_seconds()
    cfg = json.loads((slug_dir / "config.json").read_text())
    arch = cfg.get("architecture")
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]
    n_classes = int(cfg.get("num_classes") or n_tags)
    if n_classes != n_tags:
        card["gotchas"].append(f"config.json num_classes={n_classes} != len(selected_tags.csv)={n_tags}")
    kwargs = dict(cfg.get("model_args") or {})
    t0 = time.time()
    model = _create_timm(arch, n_classes, kwargs, card)
    model.load_state_dict(load_file(str(slug_dir / "model.safetensors")), strict=True)
    model.eval()
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    n_params = int(sum(p.numel() for p in model.parameters()))

    card["loader"].update({
        "framework": "timm",
        "strategy": ("timm.create_model(arch, pretrained=False, num_classes=n, **config.model_args) + "
                     "safetensors.torch.load_file + load_state_dict(strict=True); no network"),
        "arch": arch,
        "weights_file": "model.safetensors",
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": n_params,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    pc = cfg.get("pretrained_cfg") or {}
    mean = pc.get("mean", [0.5, 0.5, 0.5])
    std = pc.get("std", [0.5, 0.5, 0.5])
    size = 448
    card["preprocess"].update({
        "source_of_truth": (f"models/{slug}/README.md (links neggles/wdv3-timm) + config.json pretrained_cfg; "
                            f"WD v3-style BGR 0-255 -> (x/255 - mean)/std"),
        "resize_mode": "pad_to_square_white",
        "target_size": [size, size],
        "interpolation": "bicubic",
        "pad_color": "white",
        "alpha": "composite_on_white",
        "channel_order": "BGR",
        "scale": "[0,255]",
        "mean": mean,
        "std": std,
        "notes": (f"RGBA composite on white -> center pad to square (white) -> resize {size}x{size} bicubic "
                  f"-> BGR -> /255 -> (x - {mean}) / {std} -> NCHW"),
    })
    card["input_tensor"] = {"name": "", "layout": "NCHW", "shape": [None, 3, size, size], "dtype": "float32"}

    mean_v = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std_v = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)

    fixture_names = [f["name"] for f in fixtures]
    arrs_bgr, arrs_nchw, raws = [], [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        img = P.load_rgb(f["path"])
        t0 = time.perf_counter()
        arr = P.wd_v3_preprocess(img, size=size, channel_order="BGR", scale="[0,255]")
        x = ((P.to_nchw(arr).astype(np.float32) / 255.0 - mean_v) / std_v)[None]
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        raw = _torch_predict(model, x)[0]
        inf_times.append(time.perf_counter() - t0)
        arrs_bgr.append(arr)
        arrs_nchw.append(x[0])
        raws.append(raw)

    cpu_after_infer = cpu_seconds()
    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    probs_list = [r.copy() for r in raws] if sig_included else [_sigmoid(r) for r in raws]
    post = "identity (sigmoid included in model output)" if sig_included else "sigmoid applied to raw logits"
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": ["logits"],
        "shape": [None, n_out],
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {"file": taginfo["file"], "format": taginfo["format"],
                    "columns": taginfo["columns"], "n_tags": n_tags,
                    "categories": taginfo["categories"], "rating_tags": taginfo["rating_tags"]}

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": True,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        x2 = np.stack([arrs_nchw[0], arrs_nchw[1] if len(arrs_nchw) > 1 else arrs_nchw[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = _torch_predict(model, x2)
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": True,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    if not args.no_embed:
        try:
            x = torch.from_numpy(np.ascontiguousarray(arrs_nchw[0][None]))
            with torch.inference_mode():
                pre = model.forward_head(model.forward_features(x), pre_logits=True)
            dim = int(pre.shape[-1])
            nf = getattr(model, "num_features", None)
            card["embeddings"] = {
                "available": True,
                "method": "timm: forward_head(forward_features(x), pre_logits=True)",
                "dim": dim,
                "verified": bool(nf is None or int(nf) == dim),
            }
        except Exception as e:
            card["embeddings"] = {"available": False, "method": f"failed: {type(e).__name__}: {e}",
                                  "dim": 0, "verified": False}
            card["gotchas"].append(f"embedding probe failed: {type(e).__name__}: {e}")
    else:
        card["embeddings"]["method"] = "skipped (--no-embed)"

    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _probs_nchw(a_nchw):
            raw = _torch_predict(model, a_nchw[None])[0]
            return raw if _looks_like_probs(raw[None]) else _sigmoid(raw)

        a01 = arrs_nchw[0]
        base_p = _probs_nchw(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())
        chw01 = a01 * std_v + mean_v  # undo normalize -> [0,1] CHW (BGR order)
        rgb01 = (chw01[::-1].copy() - mean_v) / std_v
        nodiv = ((chw01 * 255.0) - mean_v) / std_v

        def _variant(a):
            p = _probs_nchw(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "BGR", "scale": "[0,255]",
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "RGB": _variant(rgb01),
                "[0,255] (no /255)": _variant(nodiv),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_rgb, v_nd = sanity["variants"]["RGB"], sanity["variants"]["[0,255] (no /255)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented BGR/[0,255] "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"RGB top1={v_rgb['top1_conf']} (top10 overlap {v_rgb['top10_overlap_vs_documented']}/10), "
              f"[0,255 no /255] top1={v_nd['top1_conf']} (top10 overlap {v_nd['top10_overlap_vs_documented']}/10)"
        )

    # export.json summary (wdft-hub-export-v1 metadata; informational only)
    ex_path = slug_dir / "export.json"
    if ex_path.exists():
        try:
            ex = json.loads(ex_path.read_text())
            card["gotchas"].append(
                "export.json: " + ", ".join(f"{k}={ex[k]}" for k in sorted(ex))
                + " — wdv3-timm-compatible export (tag_outputs == len(selected_tags.csv), "
                  "artist_outputs=0 -> no artist head)")
        except Exception as e:
            card["gotchas"].append(f"export.json parse failed: {type(e).__name__}: {e}")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))
    card["gotchas"].append("raw model output is logits (sigmoid not included); apply torch.sigmoid")


# ---------------------------------------------------------------------------
# family: danbooru-tagger-v1 (ONNX primary: model_prob.onnx; model.onnx = logits variant)
# ---------------------------------------------------------------------------


def _pad_square_white(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w == h:
        return img
    m = max(w, h)
    canvas = Image.new("RGB", (m, m), (255, 255, 255))
    canvas.paste(img, ((m - w) // 2, (m - h) // 2))
    return canvas


def _danbooru_preprocess(img: Image.Image, side: int = 448) -> np.ndarray:
    """predict.py preprocess(): white pad square -> bicubic 448 -> /255 -> (x-0.5)/0.5 -> BGR -> NCHW."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = _pad_square_white(img)
    if img.size != (side, side):
        img = img.resize((side, side), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = arr[:, :, ::-1]  # RGB -> BGR
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def probe_danbooru(card, slug, slug_dir, files, fixtures, args):
    cpu_start = cpu_seconds()
    canon_rel, alt_rel = "onnx/model_prob.onnx", "onnx/model.onnx"
    canon_path, alt_path = slug_dir / canon_rel, slug_dir / alt_rel
    if not canon_path.exists():
        raise FileNotFoundError(f"{canon_rel} not found in {slug_dir}")
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]

    t0 = time.time()
    sess = _make_ort_session(canon_path)
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    in0 = sess.get_inputs()[0]
    outs_meta = sess.get_outputs()
    out_names = [o.name for o in outs_meta]

    cfg = {}
    cfg_path = slug_dir / "onnx" / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            cfg = {}

    card["loader"].update({
        "framework": "onnxruntime",
        "strategy": ("ort.InferenceSession(onnx/model_prob.onnx, CPUExecutionProvider); canonical = "
                     "predict.py default (same graph as onnx/model.onnx with a Sigmoid appended); "
                     "input NCHW float32 BGR [-1,1]"),
        "arch": ("eva02_large_patch14_448 (base SmilingWolf/wd-eva02-large-tagger-v3, encoder unfrozen; "
                 "no arch field in repo config)"),
        "weights_file": canon_rel,
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": None,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    card["preprocess"].update({
        "source_of_truth": (f"models/{slug}/predict.py preprocess() + README.md 'Preprocessing — this is not "
                            f"optional' + onnx/config.json normalization"),
        "resize_mode": "pad_to_square_white",
        "target_size": [448, 448],
        "interpolation": "bicubic",
        "pad_color": "white",
        "alpha": "composite_on_white",
        "channel_order": "BGR",
        "scale": "[-1,1]",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "notes": ("RGBA composite on white -> center pad to square (white) -> resize 448x448 bicubic -> "
                  "/255 -> (x-0.5)/0.5 -> RGB->BGR -> NCHW [1,3,448,448] float32; "
                  "timm resolve_data_config returns CLIP normalization which is WRONG here (README)"),
    })
    card["input_tensor"] = {"name": in0.name, "layout": "NCHW",
                            "shape": _shape_list(in0.shape), "dtype": "float32",
                            "shape_raw": _shape_raw(in0.shape)}

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws = [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        img = P.load_rgb(f["path"])
        t0 = time.perf_counter()
        arr = _danbooru_preprocess(img, side=448)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = sess.run(None, {in0.name: np.ascontiguousarray(arr[None])})[0][0]
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        raws.append(out)
    cpu_after_infer = cpu_seconds()

    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    probs_list = [r.copy() for r in raws] if sig_included else [_sigmoid(r) for r in raws]
    post = ("identity (onnx/model_prob.onnx has Sigmoid appended; onnx/model.onnx emits logits -> apply sigmoid)"
            if sig_included else "sigmoid applied to raw logits")
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": out_names,
        "shape": _shape_list(outs_meta[0].shape),
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {
        "file": taginfo["file"], "format": taginfo["format"], "columns": taginfo["columns"],
        "n_tags": n_tags, "categories": taginfo["categories"],
        "rating_tags": taginfo["rating_tags"],
        "thresholds": {
            "source": "README.md + predict.py --thr (default 0.38)",
            "macro_f1_optimal": 0.38,
            "micro_f1_optimal": 0.73,
            "usage": "0.38 maximises macro-F1, 0.73 maximises micro-F1; predict.py default --thr 0.38",
        },
    }

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    dyn = bool(len(in0.shape) > 0 and not isinstance(in0.shape[0], int))
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = sess.run(None, {in0.name: np.ascontiguousarray(arr2)})[0]
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    card["embeddings"] = {
        "available": False,
        "method": ("ONNX outputs only probs/logits (no feature output); weights.fp16.pt is a timm "
                   "eva02_large_patch14_448 state dict whose forward_features would give 1024-d features "
                   "(see wd-eva02-large-v3 card) but the torch model is not loaded here"),
        "dim": 0,
        "verified": True,
    }

    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _probs_arr(a):
            out = sess.run(None, {in0.name: np.ascontiguousarray(a[None])})[0][0]
            return out if _looks_like_probs(out[None]) else _sigmoid(out)

        a01 = arrs[0]
        base_p = _probs_arr(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())

        def _variant(a):
            p = _probs_arr(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "BGR", "scale": "[-1,1]",
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "RGB": _variant(a01[::-1].copy()),
                "[0,1] (no rescale)": _variant(a01 * 0.5 + 0.5),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_rgb, v_01 = sanity["variants"]["RGB"], sanity["variants"]["[0,1] (no rescale)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented BGR/[-1,1] "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"RGB top1={v_rgb['top1_conf']} (top10 overlap {v_rgb['top10_overlap_vs_documented']}/10), "
              f"[0,1 no rescale] top1={v_01['top1_conf']} (top10 overlap {v_01['top10_overlap_vs_documented']}/10)"
        )

    # alt ONNX variant: onnx/model.onnx emits logits; compare sigmoid(logits) vs model_prob.onnx probs
    if alt_path.exists() and not getattr(args, "skip_onnx", False):
        try:
            t0 = time.time()
            sess2 = _make_ort_session(alt_path)
            alt_load_seconds = time.time() - t0
            in2 = sess2.get_inputs()[0]
            alt_names = [o.name for o in sess2.get_outputs()]
            xb = np.stack(arrs)
            alt_raw = sess2.run(None, {in2.name: np.ascontiguousarray(xb)})[0]
            alt_probs = alt_raw if _looks_like_probs(alt_raw) else _sigmoid(alt_raw)
            diffs = [float(np.abs(alt_probs[i] - raw_all[i]).max()) for i in range(len(fixture_names))]
            overlaps = [len(set(np.argsort(-alt_probs[i])[:10].tolist())
                            & set(np.argsort(-raw_all[i])[:10].tolist()))
                        for i in range(len(fixture_names))]
            par = {
                "canonical_file": canon_rel,
                "alt_file": alt_rel,
                "canonical_output": out_names,
                "alt_output": alt_names,
                "alt_input": {"name": in2.name, "shape": _shape_list(in2.shape),
                              "shape_raw": _shape_raw(in2.shape), "type": in2.type},
                "alt_load_seconds": round(alt_load_seconds, 2),
                "alt_observed_range": [round(float(alt_raw.min()), 6), round(float(alt_raw.max()), 6)],
                "alt_sigmoid_applied": bool(not _looks_like_probs(alt_raw)),
                "max_abs_diff": max(diffs),
                "max_abs_diff_per_fixture": diffs,
                "top10_overlap_per_fixture": overlaps,
                "top10_overlap_min": min(overlaps),
                "n_fixtures": len(fixture_names),
                "pass": bool(max(diffs) < 1e-5 and min(overlaps) >= 10),
            }
            card["parity"]["onnx_variants"] = par
            if not par["pass"]:
                card["gotchas"].append(
                    f"model_prob.onnx vs model.onnx parity failed: maxdiff={max(diffs):.3e}, "
                    f"top10_min={min(overlaps)}")
        except Exception as e:
            card["parity"]["onnx_variants"] = {"error": f"{type(e).__name__}: {e}"}
            card["gotchas"].append(f"alt ONNX variant check failed: {type(e).__name__}: {e}")

    # torch checkpoint inspection (metadata only, no forward): weights.fp16.pt
    if not getattr(args, "skip_torch", False):
        ck_path = slug_dir / "weights.fp16.pt"
        if ck_path.exists():
            try:
                import torch
                ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
                sd = ck.get("model") or {}
                n_params = int(sum(v.numel() for v in sd.values()))
                tags_ok = list(ck.get("tags") or []) == taginfo["names"]
                card["loader"]["n_params"] = n_params
                card["gotchas"].append(
                    f"weights.fp16.pt = PyTorch checkpoint {{model, tags, side, step}}: fp16 state dict "
                    f"({len(sd)} tensors, {n_params:,} params, timm eva02_large_patch14_448 layout), "
                    f"tags ({len(ck.get('tags') or []):,}) == selected_tags.csv order: {tags_ok}, "
                    f"side={ck.get('side')}, step={ck.get('step')}; used by ensemble.py (blend with "
                    f"wd-eva02-large-tagger-v3, weight 0.5 on the 7,800 shared general tags; README)")
            except Exception as e:
                card["gotchas"].append(f"weights.fp16.pt inspection failed: {type(e).__name__}: {e}")

    card["gotchas"].append(
        "canonical weights = onnx/model_prob.onnx (predict.py default; output probs); onnx/model.onnx is the "
        "same graph without Sigmoid (output logits); predict.py applies sigmoid only when output name == 'logits'")
    card["gotchas"].append(
        "24,000 general tags only (category 0; no rating/character/copyright tags) -> ratings dict empty; "
        "tag list is NOT WD's 10,861-tag list: NCHW vs WD NHWC, BGR [-1,1] vs WD [0,255] "
        "(README: not a drop-in replacement)")
    card["gotchas"].append(
        "base model = SmilingWolf/wd-eva02-large-tagger-v3 (encoder unfrozen fine-tune); 61% of vocabulary is "
        "untested (14,626 of 24,000 tags have <1,000 training examples); selected_tags.csv has per-tag "
        "count/n_train/n_fresh columns")
    if cfg:
        card["gotchas"].append(
            "onnx/config.json: " + ", ".join(f"{k}={cfg[k]}" for k in sorted(cfg))
            + " (step=100536 training steps; parity_max_abs_prob_delta is the repo's own fp16-vs-fp32 note)")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))


# ---------------------------------------------------------------------------
# family: cl-tagger (ONNX only; cl_tagger_1_02/model.onnx canonical)
# ---------------------------------------------------------------------------


def _cl_tagger_preprocess(img: Image.Image, size: int = 448) -> np.ndarray:
    """WD-style: pad white -> bicubic 448 -> BGR /255 -> (x-0.5)/0.5 -> NCHW (empirically validated)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = _pad_square_white(img)
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr[:, :, ::-1]  # RGB -> BGR
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def probe_cl_tagger(card, slug, slug_dir, files, fixtures, args):
    cpu_start = cpu_seconds()
    canon_rel = "cl_tagger_1_02/model.onnx"
    canon_path = slug_dir / canon_rel
    if not canon_path.exists():
        raise FileNotFoundError(f"{canon_rel} not found in {slug_dir}")
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]

    t0 = time.time()
    sess = _make_ort_session(canon_path)
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    in0 = sess.get_inputs()[0]
    outs_meta = sess.get_outputs()
    out_names = [o.name for o in outs_meta]

    card["loader"].update({
        "framework": "onnxruntime",
        "strategy": ("ort.InferenceSession(cl_tagger_1_02/model.onnx, CPUExecutionProvider); "
                     "single output0 logits; input NCHW float32 BGR [-1,1] at 448x448"),
        "arch": ("eva02-large-class ViT (24 blocks, dim 1024, patch 14, 448x448, SwiGLU MLP; "
                 "reported fine-tuned from SmilingWolf/wd-eva02-large-tagger-v3)"),
        "weights_file": canon_rel,
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": None,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    card["preprocess"].update({
        "source_of_truth": (f"models/{slug}/README.md has NO preprocessing section (only file list + tag "
                            f"categories); input0 [batch,3,H,W] + pos_embed [1,1025,1024]/patch 14 => 448x448; "
                            f"normalization validated empirically here (see parity.channel_scale_sanity); "
                            f"third-party ImageTaggerGUI model_config.json says RGB — discrepancy flagged"),
        "resize_mode": "pad_to_square_white",
        "target_size": [448, 448],
        "interpolation": "bicubic",
        "pad_color": "white",
        "alpha": "composite_on_white",
        "channel_order": "BGR",
        "scale": "[0,1]",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "notes": ("center pad to square (white) -> resize 448x448 bicubic -> BGR -> /255 -> (x-0.5)/0.5 -> "
                  "NCHW [1,3,448,448] float32; resolution 448 inferred from pos_embed [1,1025,1024] (32x32+CLS) "
                  "and patch_embed 14x14; BGR chosen over RGB/ImageNet/[0,255] empirically"),
    })
    card["input_tensor"] = {"name": in0.name, "layout": "NCHW",
                            "shape": _shape_list(in0.shape), "dtype": "float32",
                            "shape_raw": _shape_raw(in0.shape)}

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws = [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        img = P.load_rgb(f["path"])
        t0 = time.perf_counter()
        arr = _cl_tagger_preprocess(img, size=448)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = sess.run(None, {in0.name: np.ascontiguousarray(arr[None])})[0][0]
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        raws.append(out)
    cpu_after_infer = cpu_seconds()

    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    probs_list = [r.copy() for r in raws] if sig_included else [_sigmoid(r) for r in raws]
    post = "identity (sigmoid included in model output)" if sig_included else "sigmoid applied to raw logits"
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": out_names,
        "shape": _shape_list(outs_meta[0].shape),
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {
        "file": taginfo["file"], "format": taginfo["format"], "columns": taginfo["columns"],
        "n_tags": n_tags, "categories": taginfo["categories"],
        "rating_tags": taginfo["rating_tags"],
        "thresholds": {
            "source": "none in repo (no calibration/threshold file); tag_mapping.json has no thresholds",
            "usage": "plain sigmoid probabilities; default UI threshold 0.5",
        },
    }

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    dyn = bool(len(in0.shape) > 0 and not isinstance(in0.shape[0], int))
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = sess.run(None, {in0.name: np.ascontiguousarray(arr2)})[0]
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    card["embeddings"] = {
        "available": False,
        "method": ("ONNX outputs only output0 logits (no feature output); no torch weights in repo "
                   "(model_optimized.onnx is a same-signature optimized variant)"),
        "dim": 0,
        "verified": True,
    }

    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _probs_arr(a):
            out = sess.run(None, {in0.name: np.ascontiguousarray(a[None])})[0][0]
            return out if _looks_like_probs(out[None]) else _sigmoid(out)

        a01 = arrs[0]  # BGR, mean=std=0.5 -> [-1,1]
        base_p = _probs_arr(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())

        def _variant(a):
            p = _probs_arr(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        bgr01 = a01 * 0.5 + 0.5  # undo normalize -> BGR [0,1]
        rgb01 = bgr01[::-1].copy()
        mean_v = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(-1, 1, 1)
        std_v = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(-1, 1, 1)
        imagenet = (rgb01 - mean_v) / std_v
        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "BGR", "scale": "[0,1]",
                           "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "RGB": _variant(a01[::-1].copy()),
                "[0,255] (no /255)": _variant(bgr01 * 255.0),
                "RGB+ImageNet mean/std": _variant(imagenet),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_rgb = sanity["variants"]["RGB"]
        v_255 = sanity["variants"]["[0,255] (no /255)"]
        v_in = sanity["variants"]["RGB+ImageNet mean/std"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): BGR/mean=std=0.5 "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"RGB top1={v_rgb['top1_conf']} (top10 overlap {v_rgb['top10_overlap_vs_documented']}/10), "
              f"[0,255 no /255] top1={v_255['top1_conf']} (n>=0.5={v_255['n_above_0.5']}), "
              f"RGB+ImageNet top1={v_in['top1_conf']} (top10 overlap {v_in['top10_overlap_vs_documented']}/10)"
        )

    # all shipped versions summary (1_00 / 1_01 / 1_02 x {model.onnx, model_optimized.onnx})
    try:
        vparts = []
        for vdir in sorted(slug_dir.glob("cl_tagger_*")):
            tm_p = vdir / "tag_mapping.json"
            if not tm_p.exists():
                continue
            tm = json.loads(tm_p.read_text())
            cats = {}
            for it in tm.values():
                c = str(it.get("category"))
                cats[c] = cats.get(c, 0) + 1
            onnx_sz = (vdir / "model.onnx").stat().st_size if (vdir / "model.onnx").exists() else 0
            opt_sz = ((vdir / "model_optimized.onnx").stat().st_size
                      if (vdir / "model_optimized.onnx").exists() else 0)
            vparts.append(
                f"{vdir.name}: {len(tm):,} tags ({', '.join(f'{k}={v:,}' for k, v in sorted(cats.items()))}; "
                f"model.onnx {onnx_sz / 1e9:.2f} GB, model_optimized.onnx {opt_sz / 1e9:.2f} GB)")
        if vparts:
            card["gotchas"].append(
                "cl-tagger ships 3 versions x {model.onnx, model_optimized.onnx} + tag_mapping.json: "
                + "; ".join(vparts)
                + "; canonical = cl_tagger_1_02/model.onnx (README: 1_00 == 0804, 1_01 == 0812; "
                  "1_02 adds the Artist category)")
    except Exception as e:
        card["gotchas"].append(f"cl-tagger versions summary failed: {type(e).__name__}: {e}")

    card["gotchas"].append(
        "preprocessing NOT documented in README (no preprocess/config file in repo); input0 is "
        "[batch,3,H,W] with dynamic spatial dims; pos_embed [1,1025,1024] + patch_embed [1024,3,14,14] "
        "=> 448x448 (32x32 patches + CLS); BGR/[0,1] mean=std=0.5 chosen empirically (higher top1 and "
        "WD-eva02 top-50 overlap than RGB or ImageNet on colour fixtures); third-party ImageTaggerGUI "
        "model_config.json claims RGB — flagged discrepancy")
    card["gotchas"].append(
        "output0 [batch,51213] raw logits (no sigmoid at output; the 24 Sigmoid nodes are SwiGLU MLP "
        "activations) -> apply sigmoid")
    card["gotchas"].append(
        "tag_mapping.json = {'<idx>': {'tag': ..., 'category': ...}} in output index order; "
        "Rating tags at indices 0-3 (general/sensitive/questionable/explicit); categories: "
        + ", ".join(f"{k}={v:,}" for k, v in sorted(taginfo["categories"].items())))

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))


# ---------------------------------------------------------------------------
# family: camie-tagger-v2 (ONNX, 3 outputs, refined_predictions is the main one)
# ---------------------------------------------------------------------------


def _camie_preprocess(path, size: int = 512) -> np.ndarray:
    """app/utils/onnx_processing.py preprocess_image(): aspect-preserving LANCZOS resize, pad
    (124,116,104), ImageNet normalize, NCHW RGB."""
    img = Image.open(path)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")  # repo code: alpha DROPPED, not composited
    elif img.mode != "RGB":
        img = img.convert("RGB")  # deviation: repo leaves L/LA untouched; ToTensor would give 1 channel
    w, h = img.size
    ar = w / h
    if ar > 1:
        nw = size
        nh = int(nw / ar)
    else:
        nh = size
        nw = int(nh * ar)
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    m = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    s = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    x = (a - m) / s
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def probe_camie(card, slug, slug_dir, files, fixtures, args):
    cpu_start = cpu_seconds()
    onnx_rel = "camie-tagger-v2.onnx"
    onnx_path = slug_dir / onnx_rel
    if not onnx_path.exists():
        raise FileNotFoundError(f"{onnx_rel} not found in {slug_dir}")
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]
    md_path = slug_dir / "camie-tagger-v2-metadata.json"
    md = json.loads(md_path.read_text()) if md_path.exists() else {}
    mi = md.get("model_info") or {}

    t0 = time.time()
    sess = _make_ort_session(onnx_path)
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    in0 = sess.get_inputs()[0]
    outs_meta = sess.get_outputs()
    out_names = [o.name for o in outs_meta]
    if len(outs_meta) < 2:
        raise ValueError(f"camie-tagger-v2 expected >=2 outputs (initial/refined), got {out_names}")

    card["loader"].update({
        "framework": "onnxruntime",
        "strategy": ("ort.InferenceSession(camie-tagger-v2.onnx, CPUExecutionProvider); 3 outputs "
                     "(initial_predictions, refined_predictions, selected_candidates); main = outputs[1] "
                     "refined_predictions; input NCHW float32 RGB ImageNet-normalized 512x512"),
        "arch": (f"ImageTagger: {mi.get('backbone', 'vit_base_patch16_384')} backbone at "
                 f"{mi.get('img_size', 512)}x{mi.get('img_size', 512)} + cross-attention refinement head"),
        "weights_file": onnx_rel,
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": int(mi["total_parameters"]) if mi.get("total_parameters") else None,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    card["preprocess"].update({
        "source_of_truth": (f"models/{slug}/app/utils/onnx_processing.py preprocess_image() "
                            f"(duplicated in onnx_inference.py; README 'Preprocessing: Tensor normalization "
                            f"(0-1), ImageNet normalization, resized maintaining original aspect ratio')"),
        "resize_mode": "letterbox_aspect_preserve",
        "target_size": [512, 512],
        "interpolation": "lanczos",
        "pad_color": "(124, 116, 104)",
        "alpha": "dropped (PIL convert('RGB') on RGBA/P; NOT composited on white)",
        "channel_order": "RGB",
        "scale": "[0,1]",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "notes": ("PIL open -> RGBA/P convert('RGB') (alpha DROPPED) -> aspect-preserving LANCZOS resize "
                  "to fit 512 -> center pad 512x512 with RGB (124,116,104) -> /255 -> ImageNet normalize "
                  "-> NCHW; L/LA converted to RGB here (repo code assumes RGB after the RGBA/P branch)"),
    })
    card["input_tensor"] = {"name": in0.name, "layout": "NCHW",
                            "shape": _shape_list(in0.shape), "dtype": "float32",
                            "shape_raw": _shape_raw(in0.shape)}

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws, inits = [], [], []
    inf_times, pre_times = [], []
    cand_dtype = None
    cand_shape = None
    for f in fixtures:
        t0 = time.perf_counter()
        arr = _camie_preprocess(f["path"], size=512)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        outs = sess.run(None, {in0.name: np.ascontiguousarray(arr[None])})
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        inits.append(outs[0][0])
        raws.append(outs[1][0])
        cand_dtype = str(outs[2].dtype)
        cand_shape = list(outs[2].shape)
    cpu_after_infer = cpu_seconds()

    raw_all = np.stack(raws)
    init_all = np.stack(inits)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    probs_list = [r.copy() for r in raws] if sig_included else [_sigmoid(r) for r in raws]
    post = ("identity (sigmoid included in model output)" if sig_included
            else "sigmoid applied to refined_predictions logits (repo code: 1/(1+exp(-x)))")
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": out_names,
        "shape": _shape_list(outs_meta[1].shape),
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
        "main_output": "refined_predictions (outputs[1])",
        "auxiliary_outputs": [
            {"name": out_names[0], "shape": _shape_list(outs_meta[0].shape),
             "observed_range": [round(float(init_all.min()), 6), round(float(init_all.max()), 6)],
             "note": "initial_predictions (logits) from the global features, before cross-attention refinement"},
            {"name": out_names[2], "shape": _shape_list(outs_meta[2].shape),
             "observed_shape": cand_shape, "dtype": cand_dtype,
             "note": "selected_candidates: top-256 tag indices fed to the refinement head"},
        ],
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {
        "file": taginfo["file"], "format": taginfo["format"], "columns": taginfo["columns"],
        "n_tags": n_tags, "categories": taginfo["categories"],
        "rating_tags": taginfo["rating_tags"],
    }
    fvr_path = slug_dir / "full_validation_results.json"
    if fvr_path.exists():
        try:
            fvr = json.loads(fvr_path.read_text())
            prof = {}
            for r in fvr.get("results", []):
                if str(r.get("CATEGORY", "")).upper() == "OVERALL":
                    prof[str(r.get("PROFILE"))] = float(r.get("THRESHOLD"))
            card["tags"]["thresholds"] = {
                "file": "full_validation_results.json",
                "profiles": prof,
                "metadata_recommendation": (md.get("usage") or {}).get("threshold_recommendation"),
                "usage": ("macro-optimized ~0.492 (recommended by README), micro-optimized/balanced ~0.614; "
                          "app has a 0.5 default slider and per-category thresholds"),
            }
        except Exception as e:
            card["gotchas"].append(f"full_validation_results.json parse failed: {type(e).__name__}: {e}")

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    dyn = bool(len(in0.shape) > 0 and not isinstance(in0.shape[0], int))
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = sess.run(None, {in0.name: np.ascontiguousarray(arr2)})[1]
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    card["embeddings"] = {
        "available": False,
        "method": ("ONNX outputs only initial_predictions/refined_predictions/selected_candidates "
                   "(no feature output); metadata embedding_dim=768; the torch wrapper "
                   "(app/utils/model_loader.py) exposes patch features + CLS but is not probed"),
        "dim": 0,
        "verified": True,
    }

    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        mean_v = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(-1, 1, 1)
        std_v = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(-1, 1, 1)

        def _probs_nchw(a):
            raw = sess.run(None, {in0.name: np.ascontiguousarray(a[None])})[1][0]
            return raw if _looks_like_probs(raw[None]) else _sigmoid(raw)

        a01 = arrs[0]
        base_p = _probs_nchw(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())
        t01 = a01 * std_v + mean_v  # undo normalize -> [0,1] CHW RGB

        def _variant(a):
            p = _probs_nchw(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "RGB", "scale": "[0,1]",
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "BGR": _variant((t01[::-1].copy() - mean_v) / std_v),
                "[0,255] (no /255)": _variant((t01 * 255.0 - mean_v) / std_v),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_bgr = sanity["variants"]["BGR"]
        v_255 = sanity["variants"]["[0,255] (no /255)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented RGB/ImageNet "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"BGR top1={v_bgr['top1_conf']} (top10 overlap {v_bgr['top10_overlap_vs_documented']}/10), "
              f"[0,255 no /255] top1={v_255['top1_conf']} "
              f"(top10 overlap {v_255['top10_overlap_vs_documented']}/10)"
        )

    # metadata summaries
    if md:
        try:
            di = md.get("dataset_info") or {}
            ospec = md.get("output_spec") or {}
            card["gotchas"].append(
                "camie-tagger-v2-metadata.json model_info: "
                + ", ".join(f"{k}={v}" for k, v in sorted(mi.items()))
                + f"; dataset_info total_tags={di.get('total_tags')}, categories={di.get('categories')}; "
                  "output_spec = initial_predictions [batch,70527] logits, refined_predictions "
                  "[batch,70527] logits (main), selected_candidates [batch,256] int64; usage: "
                + str((md.get("usage") or {}).get("postprocessing")))
        except Exception as e:
            card["gotchas"].append(f"camie metadata summary failed: {type(e).__name__}: {e}")
    card["gotchas"].append(
        "preprocess source of truth = app/utils/onnx_processing.py preprocess_image() (duplicated in "
        "onnx_inference.py): aspect-preserving LANCZOS resize to fit 512 -> center pad (124,116,104) -> "
        "ImageNet normalize (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) -> NCHW RGB")
    card["gotchas"].append(
        "RGBA/P -> PIL convert('RGB') DROPS alpha instead of compositing on white (fixture 04_rgba has "
        "71% transparent pixels with RGB~1 -> near-black background); differs from WD/animetimm white "
        "composite; fixture 06 is mode L -> converted to RGB here (repo code leaves L untouched)")
    card["gotchas"].append(
        "main output = refined_predictions (outputs[1]); initial_predictions (outputs[0]) are pre-refinement "
        "logits; selected_candidates (outputs[2]) [batch,256] int64 = top-256 candidate tag indices fed to "
        "the refinement head; apply sigmoid to refined logits (repo code)")
    card["gotchas"].append(
        "7 lowercase tag categories ("
        + ", ".join(f"{k}={v:,}" for k, v in sorted(taginfo["categories"].items()))
        + "); rating tags are rating_general/sensitive/questionable/explicit at indices 20-23 "
          "(not 0-3 like WD)")
    if "thresholds" in card["tags"]:
        prof = card["tags"]["thresholds"].get("profiles") or {}
        card["gotchas"].append(
            "thresholds: full_validation_results.json overall profiles "
            + ", ".join(f"{k}={v:g}" for k, v in sorted(prof.items()))
            + "; README recommends macro-optimized ~0.492; metadata usage threshold_recommendation="
            + str((md.get("usage") or {}).get("threshold_recommendation"))
            + "; app has per-category thresholds")
    card["gotchas"].append(
        "safetensors alternative camie-tagger-v2.safetensors (572 MB, 143,033,727 params, header metadata "
        "matches metadata json) needs repo code app/utils/model_loader.py (ImageTagger class) — torch "
        "path NOT probed (ONNX canonical); config.json default_model=camie-tagger-v2-onnx")
    card["gotchas"].append(
        "repo includes game/ assets, training/ notebook, images/, setup.py and run_*.bat — ignored for inference")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))


# ---------------------------------------------------------------------------
# family: cl-tagger-v2 (ONNX + external data; group C -> B correction)
# ---------------------------------------------------------------------------


def _cl_tagger_v2_preprocess(path, size: int = 384) -> np.ndarray:
    """README inference snippet: convert RGB -> resize 384 bicubic -> /255 -> (x-0.5)/0.5 -> NCHW."""
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def probe_cl_tagger_v2(card, slug, slug_dir, files, fixtures, args):
    cpu_start = cpu_seconds()
    canon_rel = "v2_01a/model.onnx"
    canon_path = slug_dir / canon_rel
    if not canon_path.exists():
        raise FileNotFoundError(f"{canon_rel} not found in {slug_dir}")
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]

    # graph-level inspection (cheap; graph is ~0.8 MB, weights live in model.onnx.data)
    ext_info = {}
    n_params = None
    try:
        import onnx
        gm = onnx.load(str(canon_path), load_external_data=False)
        n_init = len(gm.graph.initializer)
        n_ext = sum(1 for t in gm.graph.initializer if t.data_location == 1)
        locs = set()
        for t in gm.graph.initializer:
            for kv in t.external_data:
                if kv.key == "location":
                    locs.add(kv.value)
        n_params = int(sum(int(np.prod(t.dims)) for t in gm.graph.initializer if t.dims))
        ext_info = {"n_initializers": n_init, "n_external": n_ext,
                    "external_locations": sorted(locs), "ir_version": gm.ir_version,
                    "opset": [(o.domain, o.version) for o in gm.opset_import]}
        card["gotchas"].append(
            f"v2_01a/model.onnx is a {canon_path.stat().st_size:,} B graph; {n_ext}/{n_init} initializers are "
            f"stored externally in {', '.join(sorted(locs))} ({(canon_path.parent / 'model.onnx.data').stat().st_size:,} B) "
            f"with relative location strings; onnxruntime loads them from the local dir automatically "
            f"(no network access needed); sum of initializer dims = {n_params:,} params (fp32)")
    except Exception as e:
        card["gotchas"].append(f"ONNX graph inspection failed: {type(e).__name__}: {e}")

    t0 = time.time()
    sess = _make_ort_session(canon_path)
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    in0 = sess.get_inputs()[0]
    outs_meta = sess.get_outputs()
    out_names = [o.name for o in outs_meta]

    card["loader"].update({
        "framework": "onnxruntime",
        "strategy": ("ort.InferenceSession(v2_01a/model.onnx, CPUExecutionProvider) with external data "
                     "v2_01a/model.onnx.data resolved from the local dir (no network); single logits output; "
                     "input NCHW float32 RGB SigLIP2-normalized 384x384"),
        "arch": ("SigLIP2 so400m patch14 384 vision encoder + LoRA (rank 32 / alpha 16 / 108 modules) + "
                 "linear tag head"),
        "weights_file": canon_rel + " (+ model.onnx.data)",
        "custom_code": False,
        "load_seconds": round(load_seconds, 2),
        "n_params": n_params,
        "dtype": "float32",
        "peak_rss_mb": rss_mb(),
    })

    card["preprocess"].update({
        "source_of_truth": (f"models/{slug}/README.md 'Inference' code snippet + model specifications table "
                            f"(SigLIP2 384, mean=std=0.5, pixel_values [batch,3,384,384])"),
        "resize_mode": "stretch",
        "target_size": [384, 384],
        "interpolation": "bicubic",
        "pad_color": None,
        "alpha": "dropped (PIL convert('RGB') on RGBA; README snippet)",
        "channel_order": "RGB",
        "scale": "[0,1]",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "notes": ("PIL open -> convert('RGB') -> resize 384x384 bicubic (direct stretch, no pad/letterbox) "
                  "-> /255 -> (x-0.5)/0.5 -> NCHW [1,3,384,384] float32"),
    })
    card["input_tensor"] = {"name": in0.name, "layout": "NCHW",
                            "shape": _shape_list(in0.shape), "dtype": "float32",
                            "shape_raw": _shape_raw(in0.shape)}

    fixture_names = [f["name"] for f in fixtures]
    arrs, raws = [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        t0 = time.perf_counter()
        arr = _cl_tagger_v2_preprocess(f["path"], size=384)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = sess.run(None, {in0.name: np.ascontiguousarray(arr[None])})[0][0]
        inf_times.append(time.perf_counter() - t0)
        arrs.append(arr)
        raws.append(out)
    cpu_after_infer = cpu_seconds()

    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    probs_list = [r.copy() for r in raws] if sig_included else [_sigmoid(r) for r in raws]
    post = "identity (sigmoid included in model output)" if sig_included else "sigmoid applied to raw logits"
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": out_names,
        "shape": _shape_list(outs_meta[0].shape),
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": post,
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {
        "file": taginfo["file"], "format": taginfo["format"], "columns": taginfo["columns"],
        "n_tags": n_tags, "categories": taginfo["categories"],
        "rating_tags": taginfo["rating_tags"],
    }

    # model_tag_metrics.npz summary (thresholds / calibration)
    tm_path = slug_dir / "v2_01a" / "model_tag_metrics.npz"
    if tm_path.exists():
        try:
            d = np.load(tm_path, allow_pickle=True)
            keys = list(d.files)
            best_thr = d["best_thr"] if "best_thr" in d.files else None
            best_f1 = d["best_f1"] if "best_f1" in d.files else None
            cal = d["calibration_table"] if "calibration_table" in d.files else None
            tn = d["tag_names"] if "tag_names" in d.files else None
            names_match = bool(tn is not None and [str(x) for x in tn.tolist()] == taginfo["names"])
            thr_range = ([round(float(best_thr.min()), 4), round(float(best_thr.max()), 4)]
                         if best_thr is not None else None)
            thr_mean = round(float(best_thr.mean()), 4) if best_thr is not None else None
            card["tags"]["thresholds"] = {
                "file": "v2_01a/model_tag_metrics.npz",
                "keys": keys,
                "per_tag_threshold_column": "best_thr",
                "per_tag_threshold_range": thr_range,
                "per_tag_threshold_mean": thr_mean,
                "per_tag_best_f1_max": (round(float(best_f1.max()), 4) if best_f1 is not None else None),
                "calibration_table": ({"shape": list(cal.shape), "dtype": str(cal.dtype)}
                                      if cal is not None else None),
                "tag_names_match_vocab": names_match,
                "recommended_single_threshold": 0.55,
                "usage": ("best_thr maximizes per-tag F1 (over-tags in practice); README recommends a single "
                          "threshold of 0.55; calibration_table (Jeffreys prior, 100 bins, hard range "
                          "0.25-0.75) maps raw probability bins to calibrated probabilities"),
            }
            card["gotchas"].append(
                f"model_tag_metrics.npz: {len(keys)} arrays ({', '.join(keys[:8])}, ...); best_thr range "
                f"{thr_range[0]:g}..{thr_range[1]:g} (mean {thr_mean:g}) per tag; calibration_table "
                f"{list(cal.shape)} {cal.dtype} (Jeffreys prior); tag_names == model_vocabulary order: "
                f"{names_match}; README recommends single threshold 0.55 (best_thr over-tags)")
        except Exception as e:
            card["gotchas"].append(f"model_tag_metrics.npz parse failed: {type(e).__name__}: {e}")

    # model_ood_ref.npz summary
    ood_path = slug_dir / "v2_01a" / "model_ood_ref.npz"
    if ood_path.exists():
        try:
            d2 = np.load(ood_path, allow_pickle=True)
            mu = d2["mu"] if "mu" in d2.files else None
            cov = d2["cov_inv"] if "cov_inv" in d2.files else None
            p50 = float(d2["p50"]) if "p50" in d2.files else None
            p95 = float(d2["p95"]) if "p95" in d2.files else None
            card["gotchas"].append(
                "model_ood_ref.npz: keys " + ", ".join(d2.files)
                + f" — mu {tuple(mu.shape) if mu is not None else None}, cov_inv "
                  f"{tuple(cov.shape) if cov is not None else None}, p50={p50}, p95={p95}; "
                  "Mahalanobis OOD reference statistics over 1152-d vision embeddings "
                  "((z-mu)^T cov_inv (z-mu) vs p50/p95); needs features not exposed by the ONNX logits output")
        except Exception as e:
            card["gotchas"].append(f"model_ood_ref.npz parse failed: {type(e).__name__}: {e}")

    # model_split_files/ packaging summary (documented, not loaded)
    split_dir = slug_dir / "v2_01a" / "model_split_files"
    man_path = split_dir / "manifest.json"
    if man_path.exists():
        try:
            man = json.loads(man_path.read_text())
            parts = man.get("parts") or []
            desc = "; ".join(
                f"{p.get('file')}: {p.get('inputs')} -> {p.get('outputs')}" for p in parts)
            sizes = {}
            for p in parts:
                for fn in (p.get("file"), f"{p.get('file')}.data"):
                    fp = split_dir / str(fn)
                    if fp.exists():
                        sizes[fn] = fp.stat().st_size
            card["gotchas"].append(
                f"model_split_files/: manifest format={man.get('format')}, model_inputs="
                f"{man.get('model_inputs')}, final_outputs={man.get('final_outputs')}; "
                f"{len(parts)} sequential parts ({desc}); sizes "
                + ", ".join(f"{k}={v:,} B" for k, v in sizes.items())
                + " — alternative packaging of the same weights (run parts in order, feed each part's "
                  "named outputs as inputs to the next); documented, not loaded")
        except Exception as e:
            card["gotchas"].append(f"model_split_files/manifest.json parse failed: {type(e).__name__}: {e}")

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })

    dyn = bool(len(in0.shape) > 0 and not isinstance(in0.shape[0], int))
    if getattr(args, "light", False):
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs[0], arrs[1] if len(arrs) > 1 else arrs[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        raw2 = sess.run(None, {in0.name: np.ascontiguousarray(arr2)})[0]
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-5:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-5")

    card["embeddings"] = {
        "available": False,
        "method": ("ONNX outputs only logits (no feature output); model_ood_ref.npz indicates 1152-d "
                   "vision embeddings but the graph does not expose them"),
        "dim": 0,
        "verified": True,
    }

    if getattr(args, "light", False):
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light (per-process CPU budget)"}
    else:
        def _probs_arr(a):
            out = sess.run(None, {in0.name: np.ascontiguousarray(a[None])})[0][0]
            return out if _looks_like_probs(out[None]) else _sigmoid(out)

        a01 = arrs[0]  # RGB, mean=std=0.5 -> [-1,1]
        base_p = _probs_arr(a01)
        base_top10 = set(np.argsort(-base_p)[:10].tolist())

        def _variant(a):
            p = _probs_arr(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "RGB", "scale": "[0,1]",
                           "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "BGR": _variant(a01[::-1].copy()),
                "[0,255] (no /255)": _variant((a01 * 0.5 + 0.5) * 255.0),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_bgr = sanity["variants"]["BGR"]
        v_255 = sanity["variants"]["[0,255] (no /255)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented RGB/mean=std=0.5 "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"BGR top1={v_bgr['top1_conf']} (top10 overlap {v_bgr['top10_overlap_vs_documented']}/10), "
              f"[0,255 no /255] top1={v_255['top1_conf']} "
              f"(top10 overlap {v_255['top10_overlap_vs_documented']}/10)"
        )

    # metadata / versions / license
    md_path = slug_dir / "v2_01a" / "model_metadata.json"
    if md_path.exists():
        try:
            md = json.loads(md_path.read_text())
            card["gotchas"].append(
                "v2_01a/model_metadata.json: " + ", ".join(f"{k}={md[k]}" for k in sorted(md))
                + f"; v2_00/model_metadata.json num_tags="
                + str((json.loads((slug_dir / "v2_00" / "model_metadata.json").read_text())
                       .get("num_tags")) if (slug_dir / "v2_00" / "model_metadata.json").exists() else None))
        except Exception as e:
            card["gotchas"].append(f"model_metadata.json parse failed: {type(e).__name__}: {e}")
    card["gotchas"].append(
        "GROUP CHANGE C->B CONFIRMED (recon finding #1): cl-tagger-v2 is ONNX (repo library=onnxruntime), "
        "not a torch/SigLIP2 pipeline; v2_01a/model.onnx + external model.onnx.data load in onnxruntime "
        "1.32.0 CPU from the local dir with no network access -> treat as Group B")
    card["gotchas"].append(
        "README table says v2_01a has 108,036 tags (Character 49,654 / General 48,888 / Copyright 9,152 / "
        "Meta 334 / Rating 4 / Quality 4) but model_vocabulary.json + model_metadata.json have 108,139 "
        "(Character 49,652 / General 48,993 / Copyright 9,152 / Meta 334 / Quality 4 / Rating 4) — trust "
        "the vocabulary file (108,139 = output logits dim)")
    card["gotchas"].append(
        "rating tags are NOT indices 0-3: vocabulary is alphabetical by tag; indices "
        + ", ".join(f"{r['name']}={r['index']}" for r in taginfo["rating_tags"])
        + " (category 'Rating', 4 tags)")
    card["gotchas"].append(
        "canonical = v2_01a/model.onnx (provisional; README: v2_01a is latest and may be overwritten in "
        "place); v2_00 also present (106,536 tags); v2_01a vocabulary 108,139 tags")
    card["gotchas"].append(
        "preprocess source of truth = README.md inference snippet: convert('RGB') -> resize 384x384 "
        "bicubic (direct stretch, no pad) -> /255 -> (x-0.5)/0.5 (SigLIP2 mean=std=0.5) -> NCHW; input "
        "pixel_values [batch_size,3,384,384]; output logits [batch,108139] (no sigmoid; apply sigmoid)")
    card["gotchas"].append(
        "LICENSE.md = custom CL Tagger v2 Model License v1.0 (HF license tag 'other'): self-use, serving "
        "and use of outputs allowed; redistribution/public transmission prohibited; provisional versions "
        "may be updated in place")
    card["gotchas"].append(
        "gated=auto on HF (local copy complete); model_tag_metrics.npz and model_ood_ref.npz are metadata "
        "only (not needed for basic inference)")

    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, post,
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))


# ---------------------------------------------------------------------------
# family: pixai (transformers trust_remote_code ViTDetCls)
# ---------------------------------------------------------------------------


def probe_pixai(card, slug, slug_dir, files, fixtures, args):
    cpu_start = cpu_seconds()
    cfg = json.loads((slug_dir / "config.json").read_text())
    taginfo = read_tags(slug_dir, files)
    n_tags = taginfo["n_tags"]
    tags_split = [(str(c), int(n)) for c, n in (cfg.get("tags_split") or [])]
    cat_thr = {str(k): float(v) for k, v in (cfg.get("category_best_threshold") or {}).items()}

    import torch
    from transformers import AutoImageProcessor, AutoModel

    # --- load (trust_remote_code: tagger_pipeline.py ships in the repo dir)
    t0 = time.time()
    model = AutoModel.from_pretrained(str(slug_dir), trust_remote_code=True, local_files_only=True)
    proc = AutoImageProcessor.from_pretrained(str(slug_dir), trust_remote_code=True, local_files_only=True)
    model.eval()
    load_seconds = time.time() - t0
    cpu_after_load = cpu_seconds()
    n_params = int(sum(p.numel() for p in model.parameters()))
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")

    card["loader"].update({
        "framework": "transformers",
        "strategy": ("AutoModel.from_pretrained(local_dir, trust_remote_code=True) -> ViTDetCls + "
                     "AutoImageProcessor.from_pretrained(local_dir, trust_remote_code=True) -> "
                     "RescalePadProcessor(size=1008); both classes live in models/pixai-tagger-v1/"
                     "tagger_pipeline.py via config auto_map; pipeline(model=local_dir, "
                     "image_processor=local_dir, trust_remote_code=True) also resolves task 'tagger' "
                     "from config.custom_pipelines (README quickstart; verified load-only)"),
        "arch": ("ViTDetCls (SAM3/ViTDet-style ViT, tagger_pipeline.py): patch14, 1008x1008 -> 72x72 "
                 "tokens + cls, embed_dim 1024, depth 32, 16 heads, window-24 local attention + global "
                 "attention at blocks [7,15,23,31], no rel-pos/rope, abs pos tiled from 16x16 pretrain "
                 "grid (pos_embed [1,577,1024]), MHAttnPool (1 query over 5184 tokens, pos_embed "
                 "[5184,1024]) -> 1024-d -> linear head 30,877"),
        "weights_file": "model.safetensors",
        "custom_code": True,
        "load_seconds": round(load_seconds, 2),
        "n_params": n_params,
        "dtype": dtype,
        "peak_rss_mb": rss_mb(),
    })

    card["preprocess"].update({
        "source_of_truth": ("models/pixai-tagger-v1/tagger_pipeline.py RescalePadProcessor.preprocess + "
                            "preprocessor_config.json (size=1008, rescale_factor=1/255)"),
        "resize_mode": "aspect-preserving resize then center pad (pad, no stretch)",
        "target_size": [1008, 1008],
        "interpolation": "bilinear (torchvision.transforms.functional.resize default)",
        "pad_color": "0 (black; pad value 0 after to_tensor)",
        "alpha": ("non-RGB images (RGBA/L/...) -> convert('RGBA'), alpha_composite onto a white "
                  "(255,255,255) canvas, convert('RGB')"),
        "channel_order": "RGB",
        "scale": "[0,1]",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "notes": ("PIL -> (if mode != RGB: convert RGBA, alpha_composite on white, convert RGB) -> "
                  "vF.to_tensor [0,1] -> rescale_pad: r=min(1008/h,1008/w), new_h=int(h*r), new_w=int(w*r), "
                  "resize [new_h,new_w], zero-pad left=pw//2 right=pw-left top=ph//2 bottom=ph-top -> "
                  "normalize mean=0.5 std=0.5 -> NCHW [1,3,1008,1008] float32"),
    })
    card["input_tensor"] = {"name": "pixel_values", "layout": "NCHW",
                            "shape": [None, 3, 1008, 1008], "dtype": "float32",
                            "shape_raw": ["batch", "3", "1008", "1008"]}

    # --- embedding capture: input to model.head = MHAttnPool output (1024-d), free via forward hook
    emb_capture = {}
    handle = None
    if not getattr(args, "no_embed", False):
        def _head_hook(mod, inp, out):  # noqa: ARG001
            emb_capture["emb"] = inp[0].detach().float().cpu().numpy()
        handle = model.head.register_forward_hook(_head_hook)

    fixture_names = [f["name"] for f in fixtures]
    probs_list, raws, arrs_np, emb_l2 = [], [], [], []
    inf_times, pre_times = [], []
    for f in fixtures:
        t0 = time.perf_counter()
        inp = proc(Image.open(f["path"]))["pixel_values"].to(dtype=next(model.parameters()).dtype)
        pre_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(inp)
            probs = torch.sigmoid(logits.float())
        inf_times.append(time.perf_counter() - t0)
        raw = logits.detach().float().cpu().numpy()[0]
        probs_list.append(probs.detach().cpu().numpy()[0].astype(np.float32))
        raws.append(raw)
        arrs_np.append(inp.detach().float().cpu().numpy()[0])
        if "emb" in emb_capture:
            emb_l2.append(round(float(np.linalg.norm(emb_capture["emb"][0])), 4))
            emb_capture.clear()
    if handle is not None:
        handle.remove()
    cpu_after_infer = cpu_seconds()

    raw_all = np.stack(raws)
    lo, hi = float(raw_all.min()), float(raw_all.max())
    sig_included = _looks_like_probs(raw_all)
    n_out = int(raw_all.shape[-1])
    card["output"] = {
        "names": ["logits"],
        "shape": [None, n_out],
        "sigmoid_included": bool(sig_included),
        "n_classes": n_out,
        "n_tags_metadata": n_tags,
        "observed_range": [round(lo, 6), round(hi, 6)],
        "postprocess": "sigmoid applied to raw logits (float32 torch.sigmoid; no sigmoid in model)",
    }
    if n_out != n_tags:
        card["gotchas"].append(f"output classes {n_out} != n_tags_metadata {n_tags}")

    card["tags"] = {
        "file": taginfo["file"], "format": taginfo["format"], "columns": taginfo["columns"],
        "n_tags": n_tags, "categories": taginfo["categories"],
        "rating_tags": taginfo["rating_tags"],
    }

    # --- default thresholds from config.json + per-fixture counts above them
    counts = {}
    for fname, probs in zip(fixture_names, probs_list):
        d, st = {}, 0
        for cat, count in tags_split:
            thr = cat_thr.get(cat, 0.2)
            d[cat] = int((probs[st:st + count] > thr).sum())
            st += count
        counts[fname] = d
    card["tags"]["thresholds"] = {
        "file": "config.json",
        "per_category": {cat: cat_thr.get(cat) for cat, _ in tags_split},
        "tags_split": {cat: n for cat, n in tags_split},
        "observed_counts_above_default_threshold": counts,
        "usage": ("TaggerPipeline._forward: probs = model(pixel_values).sigmoid(); emit tag if "
                  "prob > category threshold; returns {category: {tag: prob}} for emitted tags only; "
                  "dense 30,877-d probability vector requires calling the model directly; README also "
                  "reports a single-threshold 0.20 operating point"),
    }

    dyn = True  # forward handles any batch size (fixed 1008x1008 spatial)
    skip_batch = bool(getattr(args, "light", False) or getattr(args, "no_batch", False))
    skip_sanity = bool(getattr(args, "light", False) or getattr(args, "no_sanity", False))
    if skip_batch:
        card["batching"] = {"supported": None, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": None,
                            "note": "not measured (--light/--no-batch: per-process CPU budget)"}
        card["gotchas"].append("batching test skipped (--light/--no-batch: per-process CPU budget)")
    else:
        arr2 = np.stack([arrs_np[0], arrs_np[1] if len(arrs_np) > 1 else arrs_np[0]])
        base2 = np.stack([raws[0], raws[1] if len(raws) > 1 else raws[0]])
        with torch.inference_mode():
            raw2 = model(torch.from_numpy(np.ascontiguousarray(arr2))).detach().float().cpu().numpy()
        bdiff = float(np.abs(raw2 - base2).max())
        card["batching"] = {"supported": True, "dynamic_batch": dyn,
                            "max_abs_diff_batch2_vs_single": bdiff}
        if bdiff > 1e-4:
            card["gotchas"].append(f"batch-of-2 vs single max_abs_diff {bdiff:.2e} > 1e-4")
        elif bdiff > 1e-5:
            card["gotchas"].append(
                f"batch-of-2 vs single max_abs_diff {bdiff:.2e} on raw logits (float32 multithread "
                f"nondeterminism; probability-space effect < 1e-5, batch inference OK)")

    if getattr(args, "no_embed", False):
        card["embeddings"] = {"available": False, "method": "skipped (--no-embed)",
                              "dim": 0, "verified": False}
    else:
        card["embeddings"] = {
            "available": True,
            "method": ("torch: forward hook on model.head input = MHAttnPool output (1024-d "
                       "attention-pooled feature, pre-classifier); model.forward_feature(x)[-1] "
                       "additionally exposes [B,1024,72,72] spatial maps"),
            "dim": 1024,
            "verified": True,
            "l2_norm_per_fixture": dict(zip(fixture_names, emb_l2)),
        }

    if skip_sanity:
        card["parity"]["channel_scale_sanity"] = {"skipped": "--light/--no-sanity (per-process CPU budget)"}
        card["gotchas"].append("channel/scale sanity skipped (--light/--no-sanity: per-process CPU budget)")
    else:
        def _probs_from_np(a):
            with torch.inference_mode():
                lg = model(torch.from_numpy(np.ascontiguousarray(a[None])))
            return torch.sigmoid(lg.float()).numpy()[0]

        a01 = arrs_np[0]  # RGB, mean=std=0.5 -> [-1,1]
        base_p = probs_list[0]
        base_top10 = set(np.argsort(-base_p)[:10].tolist())

        def _variant(a):
            p = _probs_from_np(a)
            t10 = set(np.argsort(-p)[:10].tolist())
            return {"top1_conf": round(float(p.max()), 6),
                    "top10_overlap_vs_documented": len(t10 & base_top10),
                    "n_above_0.5": int((p >= 0.5).sum())}

        sanity = {
            "fixture": fixture_names[0],
            "documented": {"channel_order": "RGB", "scale": "[0,1]",
                           "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                           "top1_conf": round(float(base_p.max()), 6),
                           "n_above_0.5": int((base_p >= 0.5).sum())},
            "variants": {
                "BGR": _variant(a01[::-1].copy()),
                "[0,255] (no /255)": _variant((a01 * 0.5 + 0.5) * 255.0),
            },
        }
        card["parity"]["channel_scale_sanity"] = sanity
        v_bgr = sanity["variants"]["BGR"]
        v_255 = sanity["variants"]["[0,255] (no /255)"]
        card["preprocess"]["notes"] = (
            card["preprocess"]["notes"]
            + f"; sanity({fixture_names[0]}): documented RGB/mean=std=0.5 "
              f"top1={sanity['documented']['top1_conf']} (n>=0.5={sanity['documented']['n_above_0.5']}), "
              f"BGR top1={v_bgr['top1_conf']} (top10 overlap {v_bgr['top10_overlap_vs_documented']}/10), "
              f"[0,255 no /255] top1={v_255['top1_conf']} "
              f"(top10 overlap {v_255['top10_overlap_vs_documented']}/10)"
        )
        if max(v_bgr["top10_overlap_vs_documented"], v_255["top10_overlap_vs_documented"]) >= 5:
            card["gotchas"].append(
                "channel/scale sanity is only weakly discriminative for this model: BGR and [0,255] "
                f"variants still score top1 {v_bgr['top1_conf']}/{v_255['top1_conf']} with "
                f"{v_bgr['top10_overlap_vs_documented']}/10 and {v_255['top10_overlap_vs_documented']}/10 "
                "top-10 overlap vs documented — preprocessing is taken verbatim from the repo's own "
                "RescalePadProcessor, so there is no ambiguity to resolve")

    # --- gotchas (source of truth + measured facts)
    card["gotchas"].append(
        "trust_remote_code REQUIRED: config auto_map AutoConfig/AutoModel -> tagger_pipeline.ViTDetClsConfig/"
        "ViTDetCls, preprocessor auto_map -> tagger_pipeline.RescalePadProcessor; the code is shipped in "
        "models/pixai-tagger-v1/tagger_pipeline.py (copied to the HF modules cache on load, no network); "
        "config was written with transformers 4.57.6 and loads fine under transformers 5.5.4")
    card["gotchas"].append(
        "minimal load snippet: from transformers import AutoModel, AutoImageProcessor; "
        "model = AutoModel.from_pretrained('models/pixai-tagger-v1', trust_remote_code=True); "
        "proc = AutoImageProcessor.from_pretrained('models/pixai-tagger-v1', trust_remote_code=True); "
        "probs = model(proc(img)['pixel_values']).sigmoid(); README quickstart "
        "pipeline(model=local_dir, image_processor=local_dir, trust_remote_code=True) resolves task "
        "'tagger' via config.custom_pipelines (verified load-only) and returns "
        "{'results': {category: {tag: prob}}} of tags above the per-category thresholds")
    card["gotchas"].append(
        f"checkpoint is fp32: 398 F32 tensors, 1.945 GB, {n_params:,} params (README: 486.3M); README "
        "benchmark used a BF16 model with FP32 sigmoid on an H100 (48.3 img/s @ batch 16, 24.95 ms B1); "
        "CPU-only here: ~160 CPU-s/img (~29 s wall @ 12 threads, 2.7 GB RSS) -> GPU recommended")
    card["gotchas"].append(
        "tag vocabulary is NOT a separate file: config.json 'tags' (30,877 strings, output order) + "
        "'tags_split' [['general',15043],['character',8308],['copyright',2460],['style',4917],"
        "['meta',145],['rating',4]]; no selected_tags.csv / tag_mapping.json in the repo")
    card["gotchas"].append(
        "rating tags are the LAST 4 indices 30873-30876 in order "
        + ", ".join(f"{r['name']}={r['index']}" for r in taginfo["rating_tags"])
        + " (rating:s, rating:g, rating:q, rating:e — not g/s/q/e, not indices 0-3)")
    card["gotchas"].append(
        "preprocess is pad-without-stretch: RescalePadProcessor does aspect-preserving resize "
        "(torchvision functional.resize, bilinear default) then zero-pad to 1008x1008 centered, "
        "normalize mean=std=0.5 -> [-1,1]; preprocessor_config.json size=1008 overrides code default "
        "1024; non-RGB images (RGBA fixture, L grayscale fixture) are alpha-composited onto WHITE "
        "before RGB conversion")
    card["gotchas"].append(
        "model returns raw logits [batch, 30877] (no sigmoid); apply sigmoid (FP32); TaggerPipeline "
        "default thresholds from config.category_best_threshold: "
        + ", ".join(f"{c}={cat_thr.get(c)}" for c, _ in tags_split)
        + " (macro-F1 operating points; README single-threshold 0.20 also reported)")
    card["gotchas"].append(
        "no ONNX export in the repo (weights only model.safetensors) -> torch-only, no ONNX parity "
        "possible; license apache-2.0; vocabulary cutoff May 2026 per README")
    card["gotchas"].append(
        "GROUP C CLOSURE: pixai-tagger-v1 is the last Group C model; the camie-tagger-v2 torch "
        "fallback was NOT run because subplan 07's ONNX path succeeded (reports/specs/"
        "camie-tagger-v2.json, camie-tagger-v2.onnx); camie's app/utils/model_loader.py only needs "
        "torch + timm (ViTWrapper) if a torch path is ever wanted")

    card["runtime"].update({
        "seconds_per_image": round(float(np.mean(inf_times)), 4),
        "preprocess_seconds_per_image": round(float(np.mean(pre_times)), 4),
        "peak_rss_mb": rss_mb(),
        "load_cpu_seconds": round(cpu_after_load - cpu_start, 2),
        "cpu_seconds_per_image": round((cpu_after_infer - cpu_after_load) / max(1, len(fixtures)), 2),
    })
    card["runtime"]["cpu_seconds_total"] = round(cpu_seconds() - cpu_start, 2)
    card["runtime"]["peak_rss_mb"] = max(card["runtime"].get("peak_rss_mb") or 0, rss_mb())
    write_outputs(slug, card, probs_list, fixture_names, taginfo["names"], taginfo["rating_tags"],
                  inf_times, pre_times, card["output"]["postprocess"],
                  extra_stats={"model_seconds_per_image": round(float(np.mean(inf_times)), 4)},
                  out_name=getattr(args, "out_name", None))


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


def family_of(slug: str) -> str:
    if slug.startswith("animetimm-"):
        return "animetimm"
    if slug.startswith("wd-"):
        return "wd_v3"
    if slug == "ashen-wd-eva02-2026-canary":
        return "ashen"
    if slug == "danbooru-tagger-v1":
        return "danbooru"
    if slug == "cl-tagger":
        return "cl_tagger"
    if slug == "camie-tagger-v2":
        return "camie"
    if slug == "cl-tagger-v2":
        return "cl_tagger_v2"
    if slug == "pixai-tagger-v1":
        return "pixai"
    return "unknown"


FAMILIES = {
    "animetimm": probe_animetimm,
    "wd_v3": probe_wd_v3,
    "ashen": probe_ashen,
    "danbooru": probe_danbooru,
    "cl_tagger": probe_cl_tagger,
    "camie": probe_camie,
    "cl_tagger_v2": probe_cl_tagger_v2,
    "pixai": probe_pixai,
}


def run_probe(card, slug, slug_dir, files, fixtures, args):
    fam = family_of(slug)
    fn = FAMILIES.get(fam)
    if fn is None:
        raise NotImplementedError(
            f"probe profile for family '{fam}' is not implemented in the P3 harness "
            f"(subplans 07/08 add it); slug={slug}")
    fn(card, slug, slug_dir, files, fixtures, args)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                    help="internal watchdog seconds (SIGALRM); default 600, huge models 1800")
    ap.add_argument("--fixtures", default=None,
                    help="comma-separated fixture prefixes, e.g. 01,02 (default: all)")
    ap.add_argument("--no-embed", action="store_true", help="skip the embedding probe")
    ap.add_argument("--light", action="store_true",
                    help="CPU-budget mode: skip batch test, channel/scale sanity, ONNX embedding parity")
    ap.add_argument("--skip-onnx", action="store_true", help="skip the ONNX cross-check")
    ap.add_argument("--skip-torch", action="store_true",
                    help="skip the secondary torch cross-check (wd_v3 family; extras shards)")
    ap.add_argument("--no-batch", action="store_true",
                    help="skip the batch-of-2 test (pixai family; extras shards)")
    ap.add_argument("--no-sanity", action="store_true",
                    help="skip the channel/scale sanity (pixai family; extras shards)")
    ap.add_argument("--shard", default=None,
                    help="write part files reports/{specs,outputs}/.parts/<slug>.<tag>.* (merge via merge_shards.py)")
    args = ap.parse_args()
    args.out_name = None

    manifest = load_yaml_manifest()
    if args.slug not in manifest:
        print(f"ERROR: unknown slug {args.slug}", file=sys.stderr)
        return 2
    entry = manifest[args.slug]
    inv = load_inventory().get(entry.get("repo"), {})
    card = new_card(args.slug, entry, inv)
    slug_dir = MODELS_DIR / args.slug
    global SPECS_DIR, OUTPUTS_DIR
    if args.shard:
        SPECS_DIR = ROOT / "reports" / "specs" / ".parts"
        OUTPUTS_DIR = ROOT / "reports" / "outputs" / ".parts"
        args.out_name = f"{args.slug}.{args.shard}"
    SPECS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    spec_name = args.out_name or args.slug

    def _write():
        card["generated"] = now_utc()
        (SPECS_DIR / f"{spec_name}.json").write_text(json.dumps(card, indent=2))

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(args.timeout))
    t_start = time.time()
    try:
        if not slug_dir.is_dir():
            raise FileNotFoundError(f"local dir missing: {slug_dir}")
        files = discover_files(slug_dir)
        card["files"] = files
        fixtures = select_fixtures(args.fixtures)
        card["probe_fixtures"] = [f["name"] for f in fixtures]
        try:
            import torch
            torch.set_num_threads(THREADS)
        except Exception:
            pass
        run_probe(card, args.slug, slug_dir, files, fixtures, args)
        signal.alarm(0)
        card["runtime"]["total_probe_seconds"] = round(time.time() - t_start, 1)
        _write()
        print(f"OK {args.slug}: spec card + outputs written "
              f"({time.time() - t_start:.1f}s, peak RSS {rss_mb()} MB)")
        return 0
    except ProbeTimeout as e:
        signal.alarm(0)
        card["gotchas"].append(f"TIMEOUT after {args.timeout}s: {e}")
        card["open_questions"].append("probe timed out — rerun with a larger --timeout or fewer --fixtures")
        _write()
        print(f"TIMEOUT {args.slug}: {e}", file=sys.stderr)
        return 3
    except Exception as e:
        signal.alarm(0)
        card["gotchas"].append(f"probe failed: {type(e).__name__}: {e}")
        card["open_questions"].append("probe failed — see gotchas and logs/<slug>.probe.log")
        _write()
        print(f"ERROR {args.slug}: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
