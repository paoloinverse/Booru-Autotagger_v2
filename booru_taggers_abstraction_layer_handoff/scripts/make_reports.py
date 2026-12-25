#!/usr/bin/env python3
"""make_reports.py — generate the documentation deliverables from measured spec cards.

Single source of truth:
  models.yaml                  manifest (repo, gated, size, primary weights)
  reports/specs/<slug>.json    measured spec card (tagger_spec/v1)
  reports/outputs/<slug>.json  observed top-50 per fixture (+ stats)

Generates (deterministic, no timestamps — re-running reproduces them byte-for-byte):
  docs/model_matrix.md
  docs/model_cards/<slug>.md   (17 cards)
  docs/abstraction_layer_findings.md

Never hand-edit the generated docs; fix the spec cards / manifest and re-run:

    python scripts/make_reports.py            # write docs
    python scripts/make_reports.py --check    # verify docs on disk are up to date
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models.yaml"
SPECS_DIR = ROOT / "reports" / "specs"
OUTPUTS_DIR = ROOT / "reports" / "outputs"
DOCS_DIR = ROOT / "docs"
CARDS_DIR = DOCS_DIR / "model_cards"

# Final grouping after subplans 05-08 (measurement-driven; see docs/abstraction_layer_findings.md):
#   A = timm-compatible families (6 animetimm + 5 WD v3 + ashen canary)
#   B = ONNX-only inference path (danbooru-tagger-v1, cl-tagger, camie-tagger-v2, cl-tagger-v2 [C->B])
#   C = custom transformers trust_remote_code pipeline (pixai-tagger-v1)
FINAL_GROUPS = {
    "A": [
        "animetimm-caformer-b36",
        "animetimm-convnextv2-huge",
        "animetimm-eva02-large-448",
        "animetimm-eva-giant-560",
        "animetimm-swinv2-base-256",
        "animetimm-vit-giantopt-siglip-384",
        "wd-eva02-large-v3",
        "wd-vit-large-v3",
        "wd-swinv2-v3",
        "wd-convnext-v3",
        "wd-vit-v3",
        "ashen-wd-eva02-2026-canary",
    ],
    "B": [
        "danbooru-tagger-v1",
        "cl-tagger",
        "camie-tagger-v2",
        "cl-tagger-v2",
    ],
    "C": [
        "pixai-tagger-v1",
    ],
}
FINAL_GROUP = {slug: g for g, slugs in FINAL_GROUPS.items() for slug in slugs}

PIP_BY_FAMILY = {
    "animetimm": ["torch", "timm", "safetensors", "pillow", "numpy", "pandas"],
    "ashen": ["torch", "timm", "safetensors", "pillow", "numpy", "pandas"],
    "wd_v3": ["onnxruntime", "numpy", "pillow", "pandas"],
    "danbooru": ["onnxruntime", "numpy", "pillow", "pandas"],
    "cl_tagger": ["onnxruntime", "numpy", "pillow"],
    "camie": ["onnxruntime", "numpy", "pillow"],
    "cl_tagger_v2": ["onnxruntime", "numpy", "pillow"],
    "pixai": ["torch", "transformers", "torchvision", "safetensors", "pillow", "numpy"],
}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_manifest() -> list[dict]:
    import yaml

    data = yaml.safe_load(MANIFEST.read_text())
    return data["models"]


def load_cards() -> dict[str, dict]:
    cards = {}
    for p in sorted(SPECS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        cards[d["slug"]] = d
    return cards


def load_outputs(slug: str):
    p = OUTPUTS_DIR / f"{slug}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def family_of(card: dict) -> str:
    slug = card["slug"]
    fw = card["loader"]["framework"]
    if fw == "timm":
        return "animetimm" if slug.startswith("animetimm-") else "ashen"
    if fw == "onnxruntime":
        if slug.startswith("wd-"):
            return "wd_v3"
        if slug == "danbooru-tagger-v1":
            return "danbooru"
        if slug == "cl-tagger":
            return "cl_tagger"
        if slug == "camie-tagger-v2":
            return "camie"
        if slug == "cl-tagger-v2":
            return "cl_tagger_v2"
    if fw == "transformers":
        return "pixai"
    raise ValueError(f"unknown family for {slug} (framework={fw})")


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------


def fmt_int(n) -> str:
    if n is None:
        return "—"
    return f"{int(n):,}"


def fmt_sci(x) -> str:
    if x is None:
        return "—"
    return f"{float(x):.1e}"


def fmt_target(size) -> str:
    if not size:
        return "—"
    return f"{int(size[0])}×{int(size[1])}"


def fmt_shape(shape, layout=None) -> str:
    if not shape:
        return "?"
    out = []
    for i, d in enumerate(shape):
        if d is not None:
            out.append(str(int(d)))
        elif i == 0:
            out.append("B")
        elif layout == "NCHW" and i == 2:
            out.append("H")
        elif layout == "NCHW" and i == 3:
            out.append("W")
        elif layout == "NHWC" and i == 1:
            out.append("H")
        elif layout == "NHWC" and i == 2:
            out.append("W")
        else:
            out.append("?")
    return "[" + ",".join(out) + "]"


def short_arch(arch) -> str:
    a = str(arch or "")
    if not a:
        return "—"
    if a.startswith("ImageTagger"):
        return a.split(" backbone")[0]
    if a.startswith("SigLIP2"):
        return a.split(" vision encoder")[0]
    if " (" in a:
        return a.split(" (")[0]
    return a


def short_resize(mode) -> str:
    m = str(mode or "").lower()
    if "letterbox" in m and "pad" in m:
        return "letterbox+pad"
    if "pad_to_square" in m:
        return "pad-square"
    if "letterbox" in m:
        return "letterbox"
    if "pad" in m:
        return "resize+pad"
    if "stretch" in m:
        return "stretch"
    return str(mode or "—")


def norm_label(mean, std) -> str:
    m = [round(float(x), 3) for x in (mean or [])]
    s = [round(float(x), 3) for x in (std or [])]
    if not m and not s:
        return "none"
    if m == [0.485, 0.456, 0.406] and s == [0.229, 0.224, 0.225]:
        return "ImageNet"
    if m == [0.481, 0.458, 0.408] and s == [0.269, 0.261, 0.276]:
        return "CLIP"
    if m == [0.5, 0.5, 0.5] and s == [0.5, 0.5, 0.5]:
        return "±0.5"
    return f"mean={m} std={s}"


def gated_cell(entry: dict) -> str:
    g = entry.get("gated")
    if not g:
        return "no"
    return f"yes ({g})" if isinstance(g, str) else "yes"


def embeddings_short(card: dict) -> str:
    e = card.get("embeddings") or {}
    if not e.get("available"):
        return "—"
    dim = e.get("dim") or 0
    method = str(e.get("method") or "")
    if method.startswith("torch weights"):
        return f"{dim} (torch only)"
    return str(dim)


def ratings_short(card: dict) -> str:
    rts = card["tags"].get("rating_tags") or []
    if not rts:
        return "none"
    idxs = [int(r["index"]) for r in rts]
    names = [str(r["name"]) for r in rts]
    contiguous = idxs == list(range(idxs[0], idxs[0] + len(idxs)))
    if contiguous:
        return f"idx {idxs[0]}–{idxs[-1]} ({', '.join(names)})"
    return "scattered: " + ", ".join(f"{n}={i}" for n, i in zip(names, idxs))


def threshold_short(th: dict | None) -> str:
    if not th:
        return "none"
    if th.get("file") == "thresholds.csv":
        return "thresholds.csv + per-tag best_threshold"
    if th.get("file") == "config.json":
        return "per-category thresholds (config.json)"
    if th.get("file") == "full_validation_results.json":
        return "0.4918 macro / 0.6143 micro"
    if th.get("file") == "v2_01a/model_tag_metrics.npz":
        return "per-tag best_thr 0.12–0.72 + calibration table"
    if th.get("macro_f1_optimal") is not None:
        return f"{th['macro_f1_optimal']} macro-F1 / {th.get('micro_f1_optimal')} micro-F1"
    if str(th.get("source", "")).lower().startswith("none"):
        return "none (0.5 default)"
    if th.get("recommended_single_threshold") is not None:
        return f"recommended single thr {th['recommended_single_threshold']}"
    return "see card"


def parity_short(card: dict) -> str:
    p = card.get("parity") or {}
    if "onnx_vs_torch" in p:
        q = p["onnx_vs_torch"]
        diff = q.get("max_abs_diff")
        if diff is None:
            diff = q.get("logits_max_abs_diff")
        s = f"torch↔ONNX max|Δ| {fmt_sci(diff)}"
        if q.get("top10_overlap_min") is not None:
            s += f", top-10 {q['top10_overlap_min']}/10"
        if q.get("pass") is not None:
            s += ", pass" if q["pass"] else ", FAIL"
        return s
    if "onnx_variants" in p:
        q = p["onnx_variants"]
        return f"model_prob↔model max|Δ| {fmt_sci(q.get('max_abs_diff'))}, top-10 {q.get('top10_overlap_min')}/10"
    if card["loader"].get("framework") == "onnxruntime":
        return "n/a (ONNX only)"
    weights = card["files"].get("weights") or []
    has_onnx = any(w.endswith(".onnx") for w in weights)
    has_torch = any(w.endswith((".safetensors", ".pt", ".bin")) for w in weights)
    if has_onnx and not has_torch:
        return "n/a (ONNX only)"
    if has_torch and not has_onnx:
        return "n/a (no ONNX)"
    return "n/a"


def notes_short(card: dict, group: str) -> str:
    slug = card["slug"]
    notes = []
    guide = card.get("group_guide")
    if guide and guide != group:
        notes.append(f"guide {guide} → final {group} (ONNX + external data)")
    if slug.startswith("animetimm-"):
        has_onnx = "onnx_vs_torch" in (card.get("parity") or {})
        notes.append("thresholds.csv + best_threshold; categories.json/meta/metrics.json; "
                     + ("ONNX alt (embedding+prediction)" if has_onnx else "no ONNX"))
    elif slug.startswith("wd-"):
        notes.append("ONNX sigmoid incl.; torch parity + embeddings via safetensors; sw_jax_cv_config.json; model.msgpack dup")
    elif slug == "ashen-wd-eva02-2026-canary":
        notes.append("torch-only; export.json; WD-style BGR")
    elif slug == "danbooru-tagger-v1":
        notes.append("2 ONNX variants (model_prob vs model); weights.fp16.pt; 24k general only")
    elif slug == "cl-tagger":
        notes.append("3 versions (42,163/43,638/51,213); preprocess undocumented (BGR empirical)")
    elif slug == "camie-tagger-v2":
        notes.append("alpha dropped; refined_predictions main of 3 outputs")
    elif slug == "cl-tagger-v2":
        notes.append("external data model.onnx.data; README 108,036 vs vocab 108,139; metrics/ood npz")
    elif slug == "pixai-tagger-v1":
        notes.append("trust_remote_code; vocab in config.json; pad-without-stretch; 486.3M fp32")
    notes.append("ratings: " + ratings_short(card))
    th = card["tags"].get("thresholds")
    if th:
        notes.append("thr: " + threshold_short(th))
    return "; ".join(notes)


def threshold_bullets(th: dict) -> list[str]:
    out = []
    if th.get("file"):
        out.append(f"file `{th['file']}`")
    if th.get("source"):
        out.append(f"source: {th['source']}")
    if th.get("columns"):
        out.append("columns: " + ", ".join(f"`{c}`" for c in th["columns"]))
    if th.get("per_category"):
        out.append("per-category: " + ", ".join(f"{k}={v}" for k, v in th["per_category"].items()))
    if th.get("category_thresholds"):
        out.append("category thresholds: " + ", ".join(
            f"{r['name']}={r['threshold']}" for r in th["category_thresholds"]))
    if th.get("profiles"):
        out.append("profiles: " + ", ".join(f"{k}={v}" for k, v in th["profiles"].items()))
    if th.get("metadata_recommendation"):
        out.append(f"metadata recommendation: {th['metadata_recommendation']}")
    if th.get("per_tag_threshold_column"):
        s = f"per-tag column `{th['per_tag_threshold_column']}`"
        rng = th.get("per_tag_threshold_range")
        if rng:
            s += f" (range {rng[0]}..{rng[1]})"
        out.append(s)
    elif th.get("per_tag_threshold_range"):
        rng = th["per_tag_threshold_range"]
        out.append(f"per-tag threshold range: {rng[0]}..{rng[1]}")
    if th.get("per_tag_threshold_mean") is not None:
        out.append(f"per-tag threshold mean: {th['per_tag_threshold_mean']}")
    if th.get("per_tag_best_f1_max") is not None:
        out.append(f"per-tag best_f1 max: {th['per_tag_best_f1_max']}")
    if th.get("recommended_single_threshold") is not None:
        out.append(f"recommended single threshold: {th['recommended_single_threshold']}")
    if th.get("macro_f1_optimal") is not None:
        out.append(f"macro-F1 optimal: {th['macro_f1_optimal']}")
    if th.get("micro_f1_optimal") is not None:
        out.append(f"micro-F1 optimal: {th['micro_f1_optimal']}")
    if th.get("calibration_table"):
        ct = th["calibration_table"]
        out.append(f"calibration table: shape {ct.get('shape')}, dtype {ct.get('dtype')}")
    if th.get("keys"):
        out.append("npz keys: " + ", ".join(f"`{k}`" for k in th["keys"]))
    if th.get("tags_split"):
        out.append("tags_split: " + ", ".join(f"{k}={v}" for k, v in th["tags_split"].items()))
    if th.get("observed_counts_above_default_threshold"):
        out.append("per-fixture counts above default thresholds: see `reports/specs/<slug>.json`")
    if th.get("usage"):
        out.append(f"usage: {th['usage']}")
    if not out:
        out.append(json.dumps(th, ensure_ascii=False))
    return out


def parity_lines(card: dict) -> list[str]:
    p = card.get("parity") or {}
    out = []
    cs = p.get("channel_scale_sanity")
    if cs:
        if cs.get("skipped"):
            out.append(f"channel/scale sanity: skipped ({cs['skipped']})")
        else:
            doc = cs.get("documented") or {}
            vs = cs.get("variants") or {}
            s = (f"channel/scale sanity ({cs.get('fixture')}): documented "
                 f"{doc.get('channel_order')}/{doc.get('scale')} top1={doc.get('top1_conf')}")
            parts = []
            for name, v in vs.items():
                piece = f"{name} top1={v.get('top1_conf')}"
                if v.get("top10_overlap_vs_documented") is not None:
                    piece += f" (top10 {v['top10_overlap_vs_documented']}/10)"
                parts.append(piece)
            if parts:
                s += "; variants: " + "; ".join(parts)
            out.append(s)
    ot = p.get("onnx_vs_torch")
    if ot:
        diff = ot.get("max_abs_diff")
        if diff is None:
            diff = ot.get("logits_max_abs_diff")
        s = (f"torch↔ONNX parity (`{ot.get('torch_file')}` vs `{ot.get('onnx_file')}`): "
             f"max|Δ|={diff}")
        if ot.get("top10_overlap_min") is not None:
            s += f", top-10 overlap min {ot['top10_overlap_min']}/10"
        if ot.get("pass") is not None:
            s += f", pass={ot['pass']}"
        if ot.get("embedding_max_abs_diff") is not None:
            s += f", embedding max|Δ|={ot['embedding_max_abs_diff']}"
        if ot.get("prediction_vs_sigmoid_logits_max_abs_diff") is not None:
            s += f", prediction vs sigmoid(logits) max|Δ|={ot['prediction_vs_sigmoid_logits_max_abs_diff']}"
        out.append(s)
    ov = p.get("onnx_variants")
    if ov:
        out.append(
            f"ONNX variants (`{ov.get('canonical_file')}` vs `{ov.get('alt_file')}`): "
            f"max|Δ|={ov.get('max_abs_diff')}, top-10 overlap min {ov.get('top10_overlap_min')}/10, "
            f"pass={ov.get('pass')}")
    return out


# ---------------------------------------------------------------------------
# minimal run snippets (one per family; run from the repository root)
# ---------------------------------------------------------------------------

SNIPPET_ANIMETIMM = '''# run from the repository root
import json
import sys
from pathlib import Path

import pandas as pd
import timm
import torch
from safetensors.torch import load_file

sys.path.insert(0, "scripts")
import preprocess_lib as P  # PIL/numpy re-implementation of preprocess.json (no dghs-imgutils)

slug = "__SLUG__"
d = Path("models") / slug
cfg = json.loads((d / "config.json").read_text())
tags = pd.read_csv(d / "selected_tags.csv")
model = timm.create_model(
    cfg.get("architecture") or cfg.get("model_name") or cfg["pretrained_cfg"]["architecture"],
    pretrained=False,
    num_classes=len(tags),
    **cfg.get("model_args", {}),
)
model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
model.eval()

pp = P.parse_preprocess_json(json.loads((d / "preprocess.json").read_text()), key="test")
x = pp(P.load_rgb("fixtures/images/01_portrait.png"))[None]  # NCHW float32
with torch.inference_mode():
    logits = model(torch.from_numpy(x))[0]
probs = torch.sigmoid(logits).numpy()  # raw logits -> sigmoid

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_ASHEN = '''# run from the repository root
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from safetensors.torch import load_file

sys.path.insert(0, "scripts")
import preprocess_lib as P

slug = "__SLUG__"
d = Path("models") / slug
cfg = json.loads((d / "config.json").read_text())
tags = pd.read_csv(d / "selected_tags.csv")
model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=len(tags), **cfg.get("model_args", {}))
model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
model.eval()

# WD v3-style: white pad square -> bicubic 448 -> BGR [0,255] -> /255 -> (x-mean)/std -> NCHW
arr = P.wd_v3_preprocess(P.load_rgb("fixtures/images/01_portrait.png"), size=448, channel_order="BGR", scale="[0,255]")
mean = np.asarray(cfg["pretrained_cfg"]["mean"], dtype=np.float32).reshape(-1, 1, 1)
std = np.asarray(cfg["pretrained_cfg"]["std"], dtype=np.float32).reshape(-1, 1, 1)
x = ((P.to_nchw(arr).astype(np.float32) / 255.0 - mean) / std)[None]
with torch.inference_mode():
    logits = model(torch.from_numpy(x))[0]
probs = torch.sigmoid(logits).numpy()

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_WD = '''# run from the repository root
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, "scripts")
import preprocess_lib as P

slug = "__SLUG__"
d = f"models/{slug}"
sess = ort.InferenceSession(f"{d}/model.onnx", providers=["CPUExecutionProvider"])
tags = pd.read_csv(f"{d}/selected_tags.csv")

# white pad square -> bicubic 448 -> BGR float32 [0,255] -> NHWC
x = P.wd_v3_preprocess(P.load_rgb("fixtures/images/01_portrait.png"), size=448, channel_order="BGR", scale="[0,255]")
probs = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x[None])})[0][0]  # sigmoid included

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_DANBOORU = '''# run from the repository root
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image


def preprocess(path, side=448):
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    if w != h:
        m = max(w, h)
        canvas = Image.new("RGB", (m, m), (255, 255, 255))
        canvas.paste(img, ((m - w) // 2, (m - h) // 2))
        img = canvas
    img = img.resize((side, side), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.5          # [-1, 1]
    a = a[:, :, ::-1]            # RGB -> BGR
    return np.ascontiguousarray(a.transpose(2, 0, 1))  # NCHW


slug = "__SLUG__"
d = f"models/{slug}"
sess = ort.InferenceSession(f"{d}/onnx/model_prob.onnx", providers=["CPUExecutionProvider"])
tags = pd.read_csv(f"{d}/selected_tags.csv")
x = preprocess("fixtures/images/01_portrait.png")[None]
probs = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # model_prob.onnx includes sigmoid

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_CL_TAGGER = '''# run from the repository root
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def preprocess(path, side=448):
    # empirically validated BGR/[0,1] mean=std=0.5 (README documents no preprocessing)
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    if w != h:
        m = max(w, h)
        canvas = Image.new("RGB", (m, m), (255, 255, 255))
        canvas.paste(img, ((m - w) // 2, (m - h) // 2))
        img = canvas
    img = img.resize((side, side), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = a[:, :, ::-1]            # RGB -> BGR
    a = (a - 0.5) / 0.5          # mean=std=0.5
    return np.ascontiguousarray(a.transpose(2, 0, 1))  # NCHW


slug = "__SLUG__"
d = Path("models") / slug
sess = ort.InferenceSession(str(d / "cl_tagger_1_02/model.onnx"), providers=["CPUExecutionProvider"])
tm = json.loads((d / "cl_tagger_1_02/tag_mapping.json").read_text())
names = [tm[str(i)]["tag"] for i in range(len(tm))]
x = preprocess("fixtures/images/01_portrait.png")[None]
logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # raw logits
probs = 1.0 / (1.0 + np.exp(-logits))

top = probs.argsort()[::-1][:10]
print([(names[i], round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_CAMIE = '''# run from the repository root
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

slug = "__SLUG__"
d = Path("models") / slug
sess = ort.InferenceSession(str(d / "camie-tagger-v2.onnx"), providers=["CPUExecutionProvider"])
meta = json.loads((d / "camie-tagger-v2-metadata.json").read_text())
di = meta["dataset_info"]
n = int(di["total_tags"])
names = [di["tag_mapping"]["idx_to_tag"][str(i)] for i in range(n)]

img = Image.open("fixtures/images/01_portrait.png").convert("RGB")  # repo: alpha DROPPED
w, h = img.size
if w >= h:
    nw, nh = 512, int(512 * h / w)
else:
    nw, nh = int(512 * w / h), 512
img = img.resize((nw, nh), Image.Resampling.LANCZOS)
canvas = Image.new("RGB", (512, 512), (124, 116, 104))
canvas.paste(img, ((512 - nw) // 2, (512 - nh) // 2))
a = np.asarray(canvas, dtype=np.float32) / 255.0
a = (a - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
x = np.ascontiguousarray(a.transpose(2, 0, 1))[None]

outs = sess.run(None, {sess.get_inputs()[0].name: x})
logits = outs[1][0]  # outputs[1] = refined_predictions (main); outputs[0] = initial_predictions
probs = 1.0 / (1.0 + np.exp(-logits))

top = probs.argsort()[::-1][:10]
print([(names[i], round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_CL_TAGGER_V2 = '''# run from the repository root
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

slug = "__SLUG__"
d = Path("models") / slug
# model.onnx.data must stay next to model.onnx (external initializers)
sess = ort.InferenceSession(str(d / "v2_01a/model.onnx"), providers=["CPUExecutionProvider"])
vocab = json.loads((d / "v2_01a/model_vocabulary.json").read_text())
n = int(vocab.get("num_tags") or len(vocab["idx_to_tag"]))
names = [vocab["idx_to_tag"][str(i)] for i in range(n)]

img = Image.open("fixtures/images/01_portrait.png").convert("RGB")
img = img.resize((384, 384), Image.BICUBIC)  # direct stretch, no pad
x = np.asarray(img, dtype=np.float32) / 255.0
x = (x - 0.5) / 0.5  # SigLIP2 mean=std=0.5
x = np.ascontiguousarray(x.transpose(2, 0, 1))[None]
logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # raw logits
probs = 1.0 / (1.0 + np.exp(-logits))

top = probs.argsort()[::-1][:10]
print([(names[i], round(float(probs[i]), 6)) for i in top])
'''

SNIPPET_PIXAI = '''# run from the repository root
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

slug = "__SLUG__"
d = Path("models") / slug
model = AutoModel.from_pretrained(str(d), trust_remote_code=True, local_files_only=True).eval()
proc = AutoImageProcessor.from_pretrained(str(d), trust_remote_code=True, local_files_only=True)
names = json.loads((d / "config.json").read_text())["tags"]

inp = proc(Image.open("fixtures/images/01_portrait.png"))["pixel_values"]  # RescalePadProcessor, 1008x1008
with torch.inference_mode():
    logits = model(inp)
probs = torch.sigmoid(logits.float())[0].numpy()  # raw logits -> FP32 sigmoid

top = probs.argsort()[::-1][:10]
print([(names[i], round(float(probs[i]), 6)) for i in top])
'''

SNIPPETS = {
    "animetimm": SNIPPET_ANIMETIMM,
    "ashen": SNIPPET_ASHEN,
    "wd_v3": SNIPPET_WD,
    "danbooru": SNIPPET_DANBOORU,
    "cl_tagger": SNIPPET_CL_TAGGER,
    "camie": SNIPPET_CAMIE,
    "cl_tagger_v2": SNIPPET_CL_TAGGER_V2,
    "pixai": SNIPPET_PIXAI,
}


def make_snippet(slug: str, card: dict) -> str:
    return SNIPPETS[family_of(card)].replace("__SLUG__", slug)


# ---------------------------------------------------------------------------
# docs/model_matrix.md
# ---------------------------------------------------------------------------

MATRIX_COLUMNS = [
    "slug",
    "repo",
    "final group",
    "license",
    "gated",
    "size GB",
    "weights file",
    "loader (framework + arch)",
    "preprocess (mode/size/channel/scale)",
    "input layout",
    "output (sigmoid? n_classes)",
    "tag metadata (file/n)",
    "embeddings dim",
    "CPU s/img",
    "ONNX/torch parity",
    "notes",
]


def matrix_row(entry: dict, card: dict) -> list[str]:
    slug = card["slug"]
    group = FINAL_GROUP[slug]
    guide = card.get("group_guide")
    group_cell = f"**{group}**"
    if guide and guide != group:
        group_cell += f" (guide: {guide})"
    pp = card["preprocess"]
    prep_cell = " · ".join([
        short_resize(pp.get("resize_mode")),
        fmt_target(pp.get("target_size")),
        str(pp.get("channel_order") or "—"),
        str(pp.get("scale") or "—"),
        norm_label(pp.get("mean"), pp.get("std")),
    ])
    it = card["input_tensor"]
    layout_cell = f"{it.get('layout')} {fmt_shape(it.get('shape'), it.get('layout'))}"
    out = card["output"]
    if out.get("sigmoid_included"):
        out_cell = f"probs (sigmoid incl.) · {fmt_int(out.get('n_classes'))}"
    else:
        out_cell = f"logits → sigmoid · {fmt_int(out.get('n_classes'))}"
    tg = card["tags"]
    tag_cell = f"`{tg.get('file')}` / {fmt_int(tg.get('n_tags'))}"
    loader = card["loader"]
    loader_cell = f"{loader.get('framework')} / {short_arch(loader.get('arch'))}"
    cpu = card["runtime"].get("cpu_seconds_per_image")
    return [
        f"[{slug}](model_cards/{slug}.md)",
        f"[{card['repo']}](https://huggingface.co/{card['repo']})",
        group_cell,
        str(card.get("license") or "—"),
        gated_cell(entry),
        f"{float(card.get('size_gb') or 0):.2f}",
        f"`{loader.get('weights_file')}`",
        loader_cell,
        prep_cell,
        layout_cell,
        out_cell,
        tag_cell,
        embeddings_short(card),
        f"{float(cpu):.2f}" if cpu is not None else "—",
        parity_short(card),
        notes_short(card, group),
    ]


def render_matrix(manifest: list[dict], cards: dict[str, dict]) -> str:
    lines = []
    lines.append("# Model matrix — 17 booru taggers")
    lines.append("")
    lines.append("Generated by `scripts/make_reports.py` from `models.yaml` + `reports/specs/*.json` "
                 "(+ `reports/outputs/*.json` for the observed top-10 in the model cards). "
                 "**Do not edit by hand** — fix the spec cards and re-run the script.")
    lines.append("")
    lines.append(f"- Final grouping: **A = {len(FINAL_GROUPS['A'])}** (6 animetimm + 5 WD v3 + ashen canary) · "
                 f"**B = {len(FINAL_GROUPS['B'])}** (danbooru-tagger-v1, cl-tagger, camie-tagger-v2, cl-tagger-v2) · "
                 f"**C = {len(FINAL_GROUPS['C'])}** (pixai-tagger-v1).")
    lines.append("- Measurements: CPU-only sandbox, 12 threads (`torch.set_num_threads(12)`); "
                 "CPU s/img = process rusage (user+sys) per image. Full table: `reports/cpu_profile.json`; "
                 "environment: `docs/environment.md`.")
    lines.append("- `RLIMIT_CPU=600 s` per process (hard, not raisable): models costing > ~90 CPU-s/img were "
                 "probed in shards (`scripts/probe_model.py --shard` + `scripts/merge_shards.py`).")
    lines.append("- Per-model requirements, run snippets, preprocessing specs, observed top-10 per fixture, "
                 "gotchas: `docs/model_cards/<slug>.md`. Design implications: `docs/abstraction_layer_findings.md`.")
    lines.append("")
    lines.append("| " + " | ".join(MATRIX_COLUMNS) + " |")
    lines.append("|" + "|".join(["---"] * len(MATRIX_COLUMNS)) + "|")
    for entry in manifest:
        card = cards[entry["slug"]]
        lines.append("| " + " | ".join(matrix_row(entry, card)) + " |")
    lines.append("")
    lines.append("## Column notes")
    lines.append("")
    lines.append("- `size GB`: total repo size (`models.yaml` total_bytes / 1e9).")
    lines.append("- `preprocess`: resize mode · target size · channel order · scale · normalization "
                 "(`ImageNet` = mean 0.485/0.456/0.406, std 0.229/0.224/0.225; "
                 "`CLIP` = mean 0.481/0.458/0.408, std 0.269/0.261/0.276; `±0.5` = mean=std=0.5; `none` = no normalization).")
    lines.append("- `output`: `probs (sigmoid incl.)` = the model/graph already applies sigmoid; "
                 "`logits → sigmoid` = raw logits, apply sigmoid yourself.")
    lines.append("- `embeddings dim`: `(torch only)` = the ONNX graph does not expose features; the dim comes from "
                 "loading the torch weights (`embeddings` block in the spec card).")
    lines.append("- `CPU s/img`: `runtime.cpu_seconds_per_image` (process rusage, 12 threads, CPU-only sandbox).")
    lines.append("- `ONNX/torch parity`: `max|Δ|` over the 6 fixtures (logits or probabilities as noted in the card); "
                 "`top-10` = minimum top-10 overlap across fixtures.")
    lines.append("- `notes`: final-group changes vs the guide, rating-tag indices, thresholds source, "
                 "and family-specific caveats.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# docs/model_cards/<slug>.md
# ---------------------------------------------------------------------------


def render_card(slug: str, entry: dict, card: dict, out_doc: dict | None) -> str:
    fam = family_of(card)
    group = FINAL_GROUP[slug]
    guide = card.get("group_guide")
    lines = []
    lines.append(f"# {slug}")
    lines.append("")
    lines.append(f"Repo: [`{card['repo']}`](https://huggingface.co/{card['repo']}) · "
                 f"final group **{group}**"
                 + (f" (guide: {guide})" if guide and guide != group else "")
                 + f" · license `{card.get('license')}` · gated: {gated_cell(entry)} · "
                 f"size {float(card.get('size_gb') or 0):.2f} GB")
    lines.append("")
    lines.append(f"Local dir: `{card.get('local_dir')}` · revision `{card.get('revision')}` · "
                 f"spec card `reports/specs/{slug}.json` · outputs `reports/outputs/{slug}.json` + `.npy`")
    lines.append("")
    lines.append("> Generated by `scripts/make_reports.py` from the measured spec card — do not edit by hand.")
    lines.append("")

    # --- requirements
    lines.append("## Requirements")
    lines.append("")
    lines.append("### Files")
    lines.append("")
    lines.append("| kind | files |")
    lines.append("|---|---|")
    for kind in ("weights", "config", "preprocess", "tags", "readme", "code", "extra"):
        val = card["files"].get(kind)
        if kind == "readme":
            cell = f"`{val}`" if val else "—"
        elif kind == "extra":
            if not val:
                cell = "—"
            elif len(val) <= 8:
                cell = ", ".join(f"`{v}`" for v in val)
            else:
                cell = ", ".join(f"`{v}`" for v in val[:6]) + f" … (+{len(val) - 6} more)"
        else:
            cell = ", ".join(f"`{v}`" for v in val) if val else "—"
        lines.append(f"| {kind} | {cell} |")
    lines.append("")
    lines.append("### Python packages")
    lines.append("")
    for p in PIP_BY_FAMILY[fam]:
        lines.append(f"- `{p}`")
    if fam == "wd_v3":
        lines.append("- optional (embeddings / torch parity): `torch`, `timm`, `safetensors`")
    if fam in ("animetimm", "ashen", "wd_v3"):
        lines.append("- repo helper used by the snippet: `scripts/preprocess_lib.py` (PIL/numpy preprocessing)")
    lines.append("- tested versions: see `docs/environment.md`")
    lines.append("")
    lines.append("### Custom code")
    lines.append("")
    if card["loader"].get("custom_code"):
        lines.append("- **yes** — `tagger_pipeline.py` (ViTDetCls + RescalePadProcessor + TaggerPipeline) "
                     "ships in the repo dir and is loaded via transformers `trust_remote_code=True` (no network).")
    else:
        lines.append("- none (weights + config only)")
    lines.append("")

    # --- minimal run snippet
    lines.append("## Minimal run snippet")
    lines.append("")
    lines.append("Run from the repository root. Prints the top-10 tags for `fixtures/images/01_portrait.png`; "
                 f"the recorded probabilities are in `reports/outputs/{slug}.json`.")
    lines.append("")
    lines.append("```python")
    lines.append(make_snippet(slug, card).rstrip("\n"))
    lines.append("```")
    lines.append("")

    # --- preprocessing
    lines.append("## Preprocessing spec")
    lines.append("")
    pp = card["preprocess"]
    rows = [
        ("source of truth", pp.get("source_of_truth")),
        ("resize mode", pp.get("resize_mode")),
        ("target size", fmt_target(pp.get("target_size"))),
        ("interpolation", pp.get("interpolation")),
        ("pad color", pp.get("pad_color")),
        ("alpha", pp.get("alpha")),
        ("channel order", pp.get("channel_order")),
        ("scale", pp.get("scale")),
        ("mean", pp.get("mean")),
        ("std", pp.get("std")),
        ("notes", pp.get("notes")),
    ]
    for k, v in rows:
        if isinstance(v, list):
            if k in ("mean", "std"):
                v = ", ".join(str(round(float(x), 6)) for x in v) if v else "—"
            else:
                v = ", ".join(str(x) for x in v) if v else "—"
        if v is None:
            v = "—"
        lines.append(f"- **{k}:** {v}")
    it = card["input_tensor"]
    lines.append(f"- **input tensor:** name `{it.get('name') or '—'}`, layout `{it.get('layout')}`, "
                 f"shape `{fmt_shape(it.get('shape'), it.get('layout'))}`, dtype `{it.get('dtype')}`")
    lines.append("")

    # --- output semantics
    lines.append("## Output semantics")
    lines.append("")
    out = card["output"]
    names = ", ".join(f"`{n}`" for n in (out.get("names") or [])) or "—"
    lines.append(f"- **outputs:** {names}; shape `{fmt_shape(out.get('shape'))}`; "
                 f"sigmoid included: `{out.get('sigmoid_included')}`; "
                 f"n_classes `{fmt_int(out.get('n_classes'))}`; "
                 f"n_tags_metadata `{fmt_int(out.get('n_tags_metadata'))}`")
    lines.append(f"- **postprocess:** {out.get('postprocess')}")
    rng = out.get("observed_range")
    if rng:
        lines.append(f"- **observed range:** `{rng[0]}` … `{rng[1]}`")
    if out.get("main_output"):
        lines.append(f"- **main output:** {out['main_output']}")
    for aux in out.get("auxiliary_outputs") or []:
        lines.append(f"- **auxiliary output:** `{aux.get('name')}` — {aux.get('note')}")
    tg = card["tags"]
    lines.append(f"- **tag metadata:** `{tg.get('file')}` ({tg.get('format')}); "
                 f"n_tags `{fmt_int(tg.get('n_tags'))}`")
    if tg.get("columns"):
        lines.append("- **columns:** " + ", ".join(f"`{c}`" for c in tg["columns"]))
    if tg.get("categories_file"):
        lines.append(f"- **categories file:** `{tg['categories_file']}`")
    cats = tg.get("categories") or {}
    if cats:
        lines.append("- **categories:** " + ", ".join(f"{k}={v}" for k, v in cats.items()))
    rts = tg.get("rating_tags") or []
    if rts:
        lines.append("- **rating tags:** " + ", ".join(f"{r['index']}=`{r['name']}`" for r in rts))
    else:
        lines.append("- **rating tags:** none")
    th = tg.get("thresholds")
    if th:
        tb = [t.replace("<slug>", slug) for t in threshold_bullets(th)]
        lines.append(f"- **thresholds:** {tb[0]}")
        for extra in tb[1:]:
            lines.append(f"  - {extra}")
    emb = card["embeddings"]
    if emb.get("available"):
        lines.append(f"- **embeddings:** {emb.get('dim')}-d — {emb.get('method')}")
    else:
        lines.append(f"- **embeddings:** not available — {emb.get('method')}")
    b = card["batching"]
    bnote = f" ({b['note']})" if b.get("note") else ""
    lines.append(f"- **batching:** supported `{b.get('supported')}`, dynamic `{b.get('dynamic_batch')}`, "
                 f"batch-2 vs single max|Δ| `{b.get('max_abs_diff_batch2_vs_single')}`{bnote}")
    rt = card["runtime"]
    shard = f", shards `{rt['shards']}`" if rt.get("shards") else ""
    lines.append(f"- **runtime (CPU, {rt.get('threads')} threads):** `{rt.get('cpu_seconds_per_image')}` CPU-s/img, "
                 f"`{rt.get('seconds_per_image')}` s/img wall, load `{rt.get('load_cpu_seconds')}` CPU-s, "
                 f"peak RSS `{rt.get('peak_rss_mb')}` MB{shard}")
    pl = parity_lines(card)
    if pl:
        lines.append("- **parity / sanity:**")
        for x in pl:
            lines.append(f"  - {x}")
    else:
        lines.append("- **parity / sanity:** none recorded")
    lines.append("")

    # --- observed top-10 per fixture
    lines.append("## Observed top-10 per fixture")
    lines.append("")
    if out_doc:
        lines.append(f"Full top-50 + stats: `reports/outputs/{slug}.json`; full probability matrix: "
                     f"`reports/outputs/{slug}.npy` (`{out_doc.get('array_shape')}`, `{out_doc.get('array_dtype')}`).")
        lines.append("")
        for fname, fx in (out_doc.get("fixtures") or {}).items():
            top = (fx.get("top50") or [])[:10]
            top1 = fx.get("top1")
            ratings = fx.get("ratings") or {}
            lines.append(f"### {fname}")
            lines.append("")
            if top1:
                s = f"top1: **{top1[0]}** ({top1[1]:.6f})"
            else:
                s = "top1: —"
            s += f" · n≥0.5: {fx.get('n_above_0.5')} · n≥0.3: {fx.get('n_above_0.3')}"
            if ratings:
                s += " · ratings: " + ", ".join(f"{k}={v}" for k, v in ratings.items())
            lines.append(s)
            lines.append("")
            lines.append("| # | tag | prob |")
            lines.append("|---:|---|---:|")
            for i, (tag, prob) in enumerate(top, 1):
                lines.append(f"| {i} | `{tag}` | {prob:.6f} |")
            lines.append("")
    else:
        lines.append("_No outputs file found._")
        lines.append("")

    # --- gotchas / open questions
    lines.append("## Gotchas")
    lines.append("")
    gotchas = card.get("gotchas") or []
    if gotchas:
        for g in gotchas:
            lines.append(f"- {g}")
    else:
        lines.append("- none recorded")
    lines.append("")
    lines.append("## Open questions")
    lines.append("")
    oq = card.get("open_questions") or []
    if oq:
        for q in oq:
            lines.append(f"- {q}")
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# docs/abstraction_layer_findings.md
# ---------------------------------------------------------------------------


def capability_row(card: dict) -> list[str]:
    slug = card["slug"]
    group = FINAL_GROUP[slug]
    fw = card["loader"]["framework"]
    backend = {
        "timm": "timm (torch)",
        "onnxruntime": "onnxruntime",
        "transformers": "transformers trust_remote_code",
    }[fw]
    e = card["embeddings"]
    if e.get("available"):
        method = str(e.get("method") or "")
        if method.startswith("torch weights"):
            emb = f"{e['dim']}-d (torch only)"
        elif "forward hook" in method:
            emb = f"{e['dim']}-d (torch hook)"
        elif "timm" in method:
            emb = f"{e['dim']}-d (torch)"
        else:
            emb = f"{e['dim']}-d"
    else:
        emb = "no"
    b = card["batching"]
    if b.get("supported") is True:
        diff = b.get("max_abs_diff_batch2_vs_single")
        bat = "yes" + (f" (max|Δ| {fmt_sci(diff)})" if diff is not None else "")
    elif b.get("supported") is None:
        bat = "not measured"
    else:
        bat = "no"
    th = card["tags"].get("thresholds")
    thr = threshold_short(th) if th else "none"
    return [slug, group, backend, emb, bat, thr, ratings_short(card)]


def adapter_row(card: dict) -> list[str]:
    slug = card["slug"]
    fam = family_of(card)
    pp = card["preprocess"]
    norm = norm_label(pp.get("mean"), pp.get("std"))
    dim = card["embeddings"].get("dim") or 0
    if fam == "animetimm":
        backend = "TimmBackend"
        prep = "PreprocessJsonAdapter (preprocess.json)"
        layout = f"LayoutAdapter(NCHW, RGB, [0,1], {norm})"
        dec = "SelectedTagsCsvDecoder (+categories.json, thresholds.csv/best_threshold)"
        emb = f"TimmEmbedding ({dim}-d)" + (" + ONNX embedding output" if "onnx_vs_torch" in (card.get("parity") or {}) else "")
    elif fam == "wd_v3":
        backend = "OnnxBackend (primary) / TimmBackend (parity + embeddings)"
        prep = "WDv3Adapter (pad-square 448, BGR [0,255], NHWC)"
        layout = "LayoutAdapter(NHWC, BGR, [0,255], none)"
        dec = "SelectedTagsCsvDecoder"
        emb = f"TimmEmbedding ({dim}-d, torch weights only)"
    elif fam == "ashen":
        backend = "TimmBackend"
        prep = "WDv3Adapter (pad-square 448, BGR, /255, ±0.5)"
        layout = "LayoutAdapter(NCHW, BGR, [0,1], ±0.5)"
        dec = "SelectedTagsCsvDecoder"
        emb = f"TimmEmbedding ({dim}-d)"
    elif fam == "danbooru":
        backend = "OnnxBackend"
        prep = "DanbooruAdapter (pad-square 448, BGR, [-1,1])"
        layout = "LayoutAdapter(NCHW, BGR, [-1,1], ±0.5)"
        dec = "SelectedTagsCsvDecoder (24k general-only, no ratings)"
        emb = "— (fp16 torch checkpoint exists; not loaded)"
    elif fam == "cl_tagger":
        backend = "OnnxBackend"
        prep = "WDv3Adapter variant (pad-square 448, BGR, ±0.5; empirical)"
        layout = "LayoutAdapter(NCHW, BGR, [0,1], ±0.5)"
        dec = "TagMappingJsonDecoder"
        emb = "—"
    elif fam == "camie":
        backend = "OnnxBackend"
        prep = "CamieAdapter (LANCZOS aspect 512, pad (124,116,104), ImageNet, alpha dropped)"
        layout = "LayoutAdapter(NCHW, RGB, [0,1], ImageNet)"
        dec = "CamieMetadataDecoder (main output refined_predictions = index 1)"
        emb = "—"
    elif fam == "cl_tagger_v2":
        backend = "OnnxBackend (external-data aware)"
        prep = "ClTaggerV2Adapter (stretch 384, ±0.5, alpha dropped)"
        layout = "LayoutAdapter(NCHW, RGB, [0,1], ±0.5)"
        dec = "ModelVocabularyJsonDecoder (+ best_thr npz, calibration table)"
        emb = "— (ood_ref implies 1152-d, not exposed)"
    else:  # pixai
        backend = "TransformersTrustRemoteCodeBackend (ViTDetCls)"
        prep = "RescalePadAdapter (repo RescalePadProcessor: 1008, zero pad, ±0.5, alpha on white)"
        layout = "LayoutAdapter(NCHW, RGB, [0,1], ±0.5)"
        dec = "PixaiConfigDecoder (config.tags + tags_split; ratings last 4)"
        emb = f"HeadHookEmbedding ({dim}-d, model.head input)"
    return [slug, backend, prep, layout, dec, emb]


def render_findings(manifest: list[dict], cards: dict[str, dict]) -> str:
    lines = []
    lines.append("# Abstraction-layer findings — booru taggers")
    lines.append("")
    lines.append("Generated by `scripts/make_reports.py` from `models.yaml` + `reports/specs/*.json` "
                 "(+ `reports/outputs/*.json`). **Do not edit by hand** — fix the spec cards and re-run the script.")
    lines.append("")
    lines.append("Sources: 17 measured spec cards (`reports/specs/<slug>.json`, schema `tagger_spec/v1`), "
                 "observed outputs on the 6-image fixture set (`reports/outputs/`), the CPU profile "
                 "(`reports/cpu_profile.json`) and `tagger_framework_grouping_abstraction_guide.md`.")
    lines.append("")

    # 1. final grouping
    lines.append("## 1. Final grouping (A / B / C)")
    lines.append("")
    lines.append("| group | count | models | why |")
    lines.append("|---|---:|---|---|")
    a_slugs = [m["slug"] for m in manifest if FINAL_GROUP[m["slug"]] == "A"]
    b_slugs = [m["slug"] for m in manifest if FINAL_GROUP[m["slug"]] == "B"]
    c_slugs = [m["slug"] for m in manifest if FINAL_GROUP[m["slug"]] == "C"]
    lines.append(f"| **A** | {len(a_slugs)} | " + ", ".join(f"`{s}`" for s in a_slugs) +
                 " | timm-compatible families: 6 animetimm + 5 WD v3 + ashen canary. All 12 load via "
                 "`timm.create_model` + safetensors; the 5 WD v3 repos also ship ONNX and were measured with "
                 "ONNX as the primary runtime (cheaper on CPU, sigmoid included), torch only for embeddings/parity. |")
    lines.append(f"| **B** | {len(b_slugs)} | " + ", ".join(f"`{s}`" for s in b_slugs) +
                 " | ONNX-only inference path: danbooru-tagger-v1 (2 ONNX variants; fp16 `.pt` is an ensemble "
                 "artifact), cl-tagger (ONNX only), camie-tagger-v2 (ONNX; torch fallback skipped), "
                 "cl-tagger-v2 (ONNX + external `model.onnx.data`, C→B). |")
    lines.append(f"| **C** | {len(c_slugs)} | " + ", ".join(f"`{s}`" for s in c_slugs) +
                 " | custom `transformers` `trust_remote_code` pipeline (`tagger_pipeline.py`: ViTDetCls + "
                 "RescalePadProcessor + TaggerPipeline); torch-only, no ONNX export. |")
    lines.append("")
    lines.append("### Corrections vs the guide")
    lines.append("")
    lines.append("- **cl-tagger-v2: Group C → B (recon finding #1).** The guide listed it under Group C as "
                 "\"SigLIP2 SoViT-400m/14, runtime blocked by gate\" (torch). It is an ONNX repo "
                 "(`library=onnxruntime`): `v2_01a/model.onnx` is a 0.79 MB graph whose 450/450 initializers "
                 "live in `model.onnx.data` (2.21 GB, relative location) and load in onnxruntime 1.32.0 CPU "
                 "from the local dir with no network. Gated `auto` but accessible. Preprocess is the README "
                 "snippet: stretch 384×384 bicubic, mean=std=0.5; output logits [B,108139].")
    lines.append("- **pixai-tagger-v1: SAM3 wrapper → transformers trust_remote_code.** The guide described a "
                 "\"finetuned SAM3 backbone + custom callable wrapper\" with BF16+FP32 sigmoid and a "
                 "PixAI/SAM3 dependency. Measured: fp32 checkpoint (486,346,909 params, 398 F32 tensors, 1.945 GB), "
                 "loaded with `AutoModel`/`AutoImageProcessor` + `trust_remote_code=True` from the in-repo "
                 "`tagger_pipeline.py` (`ViTDetCls`, `RescalePadProcessor`, `TaggerPipeline`); no SAM3 package, "
                 "no ONNX. Preprocess is pad-without-stretch 1008×1008 (zero pad, mean=std=0.5, alpha composited "
                 "on white); vocabulary lives in `config.json` (`tags` + `tags_split`, 30,877); rating tags are "
                 "the LAST 4 indices 30873–30876 (`rating:s`, `rating:g`, `rating:q`, `rating:e`); per-category "
                 "thresholds general .17 / character .27 / copyright .24 / style .15 / meta .17 / rating .41; "
                 "154.67 CPU-s/img — the most expensive model per image on CPU.")
    lines.append("- **animetimm: `selected_tags.csv` is not the whole tag metadata.** Every animetimm repo also "
                 "ships `thresholds.csv` (category-level: general/character/rating), a per-tag `best_threshold` "
                 "column inside `selected_tags.csv` (range 0.01–0.99), `categories.json`, `meta.json`, "
                 "`metrics.json`; plain 0.5 is not the calibrated cutoff. ONNX exists only for caformer-b36, "
                 "eva02-large-448, swinv2-base-256 (the guide's ONNX column matches); those 3 graphs expose "
                 "`embedding`/`logits`/`prediction` outputs, and ONNX↔torch parity is 3.1e-5 / 1.0e-4 / 3.0e-5 "
                 "(logits max|Δ|, top-10 10/10).")
    lines.append("- **WD v3: Group A label retained, but ONNX is the measured primary runtime.** The guide put WD v3 "
                 "in Group A (PyTorch+timm) with ONNX cross-compatibility. Measurements: ONNX is 1.6–2.2× cheaper "
                 "on CPU (e.g. wd-eva02-large 28.6 vs 45.6 CPU-s/img), includes sigmoid (10,861 classes), NHWC "
                 "BGR [0,255], dynamic batch; torch parity 1.2e-6–1.2e-5 (top-10 10/10). Embeddings are torch-only "
                 "(1024-d; wd-vit-v3 768-d). `sw_jax_cv_config.json` is informational; `model.msgpack` is a JAX duplicate.")
    lines.append("- **ashen canary: torch-only, not ONNX.** `model.safetensors` only (eva02_large_patch14_448, "
                 "320,940,057 params), 16,473 classes, raw logits, `export.json` (source checkpoint/step), "
                 "WD v3-style BGR [0,255] → /255 → ±0.5, batch diff 1.8e-5. No preprocess.json.")
    lines.append("- **danbooru-tagger-v1 details the guide omitted.** NCHW BGR **[-1,1]** (not [0,255]), white square "
                 "pad + bicubic 448 (`predict.py`), 24,000 general tags only (no ratings), two ONNX variants "
                 "(`model_prob.onnx` with sigmoid vs `model.onnx` logits; parity 1.3e-7, top-10 10/10), "
                 "`weights.fp16.pt` (328,655,232 params) for the ensemble, thresholds 0.38 macro-F1 / 0.73 micro-F1.")
    lines.append("- **cl-tagger: preprocessing is undocumented.** README has no preprocessing section and the repo "
                 "ships no preprocess/config file; 448 is inferred from the graph (`pos_embed [1,1025,1024]`, "
                 "patch 14) and BGR/[0,1] mean=std=0.5 was chosen empirically (third-party ImageTaggerGUI config "
                 "claims RGB — flagged). 3 versions documented: 42,163 / 43,638 / 51,213 tags; canonical 1_02; "
                 "raw logits; rating tags 0–3.")
    lines.append("- **camie-tagger-v2: \"NCHW RGB\" is incomplete.** Preprocessing is aspect-preserving LANCZOS "
                 "resize to 512, pad (124,116,104), ImageNet normalize; RGBA/P are `convert('RGB')` so **alpha is "
                 "DROPPED** (not composited on white). 3 outputs: `initial_predictions`, `refined_predictions` "
                 "(main, outputs[1]), `selected_candidates` (top-256 int64); thresholds 0.4918 (macro) / 0.6143 "
                 "(micro); rating tags 20–23; 143,033,727 params.")
    lines.append("- **cl-tagger-v2 metadata traps.** README table says 108,036 tags for v2_01a but "
                 "`model_vocabulary.json`/`model_metadata.json` have 108,139 (= logits dim; trust the vocabulary); "
                 "rating tags are scattered (explicit 12672, general 15632, questionable 34491, sensitive 37462); "
                 "`model_tag_metrics.npz` best_thr 0.12–0.72 (mean 0.522) + calibration table [108139,100] fp16; "
                 "`model_ood_ref.npz` needs 1152-d features not exposed by the ONNX logits output; "
                 "`model_split_files/` is an alternative 2-part packaging (not loaded).")
    lines.append("- **dghs-imgutils: confirmed droppable.** `scripts/preprocess_lib.py` re-implements the imgutils "
                 "ops used by animetimm `preprocess.json` (pad_to_size / resize / center_crop / to_tensor / "
                 "normalize / convert_rgb / rescale) with PIL+numpy only; imgutils is not installed and all 6 "
                 "animetimm probes ran without it.")
    lines.append("")

    # 2. capability matrix
    lines.append("## 2. Capability matrix per model")
    lines.append("")
    lines.append("Derived from the spec cards: embeddings (`embeddings`), batching (`batching`), thresholds "
                 "(`tags.thresholds`) and rating tags (`tags.rating_tags`).")
    lines.append("")
    cols = ["slug", "group", "backend", "embeddings", "batching", "thresholds", "ratings"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for entry in manifest:
        card = cards[entry["slug"]]
        lines.append("| " + " | ".join(capability_row(card)) + " |")
    lines.append("")
    lines.append("Observations:")
    lines.append("")
    lines.append("- **Embeddings:** 13/17 models expose embeddings (6 animetimm via timm `pre_logits`, 5 WD v3 "
                 "via the torch weights only, ashen via timm, pixai via a forward hook on `model.head` input). "
                 "The 4 ONNX-only Group B models expose logits/probs only; camie's torch wrapper could expose "
                 "features but the ONNX path was used, and cl-tagger-v2's OOD reference implies 1152-d features "
                 "that the graph does not output.")
    lines.append("- **Batching:** measured dynamic batching on 17/17 (ONNX sessions give exactly 0.0 diff on WD v3, "
                 "danbooru, cl-tagger, camie; cl-tagger-v2 1.9e-6; torch float32 diffs 5.7e-6–1.8e-5). The two giant "
                 "animetimm models were checked post-hoc in a dedicated single-process run (`scripts/check_batching.py`, "
                 "batch-2 vs two singles on fixtures 01+02): eva-giant-560 max|Δ| 5.7e-6, vit-giantopt-siglip-384 1.5e-5.")
    lines.append("- **Thresholds:** 7 models have no threshold artifact (WD v3 ×5, ashen, cl-tagger → plain "
                 "sigmoid; 0.5 default for cl-tagger). The rest use per-category thresholds (animetimm `thresholds.csv`, pixai "
                 "`config.json`), per-tag `best_threshold` (animetimm `selected_tags.csv`, cl-tagger-v2 "
                 "`model_tag_metrics.npz` best_thr + calibration table), or global operating points "
                 "(danbooru 0.38/0.73, camie 0.4918/0.6143).")
    lines.append("- **Ratings:** 4 different layouts — indices 0–3 (animetimm, WD v3, ashen, cl-tagger), 20–23 "
                 "(camie), last 4 = 30873–30876 (pixai, order s/g/q/e), scattered (cl-tagger-v2), none (danbooru). "
                 "Never assume rating indices without reading the tag metadata.")
    lines.append("")

    # 3. interface proposal
    lines.append("## 3. Interface proposal (derived from measurements)")
    lines.append("")
    lines.append("The measurements argue for one dense-score pipeline with five small, swappable components. "
                 "The backend returns a dense `float32 [B, n_classes]` array; the decoder owns names, "
                 "categories, rating indices, sigmoid policy and threshold policy; the preprocessor owns "
                 "everything about image → tensor; the layout adapter owns NCHW/NHWC, RGB/BGR, scale and "
                 "mean/std; embeddings are an optional capability.")
    lines.append("")
    lines.append("```python")
    lines.append('''class TaggerBackend(Protocol):
    slug: str
    output_kind: Literal["logits", "probs"]   # measured per model (WD ONNX & danbooru model_prob = probs)
    n_classes: int
    def load(self, local_dir: Path, spec: dict) -> None: ...
    def predict_batch(self, batch: np.ndarray) -> np.ndarray: ...  # [B, n_classes] float32
    def close(self) -> None: ...

class Preprocessor(Protocol):
    target_size: tuple[int, int]
    def __call__(self, image: Image.Image) -> np.ndarray: ...  # PIL -> float32 (C,H,W) or (H,W,C)

class LayoutAdapter:
    layout: Literal["NCHW", "NHWC"]
    channel_order: Literal["RGB", "BGR"]
    scale: Literal["[0,255]", "[0,1]", "[-1,1]"]
    mean: tuple[float, float, float] | None
    std: tuple[float, float, float] | None
    def apply(self, tensor: np.ndarray) -> np.ndarray: ...

class TagDecoder(Protocol):
    names: list[str]
    categories: dict[str, int]
    rating_indices: dict[str, int]
    def decode(self, raw: np.ndarray, *, apply_sigmoid: bool) -> np.ndarray: ...  # dense probs [B, n_tags]
    def threshold_policy(self) -> ThresholdPolicy: ...  # per-tag | per-category | global | none

class EmbeddingCapability(Protocol):
    dim: int
    def extract(self, batch: np.ndarray) -> np.ndarray: ...  # [B, dim] float32''')
    lines.append("```")
    lines.append("")
    lines.append("Design decisions forced by the measurements:")
    lines.append("")
    lines.append("- **`TaggerBackend.output_kind` is mandatory.** WD v3 ONNX and danbooru `model_prob.onnx` already "
                 "include sigmoid; animetimm, ashen, cl-tagger, camie, cl-tagger-v2 and pixai emit raw logits. "
                 "Applying sigmoid twice (or never) silently corrupts every score.")
    lines.append("- **`Preprocessor` must be model-specific, not a global \"WD-style\" default.** Measured variants: "
                 "letterbox+white pad (animetimm), pad-square white + BGR [0,255] (WD v3), pad-square + BGR "
                 "[-1,1] (danbooru), pad-square + BGR ±0.5 (cl-tagger), LANCZOS aspect 512 + pad (124,116,104) + "
                 "ImageNet + alpha DROPPED (camie), stretch 384 + ±0.5 + alpha DROPPED (cl-tagger-v2), "
                 "pad-without-stretch 1008 + zero pad + ±0.5 + alpha on white (pixai).")
    lines.append("- **`LayoutAdapter` is separate from image resizing.** Only WD v3 is NHWC; all others are NCHW. "
                 "Channel order and scale/mean/std vary independently of resize mode (e.g. danbooru is BGR but "
                 "[-1,1], WD is BGR [0,255], cl-tagger is BGR [0,1] ±0.5).")
    lines.append("- **`TagDecoder` must expose `rating_indices` and threshold policy.** Ratings are at 0–3, 20–23, "
                 "30873–30876 (pixai, s/g/q/e order), scattered (cl-tagger-v2) or absent (danbooru). Thresholds "
                 "come from 5 different artifacts; a single global cutoff is wrong for animetimm, pixai, "
                 "camie, danbooru and cl-tagger-v2.")
    lines.append("- **`EmbeddingCapability` is optional and backend-dependent.** Timm/transformers backends expose "
                 "pre-logits features; ONNX backends generally do not (except 3 animetimm graphs that output "
                 "`embedding`). WD v3 embeddings require loading `model.safetensors` with timm in addition to "
                 "the ONNX session.")
    lines.append("- **External-data ONNX needs a path-aware loader.** cl-tagger-v2's `model.onnx.data` must stay "
                 "next to `model.onnx`; `ort.InferenceSession(path)` resolves it from the local dir (no network).")
    lines.append("- **CPU cost is a first-class property.** 6.18 (wd-vit-v3) → 154.67 (pixai) CPU-s/img on 12 "
                 "threads; a backend registry should carry the measured cost and peak RSS so callers can pick "
                 "a model for the budget (full table: `reports/cpu_profile.json`).")
    lines.append("")

    # 4. adapter assignment
    lines.append("## 4. Per-model adapter assignment")
    lines.append("")
    cols = ["slug", "TaggerBackend", "Preprocessor", "LayoutAdapter", "TagDecoder", "EmbeddingCapability"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for entry in manifest:
        card = cards[entry["slug"]]
        lines.append("| " + " | ".join(adapter_row(card)) + " |")
    lines.append("")

    # 5. guide right/wrong
    lines.append("## 5. What the guide got right / wrong")
    lines.append("")
    lines.append("### Right (confirmed by measurements)")
    lines.append("")
    lines.append("- **A/B/C framework split is broadly right.** 6 animetimm + 5 WD v3 + ashen load via timm + "
                 "safetensors; danbooru/cl-tagger/camie are ONNX-first; pixai needs custom repo code.")
    lines.append("- **animetimm `preprocess.json` + white `PadToSize` + `selected_tags.csv` + ONNX only for "
                 "caformer/eva02/swinv2** — the guide's \"Also Supports ONNX?\" column matches the repos exactly.")
    lines.append("- **`dghs-imgutils` can be dropped** — confirmed; `scripts/preprocess_lib.py` implements the "
                 "needed ops with PIL/numpy and the probes ran without imgutils installed.")
    lines.append("- **WD v3 profile (448×448 white square pad, BGR, `selected_tags.csv`, dynamic-batch ONNX, "
                 "sigmoid included)** — confirmed; torch parity 1.2e-6–1.2e-5, top-10 10/10.")
    lines.append("- **danbooru: ONNX primary, NCHW [B,3,448,448] BGR, `selected_tags.csv`** — confirmed (details "
                 "added above: BGR [-1,1], 24k general-only, 2 variants).")
    lines.append("- **camie: ONNX is the recommended path to avoid custom torch code** — confirmed; the torch "
                 "fallback was skipped because `camie-tagger-v2.onnx` worked.")
    lines.append("- **cl-tagger: ONNX-only, `tag_mapping.json`, verify dynamic batch axis** — confirmed (dynamic "
                 "batch diff 0.0).")
    lines.append("- **cl-tagger-v2: \"if it ships an .onnx, route it straight into Group B with a SigLIP2 "
                 "preprocessor (mean=0.5, std=0.5)\"** — the conditional advice was right and is exactly what "
                 "happened (external-data ONNX, 384 stretch, mean=std=0.5).")
    lines.append("- **pixai: 1008×1008 pad-without-stretch** — confirmed (`RescalePadProcessor`: aspect-preserving "
                 "resize + centered zero pad).")
    lines.append("")
    lines.append("### Wrong / incomplete / superseded")
    lines.append("")
    lines.append("- **cl-tagger-v2 in Group C (\"SigLIP2 torch, blocked by gate\")** — wrong; it is ONNX + external "
                 "data and belongs in Group B.")
    lines.append("- **WD v3 in Group A as PyTorch+timm primary** — the group label is kept for the family, but the "
                 "measured primary runtime is ONNX (1.6–2.2× cheaper on CPU, sigmoid included); torch is only "
                 "for embeddings/parity.")
    lines.append("- **animetimm tag metadata = `selected_tags.csv` only** — incomplete: `thresholds.csv`, per-tag "
                 "`best_threshold`, `categories.json`, `meta.json`, `metrics.json` also matter for calibrated output.")
    lines.append("- **pixai = SAM3 wrapper + BF16** — wrong/misleading: fp32 ViTDetCls via transformers "
                 "`trust_remote_code` (`tagger_pipeline.py`), no SAM3 package, no ONNX; vocabulary in "
                 "`config.json`; ratings last 4; per-category thresholds.")
    lines.append("- **`CustomModelAdapter.predict_batch(...) -> list[dict[str, float]]`** — too lossy: dense "
                 "10,861–108,139-class vectors, raw-vs-prob semantics, thresholds and embeddings are all lost. "
                 "Use dense arrays + `TagDecoder` + `EmbeddingCapability`.")
    lines.append("- **\"Group B: 3 ONNX-First Models\"** — now 4 (adds cl-tagger-v2); the 8 cross-compatible "
                 "(5 WD + 3 animetimm) count was right, but only the 3 animetimm ONNX graphs expose embeddings.")
    lines.append("- **cl-tagger \"ONNX-only; verify dynamic batch\"** — missing that preprocessing is undocumented "
                 "(no file; 448 from graph, BGR empirical vs third-party RGB claim) and that 3 versions exist.")
    lines.append("- **camie \"NCHW RGB\"** — missing 512 LANCZOS aspect resize, pad (124,116,104), ImageNet, "
                 "alpha dropped, 3 outputs (main `refined_predictions`), thresholds and rating indices 20–23.")
    lines.append("- **danbooru \"NCHW [B,3,448,448], BGR\"** — missing [-1,1] scaling, white pad + bicubic 448, "
                 "24k general-only tags, 2 ONNX variants, `weights.fp16.pt`.")
    lines.append("- **ashen \"WD v3-compatible (wdv3-timm)\"** — right, but it is torch-only (no ONNX), 16,473 "
                 "classes, raw logits, `export.json`, batch diff 1.8e-5.")
    lines.append("- **Omitted entirely:** `RLIMIT_CPU=600 s` per process and the sharding workflow, the 6–155 "
                 "CPU-s/img cost spread, `sw_jax_cv_config.json` / `model.msgpack` / `pytorch_model.bin` / "
                 "tfevents duplicates, and the per-model rating-index and threshold differences.")
    lines.append("")

    # 6. caveats
    lines.append("## 6. Measurement caveats / open items")
    lines.append("")
    lines.append("- **CPU-only sandbox, 12 threads, `RLIMIT_CPU=600 s` per process (hard, not raisable).** Models "
                 "costing > ~90 CPU-s/img were probed in shards (`scripts/probe_model.py --shard` + "
                 "`scripts/merge_shards.py`); CPU-s/img values are process rusage (user+sys) per image. "
                 "`docs/environment.md` and `docs/test_log.md` record the incident and workaround.")
    lines.append("- **cl-tagger preprocessing is empirical** (README documents none; third-party RGB claim "
                 "flagged). **camie alpha is dropped** (repo behaviour, documented as-is). "
                 "**cl-tagger-v2 README/vocab mismatch** (108,036 vs 108,139) — trust the vocabulary.")
    lines.append("- **Batching for the two giant animetimm models** (`animetimm-eva-giant-560`, "
                 "`animetimm-vit-giantopt-siglip-384`) was measured post-hoc in a dedicated single-process run "
                 "(`scripts/check_batching.py`, batch-2 vs two singles on fixtures 01+02) because the shard probes "
                 "skipped it for the `--light` CPU budget; batching/sanity were measured on fixture 01 only for "
                 "the other sharded models.")
    lines.append("- **pixai channel/scale sanity is weakly discriminative** (BGR and [0,255] still score ~0.99 "
                 "top1); preprocessing is taken verbatim from the repo's own `RescalePadProcessor`, so there "
                 "is no ambiguity. The README BF16 benchmark path was not benchmarked on CPU (fp32 "
                 "checkpoint used).")
    lines.append("- **No ONNX export** for pixai-tagger-v1, ashen canary, animetimm-convnextv2-huge, "
                 "animetimm-vit-giantopt-siglip-384, animetimm-eva-giant-560 → no ONNX parity block; "
                 "danbooru/cl-tagger/camie/cl-tagger-v2 have no torch parity (ONNX only).")
    lines.append("- **Shard part files** (`reports/{specs,outputs}/.parts/`) are kept on disk as raw evidence; "
                 "the merged spec cards/outputs are the canonical artifacts.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_docs() -> dict[Path, str]:
    manifest = load_manifest()
    cards = load_cards()
    slugs = [m["slug"] for m in manifest]
    missing = [s for s in slugs if s not in cards]
    if missing:
        raise SystemExit(f"missing spec cards for: {missing}")
    extra = sorted(set(cards) - set(slugs))
    if extra:
        raise SystemExit(f"spec cards not in models.yaml: {extra}")
    if set(slugs) != set(FINAL_GROUP):
        raise SystemExit("FINAL_GROUPS does not cover the manifest slugs exactly")
    docs: dict[Path, str] = {}
    docs[DOCS_DIR / "model_matrix.md"] = render_matrix(manifest, cards)
    for entry in manifest:
        slug = entry["slug"]
        card = cards[slug]
        out_doc = load_outputs(slug)
        docs[CARDS_DIR / f"{slug}.md"] = render_card(slug, entry, card, out_doc)
    docs[DOCS_DIR / "abstraction_layer_findings.md"] = render_findings(manifest, cards)
    return docs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify the docs on disk match the generated output; exit 1 on drift")
    args = ap.parse_args()
    docs = build_docs()
    if args.check:
        bad = []
        for path, content in docs.items():
            if not path.exists():
                bad.append(f"missing: {path.relative_to(ROOT)}")
            elif path.read_text() != content:
                bad.append(f"stale:   {path.relative_to(ROOT)}")
        if bad:
            for b in bad:
                print(b, file=sys.stderr)
            return 1
        print(f"OK: {len(docs)} generated docs are up to date")
        return 0
    for path, content in docs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    print(f"wrote {len(docs)} docs: docs/model_matrix.md, docs/model_cards/*.md, docs/abstraction_layer_findings.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
