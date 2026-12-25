"""Metadata-only probe of the 17 candidate repos: gating, files, sizes, token access."""
import json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_url
import requests

ROOT = Path(__file__).resolve().parent.parent
TOKEN = (ROOT / "HF_token.txt").read_text().strip()

MODELS = [
    # group, repo_id
    ("A", "animetimm/caformer_b36.dbv4-full"),
    ("A", "animetimm/convnextv2_huge.dbv4-full"),
    ("A", "animetimm/eva02_large_patch14_448.dbv4-full"),
    ("A", "animetimm/swinv2_base_window8_256.dbv4-full"),
    ("A", "animetimm/vit_giantopt_patch16_siglip_384.dbv4-full"),
    ("A", "animetimm/eva_giant_patch14_560.dbv4-full"),
    ("A", "SmilingWolf/wd-eva02-large-tagger-v3"),
    ("A", "SmilingWolf/wd-vit-large-tagger-v3"),
    ("A", "SmilingWolf/wd-swinv2-tagger-v3"),
    ("A", "SmilingWolf/wd-convnext-tagger-v3"),
    ("A", "SmilingWolf/wd-vit-tagger-v3"),
    ("A", "ashen-sensored/wd-eva02-tagger-2026-canary"),
    ("B", "Redstonexs/danbooru-tagger-v1"),
    ("B", "cella110n/cl_tagger"),
    ("B", "Camais03/camie-tagger-v2"),
    ("C", "pixai-labs/pixai-tagger-v1.0"),
    ("C", "cella110n/cl_tagger_v2"),
]

api = HfApi(token=TOKEN)
out = {"whoami": None, "repos": []}
try:
    who = api.whoami()
    out["whoami"] = {"name": who.get("name"), "type": who.get("type"), "auth": who.get("auth", {}).get("accessToken", {}).get("role")}
except Exception as e:
    out["whoami"] = {"error": str(e)}

for group, repo in MODELS:
    rec = {"group": group, "repo": repo}
    try:
        info = api.model_info(repo, files_metadata=True, token=TOKEN)
        rec.update({
            "gated": info.gated,
            "private": info.private,
            "sha": info.sha,
            "library": info.library_name,
            "tags": [t for t in (info.tags or []) if t in ("onnx","timm","pytorch","safetensors","transformers","diffusers","arxiv:2405.20768") or t.startswith("base_model") or t.startswith("license:")],
            "siblings": [{"rfilename": s.rfilename, "size": s.size} for s in info.siblings],
        })
        rec["total_bytes"] = sum(s.size or 0 for s in info.siblings)
        rec["max_file_bytes"] = max((s.size or 0) for s in info.siblings)
        rec["has_readme"] = any(s.rfilename == "README.md" for s in info.siblings)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    # access check: HEAD a tiny-ish file with token
    try:
        fname = None
        if "siblings" in rec:
            # prefer a small text/json file
            cands = [s for s in rec["siblings"] if s["rfilename"].lower().endswith((".json",".md",".txt"))]
            if cands:
                fname = min(cands, key=lambda s: s["size"] or 0)["rfilename"]
        if fname:
            url = hf_hub_url(repo, fname)
            r = requests.head(url, headers={"Authorization": f"Bearer {TOKEN}"}, allow_redirects=True, timeout=30)
            rec["access_head"] = {"file": fname, "status": r.status_code}
    except Exception as e:
        rec["access_head"] = {"error": str(e)}
    out["repos"].append(rec)
    print(f"[{group}] {repo}: gated={rec.get('gated')} total={rec.get('total_bytes',0)/1e9:.2f}GB maxfile={rec.get('max_file_bytes',0)/1e9:.2f}GB head={rec.get('access_head',{}).get('status')} err={rec.get('error','')}", flush=True)

(ROOT / "recon").mkdir(exist_ok=True)
(ROOT / "recon" / "hf_inventory.json").write_text(json.dumps(out, indent=1))
print("whoami:", out["whoami"])
