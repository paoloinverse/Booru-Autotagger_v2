#!/usr/bin/env python3
"""Build the 6-image test fixture set (subplan 03, plan/03_p2_fixtures.md).

Sources: Wikimedia Commons, SFW anime-style illustrations with free licenses (CC BY-SA / CC BY /
Public domain / MIT). Originals are kept in fixtures/sources/; the derived fixtures in
fixtures/images/ are resized/cropped/mode-converted with PIL as documented per file.

Outputs:
  fixtures/images/01_portrait.png   768x1024 RGB   main anime-ish portrait (1girl sanity)
  fixtures/images/02_landscape.png  1024x768 RGB   non-square landscape (pad/letterbox behaviour)
  fixtures/images/03_square.png     512x512  RGB   square baseline
  fixtures/images/04_rgba.png       640x640  RGBA  alpha compositing on white
  fixtures/images/05_tiny.png       64x64    RGB   upscaling / degenerate input
  fixtures/images/06_grayscale.png  512x512  L     channel expansion
  fixtures/fixtures.json            machine-readable index (name, path, sha256, dims, mode, source, license)
  fixtures/provenance.md            one line per file (URL, license, author, date)

Idempotent: re-running reuses fixtures/sources/ files and the cached Commons metadata.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "fixtures"
SRC_DIR = FIX / "sources"
IMG_DIR = FIX / "images"
META_PATH = SRC_DIR / "commons_meta.json"

UA = {"User-Agent": "booru-tagger-fixtures/1.0 (local research; python-urllib)"}

# fixture file -> Commons title + how the fixture is derived from the source
SPECS = [
    {
        "name": "01_portrait.png",
        "title": "File:Wikipe-tan full length.png",
        "src_file": "Wikipe-tan_full_length.png",
        "mode": "RGB",
        "size": (768, 1024),
        "transform": "center-crop to 3:4, LANCZOS resize to 768x1024, flatten alpha on white",
        "purpose": "main anime-ish portrait; top-tag sanity (e.g. 1girl)",
    },
    {
        "name": "02_landscape.png",
        "title": "File:Wikipe-tan by Dontluigi.webp",
        "src_file": "Wikipe-tan_by_Dontluigi.webp",
        "mode": "RGB",
        "size": (1024, 768),
        "transform": "center-crop to 4:3, LANCZOS resize to 1024x768, flatten alpha on white",
        "purpose": "non-square landscape; pad/letterbox behaviour",
    },
    {
        "name": "03_square.png",
        "title": "File:Wikipe-tan in Different Anime Styles.png",
        "src_file": "Wikipe-tan_in_Different_Anime_Styles.png",
        "mode": "RGB",
        "size": (512, 512),
        "transform": "center-crop to square, LANCZOS resize to 512x512, flatten alpha on white",
        "purpose": "square baseline",
    },
    {
        "name": "04_rgba.png",
        "title": "File:Wikipe-tan.png",
        "src_file": "Wikipe-tan.png",
        "mode": "RGBA",
        "size": (640, 640),
        "transform": "contain-fit onto a 640x640 transparent RGBA canvas (alpha preserved, no crop)",
        "purpose": "alpha compositing on white",
        "require_alpha": True,
    },
    {
        "name": "05_tiny.png",
        "title": "File:Simple Manga.png",
        "src_file": "Simple_Manga.png",
        "mode": "RGB",
        "size": (64, 64),
        "transform": "LANCZOS resize 512x512 -> 64x64, RGB",
        "purpose": "upscaling / degenerate input",
    },
    {
        "name": "06_grayscale.png",
        "title": "File:Anime girl portrait.jpg",
        "src_file": "Anime_girl_portrait.jpg",
        "mode": "L",
        "size": (512, 512),
        "transform": "center-crop to square, LANCZOS resize to 512x512, convert to L",
        "purpose": "channel expansion",
    },
]


def http_get(url: str, tries: int = 6, timeout: int = 60) -> bytes:
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504) and i < tries - 1:
                wait = 5 * (i + 1)
                print(f"  HTTP {e.code} for {url[:80]} -> retry in {wait}s")
                time.sleep(wait)
                continue
            raise
        except Exception as e:  # network reset etc.
            last = e
            if i < tries - 1:
                wait = 5 * (i + 1)
                print(f"  {type(e).__name__}: {e} -> retry in {wait}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"download failed: {url}: {last}")


def commons_metadata() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    titles = [s["title"] for s in SPECS]
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "titles": "|".join(titles),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "format": "json",
        }
    )
    data = json.loads(http_get(url))
    out: dict = {}
    for p in data["query"]["pages"].values():
        if "imageinfo" not in p:
            raise RuntimeError(f"missing imageinfo for {p.get('title')}")
        ii = p["imageinfo"][0]
        em = ii.get("extmetadata", {})
        clean = lambda k: re.sub(r"<[^>]+>", "", str(em.get(k, {}).get("value", ""))).strip()
        out[p["title"]] = {
            "title": p["title"],
            "url": ii["url"].split("?")[0],
            "descriptionurl": ii["descriptionurl"],
            "width": ii["width"],
            "height": ii["height"],
            "mime": ii["mime"],
            "size": ii["size"],
            "license": clean("LicenseShortName"),
            "license_url": em.get("LicenseUrl", {}).get("value", ""),
            "artist": clean("Artist"),
            "credit": clean("Credit")[:200],
            "description": clean("ImageDescription")[:300],
            "date": clean("DateTimeOriginal")[:40],
        }
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


def flatten_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return im.convert("RGB")


def center_crop_aspect(im: Image.Image, rw: int, rh: int) -> Image.Image:
    w, h = im.size
    target = rw / rh
    if w / h > target:  # too wide -> crop width
        nw = int(round(h * target))
        x0 = (w - nw) // 2
        return im.crop((x0, 0, x0 + nw, h))
    nh = int(round(w / target))  # too tall -> crop height
    y0 = (h - nh) // 2
    return im.crop((0, y0, w, y0 + nh))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    meta = commons_metadata()

    records = []
    prov_lines = [
        "# Fixture provenance",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `scripts/build_fixtures.py`.",
        "",
        "All sources are from Wikimedia Commons: SFW anime-style illustrations, no identifiable real people.",
        "Each fixture is a derived work (crop/resize/mode conversion as listed); originals kept in `fixtures/sources/`.",
        "",
        "| fixture | source (Commons page) | license | author | source date | transform |",
        "|---|---|---|---|---|---|",
    ]

    for spec in SPECS:
        m = meta[spec["title"]]
        src_path = SRC_DIR / spec["src_file"]
        if not src_path.exists():
            print(f"downloading {spec['src_file']} <- {m['url']}")
            src_path.write_bytes(http_get(m["url"]))
            time.sleep(1.5)  # be polite to upload.wikimedia.org
        else:
            print(f"cached {spec['src_file']} ({src_path.stat().st_size} bytes)")

        src = Image.open(src_path)
        src.load()
        w0, h0 = src.size
        has_alpha = src.mode in ("RGBA", "LA", "PA") or (src.mode == "P" and "transparency" in src.info)
        alpha_min = None
        if has_alpha:
            alpha_min = src.convert("RGBA").split()[-1].getextrema()[0]
        print(f"  source {spec['src_file']}: {w0}x{h0} mode={src.mode} has_alpha={has_alpha} alpha_min={alpha_min}")
        if spec.get("require_alpha") and not (has_alpha and alpha_min is not None and alpha_min < 255):
            raise SystemExit(f"{spec['name']}: source has no transparency, pick another source")

        tw, th = spec["size"]
        out_mode = spec["mode"]

        if out_mode == "RGBA":
            im = src.convert("RGBA")
            scale = min(tw / im.width, th / im.height)
            nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
            im2 = im.resize((nw, nh), Image.LANCZOS)
            out = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            out.alpha_composite(im2, dest=((tw - nw) // 2, (th - nh) // 2))
        elif out_mode == "L":
            im = center_crop_aspect(flatten_rgb(src), 1, 1)
            out = im.resize((tw, th), Image.LANCZOS).convert("L")
        else:
            # RGB: crop to the target aspect ratio first, then resize (no distortion).
            g = 1
            from math import gcd
            g = gcd(tw, th)
            im = center_crop_aspect(flatten_rgb(src), tw // g, th // g)
            out = im.resize((tw, th), Image.LANCZOS).convert("RGB")

        out_path = IMG_DIR / spec["name"]
        out.save(out_path, format="PNG", optimize=True)

        # re-open to verify
        chk = Image.open(out_path)
        chk.load()
        assert chk.size == (tw, th), (spec["name"], chk.size)
        assert chk.mode == out_mode, (spec["name"], chk.mode)

        rec = {
            "name": spec["name"],
            "path": f"fixtures/images/{spec['name']}",
            "sha256": sha256_file(out_path),
            "width": chk.width,
            "height": chk.height,
            "mode": chk.mode,
            "source": m["descriptionurl"],
            "license": m["license"],
            "license_url": m["license_url"],
            "author": m["artist"],
            "source_file": f"fixtures/sources/{spec['src_file']}",
            "source_sha256": sha256_file(src_path),
            "source_dims": [w0, h0],
            "transform": spec["transform"],
            "purpose": spec["purpose"],
        }
        records.append(rec)
        prov_lines.append(
            f"| `{spec['name']}` ({tw}x{th} {out_mode}) | [{m['title']}]({m['descriptionurl']}) | {m['license']} | "
            f"{m['artist'] or 'n/a'} | {m['date'] or 'n/a'} | {spec['transform']} |"
        )
        print(f"  wrote {out_path.relative_to(ROOT)} {chk.width}x{chk.height} {chk.mode} sha256={rec['sha256'][:16]}...")

    (FIX / "fixtures.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    prov_lines += [
        "",
        "## Notes",
        "",
        "- Original files (as downloaded from upload.wikimedia.org) are kept in `fixtures/sources/`; sha256 of each is in `fixtures/fixtures.json` (`source_sha256`).",
        "- `04_rgba.png` keeps real transparency (alpha channel from the source PNG) so alpha compositing on white can be exercised.",
        "- Transformations are limited to crop/resize/alpha-flatten/mode-conversion; no content edits.",
        "- Commons API returned HTTP 429 on bulk queries during sourcing; the fetch helpers retry with backoff.",
        "",
    ]
    (FIX / "provenance.md").write_text("\n".join(prov_lines))
    print(f"wrote fixtures/fixtures.json ({len(records)} entries) and fixtures/provenance.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
