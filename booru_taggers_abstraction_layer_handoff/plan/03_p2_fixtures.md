# 03 — P2: test fixtures

**Read first:** `plan/00_master_plan.md`, this file, tail of `tracking.md`.
**Depends on:** nothing (runs parallel to 02). **Blocks:** 05–08.

## Goal
A small, fixed, SFW fixture set that exercises the preprocessing edge cases, with provenance and hashes.

## Fixture set (target)
| file | size | mode | purpose |
|---|---|---|---|
| `01_portrait.png` | 768x1024 | RGB | main "anime-ish" portrait; top-tag sanity (e.g. 1girl) |
| `02_landscape.png` | 1024x768 | RGB | non-square landscape; pad/letterbox behaviour |
| `03_square.png` | 512x512 | RGB | square baseline |
| `04_rgba.png` | 640x640 | RGBA | alpha compositing on white |
| `05_tiny.png` | 64x64 | RGB | upscaling / degenerate input |
| `06_grayscale.png` | 512x512 | L | channel expansion |

## Source order (stop at first that works)
1. Permissive web sources (Wikimedia Commons CC/PD illustrations; anime-style artwork, SFW).
2. HF-hosted sample images (e.g. repo sample images / documentation-images).
3. Synthetic PIL fallback (gradients + shapes) — record the limitation in `docs/test_log.md`.

Rules: SFW only; no identifiable real people; record URL + license + author for each image.

## Steps
1. Create `fixtures/images/`; fetch/generate the 6 files.
2. Write `fixtures/fixtures.json`: `[{name, path, sha256, width, height, mode, source, license}]`.
3. Write `fixtures/provenance.md`: one line per file (URL, license, author, date).
4. Verify each opens in PIL and matches expected size/mode.

## Acceptance
- [ ] >= 5 fixture files present and readable
- [ ] `fixtures/fixtures.json` + `fixtures/provenance.md` written
- [ ] STATUS: 03 DONE appended + §6 table flipped
