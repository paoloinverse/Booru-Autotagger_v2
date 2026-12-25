# Fixture provenance

Generated: 2026-12-19 21:34 UTC by `scripts/build_fixtures.py`.

All sources are from Wikimedia Commons: SFW anime-style illustrations, no identifiable real people.
Each fixture is a derived work (crop/resize/mode conversion as listed); originals kept in `fixtures/sources/`.

| fixture | source (Commons page) | license | author | source date | transform |
|---|---|---|---|---|---|
| `01_portrait.png` (768x1024 RGB) | [File:Wikipe-tan full length.png](https://commons.wikimedia.org/wiki/File:Wikipe-tan_full_length.png) | CC BY-SA 3.0 | Kasuga~commonswiki | 2006-05-29 | center-crop to 3:4, LANCZOS resize to 768x1024, flatten alpha on white |
| `02_landscape.png` (1024x768 RGB) | [File:Wikipe-tan by Dontluigi.webp](https://commons.wikimedia.org/wiki/File:Wikipe-tan_by_Dontluigi.webp) | CC BY-SA 4.0 | Dontluigi | 9/28/26 | center-crop to 4:3, LANCZOS resize to 1024x768, flatten alpha on white |
| `03_square.png` (512x512 RGB) | [File:Wikipe-tan in Different Anime Styles.png](https://commons.wikimedia.org/wiki/File:Wikipe-tan_in_Different_Anime_Styles.png) | CC BY-SA 4.0 | 燃灯 | 2022-02-19 | center-crop to square, LANCZOS resize to 512x512, flatten alpha on white |
| `04_rgba.png` (640x640 RGBA) | [File:Wikipe-tan.png](https://commons.wikimedia.org/wiki/File:Wikipe-tan.png) | CC BY-SA 3.0 | Kasuga~commonswiki | 2006-01-08 | contain-fit onto a 640x640 transparent RGBA canvas (alpha preserved, no crop) |
| `05_tiny.png` (64x64 RGB) | [File:Simple Manga.png](https://commons.wikimedia.org/wiki/File:Simple_Manga.png) | MIT | Raoli | 2012-10-21 00:53:10 | LANCZOS resize 512x512 -> 64x64, RGB |
| `06_grayscale.png` (512x512 L) | [File:Anime girl portrait.jpg](https://commons.wikimedia.org/wiki/File:Anime_girl_portrait.jpg) | Public domain | Artbreeder | 2018 | center-crop to square, LANCZOS resize to 512x512, convert to L |

## Notes

- Original files (as downloaded from upload.wikimedia.org) are kept in `fixtures/sources/`; sha256 of each is in `fixtures/fixtures.json` (`source_sha256`).
- `04_rgba.png` keeps real transparency (alpha channel from the source PNG) so alpha compositing on white can be exercised.
- Transformations are limited to crop/resize/alpha-flatten/mode-conversion; no content edits.
- Commons API returned HTTP 429 on bulk queries during sourcing; the fetch helpers retry with backoff.
