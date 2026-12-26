"""Tests for the preprocessing recipes (``core/preprocess.py``).

Golden-pixel tests on synthetic images cover the five resize modes, the alpha
policies, the Unicode-safe loader and the animetimm ``preprocess.json``
adapter.  No model weights are needed: the real animetimm ``preprocess.json``
files are exercised only when ``models/<slug>/`` is present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.layout import LayoutAdapter
from booru_dataset_tagger.core.preprocess import (
    ALPHA_COMPOSITE_ON_WHITE,
    ALPHA_DROP,
    RESIZE_MODES,
    LetterboxPreprocessor,
    PadToSquarePreprocessor,
    PreprocessJsonAdapter,
    ResizeThenCenterPadPreprocessor,
    StretchPreprocessor,
    alpha_policy_from_spec,
    build_preprocessor,
    composite_on_white,
    drop_alpha,
    load_image,
    normalise_resize_mode,
    parse_interpolation,
    parse_pad_color,
)

SLUGS = registry.all_slugs()
ANIMETIMM_SLUGS = [
    slug for slug in SLUGS if registry.get(slug).preprocess.resize_mode == "letterbox_pad_to_size"
]


def _solid(size: tuple[int, int], color=(200, 100, 50)) -> Image.Image:
    return Image.new("RGB", size, color)


def _split_image(width: int, height: int) -> Image.Image:
    """Left half red, right half blue."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[:, : width // 2] = (255, 0, 0)
    array[:, width // 2 :] = (0, 0, 255)
    return Image.fromarray(array, "RGB")


def _rgba_image() -> Image.Image:
    image = Image.new("RGBA", (2, 1), (10, 20, 30, 0))  # fully transparent, RGB kept
    image.putpixel((1, 0), (200, 100, 50, 255))  # opaque
    return image


# ---------------------------------------------------------------------------
# Loading (Unicode paths) and alpha
# ---------------------------------------------------------------------------


def test_load_image_is_unicode_safe(tmp_path: Path) -> None:
    source = _solid((5, 4), (10, 20, 30))
    ascii_path = tmp_path / "ascii.png"
    unicode_path = tmp_path / "café_画像_テスト_ñ_Ω.png"
    source.save(ascii_path)
    source.save(unicode_path)

    a = load_image(ascii_path)
    b = load_image(unicode_path)
    assert a.size == b.size == (5, 4)
    assert np.array_equal(np.asarray(a), np.asarray(b))

    # The preprocessors accept a path and read it through the same safe loader.
    pre = build_preprocessor(registry.get("wd-vit-v3"))
    assert np.array_equal(pre(unicode_path), pre(ascii_path))


def test_composite_on_white_flattens_transparency() -> None:
    out = composite_on_white(_rgba_image())
    assert out.mode == "RGB"
    array = np.asarray(out)
    assert tuple(array[0, 0]) == (255, 255, 255)  # transparent pixel -> white
    assert tuple(array[0, 1]) == (200, 100, 50)  # opaque pixel unchanged


def test_composite_on_white_blends_semi_transparent_pixels() -> None:
    image = Image.new("RGBA", (1, 1), (0, 0, 0, 128))
    value = int(np.asarray(composite_on_white(image))[0, 0, 0])
    assert 126 <= value <= 129  # half black over white


def test_drop_alpha_keeps_the_underlying_rgb() -> None:
    out = drop_alpha(_rgba_image())
    array = np.asarray(out)
    assert out.mode == "RGB"
    assert tuple(array[0, 0]) == (10, 20, 30)
    assert tuple(array[0, 1]) == (200, 100, 50)


def test_alpha_policy_is_per_recipe_not_global() -> None:
    drop = [slug for slug in SLUGS if alpha_policy_from_spec(registry.get(slug)) == ALPHA_DROP]
    composite = [
        slug for slug in SLUGS if alpha_policy_from_spec(registry.get(slug)) == ALPHA_COMPOSITE_ON_WHITE
    ]
    assert drop == ["camie-tagger-v2", "cl-tagger-v2"]
    assert len(composite) == 15
    assert len(drop) + len(composite) == 17


def test_rgba_fixture_alpha_through_the_full_preprocessors() -> None:
    transparent = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    wd = build_preprocessor(registry.get("wd-vit-v3"))
    camie = build_preprocessor(registry.get("camie-tagger-v2"))
    cl_v2 = build_preprocessor(registry.get("cl-tagger-v2"))
    assert np.all(wd(transparent) == 255.0)  # composited on white
    assert np.all(camie(transparent) == 0.0)  # alpha dropped -> (0, 0, 0)
    assert np.all(cl_v2(transparent) == 0.0)  # alpha dropped -> (0, 0, 0)


def test_alpha_policy_for_all_17_specs_is_recognised() -> None:
    for slug in SLUGS:
        policy = alpha_policy_from_spec(registry.get(slug))
        assert policy in (ALPHA_COMPOSITE_ON_WHITE, ALPHA_DROP)


# ---------------------------------------------------------------------------
# The five resize modes — golden pixels
# ---------------------------------------------------------------------------


def test_pad_to_square_white_golden() -> None:
    pre = PadToSquarePreprocessor(
        (4, 4), interpolation=Image.BICUBIC, pad_color=(255, 255, 255), alpha=ALPHA_COMPOSITE_ON_WHITE
    )
    image = Image.fromarray(
        np.array(
            [
                [[255, 0, 0], [255, 0, 0], [255, 0, 0], [255, 0, 0]],
                [[0, 255, 0], [0, 255, 0], [0, 255, 0], [0, 255, 0]],
            ],
            dtype=np.uint8,
        ),
        "RGB",
    )
    out = pre(image)
    assert out.shape == (4, 4, 3)
    assert out.dtype == np.float32
    assert np.all(out[0] == 255.0)  # white pad row
    assert np.all(out[1] == (255, 0, 0))  # image row 0
    assert np.all(out[2] == (0, 255, 0))  # image row 1
    assert np.all(out[3] == 255.0)  # white pad row


def test_letterbox_aspect_preserve_golden_camie() -> None:
    pre = LetterboxPreprocessor(
        (4, 4), interpolation=Image.LANCZOS, pad_color=(124, 116, 104), alpha=ALPHA_COMPOSITE_ON_WHITE
    )
    out = pre(_solid((4, 2), (255, 0, 0)))
    assert out.shape == (4, 4, 3)
    assert np.all(out[0] == (124, 116, 104))  # pad row
    assert np.all(out[1] == (255, 0, 0))
    assert np.all(out[2] == (255, 0, 0))
    assert np.all(out[3] == (124, 116, 104))


def test_letterbox_aspect_preserve_uses_int_truncation() -> None:
    pre = LetterboxPreprocessor(
        (4, 4), interpolation=Image.LANCZOS, pad_color=(124, 116, 104), alpha=ALPHA_COMPOSITE_ON_WHITE
    )
    out = pre(_solid((3, 2), (255, 0, 0)))
    # 3x2 -> aspect 1.5 > 1 -> new_w=4, new_h=int(4/1.5)=2 -> pad at y=(4-2)//2=1
    assert np.all(out[0] == (124, 116, 104))
    assert np.all(out[3] == (124, 116, 104))
    assert np.all(out[1] == (255, 0, 0))
    assert np.all(out[2] == (255, 0, 0))


def test_stretch_golden_cl_tagger_v2() -> None:
    pre = StretchPreprocessor((8, 8), interpolation=Image.BICUBIC, alpha=ALPHA_COMPOSITE_ON_WHITE)
    out = pre(_solid((4, 2), (255, 0, 0)))
    assert out.shape == (8, 8, 3)
    assert np.all(out == (255, 0, 0))  # no pad, no aspect preserved

    split = pre(_split_image(4, 2))
    assert split[0, 0, 0] > 200 and split[0, 0, 2] < 60  # left edge is red
    assert split[0, 7, 2] > 200 and split[0, 7, 0] < 60  # right edge is blue, even on the top row


def test_resize_then_center_pad_golden_pixai() -> None:
    pre = ResizeThenCenterPadPreprocessor(
        (8, 8), interpolation=Image.BILINEAR, pad_color=(0, 0, 0), alpha=ALPHA_COMPOSITE_ON_WHITE
    )
    out = pre(_solid((4, 2), (255, 0, 0)))
    # r = min(8/2, 8/4) = 2 -> 8x4 -> pad 4 rows, top = 2
    assert out.shape == (8, 8, 3)
    assert np.all(out[0] == 0.0) and np.all(out[1] == 0.0)
    assert np.all(out[2] == (255, 0, 0)) and np.all(out[5] == (255, 0, 0))
    assert np.all(out[6] == 0.0) and np.all(out[7] == 0.0)


def test_resize_then_center_pad_odd_padding_goes_to_right_and_bottom() -> None:
    pre = ResizeThenCenterPadPreprocessor(
        (8, 8), interpolation=Image.BILINEAR, pad_color=(0, 0, 0), alpha=ALPHA_COMPOSITE_ON_WHITE
    )
    out = pre(_solid((3, 2), (255, 0, 0)))
    # r = min(8/2, 8/3) = 2.6667 -> new_h=5, new_w=8 -> ph=3 -> top=1, bottom=2
    assert np.all(out[0] == 0.0)
    assert np.all(out[1] == (255, 0, 0))
    assert np.all(out[5] == (255, 0, 0))
    assert np.all(out[6] == 0.0) and np.all(out[7] == 0.0)


def test_resize_then_center_pad_matches_torchvision_bilinear_when_torch_is_available() -> None:
    """The pixai resize reproduces torchvision's antialias bilinear filter."""
    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torch.nn.functional")

    rng = np.random.default_rng(7)
    array = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8).astype(np.float32)
    from booru_dataset_tagger.core.preprocess import resize_bilinear_antialias

    out = resize_bilinear_antialias(array, (29, 41))
    tensor = torch.from_numpy(array / 255.0).permute(2, 0, 1)[None]
    ref = functional.interpolate(
        tensor, size=(29, 41), mode="bilinear", align_corners=False, antialias=True
    )[0].permute(1, 2, 0).numpy() * 255.0
    assert out.shape == (29, 41, 3)
    assert float(np.abs(out - ref).max()) < 1e-3


# ---------------------------------------------------------------------------
# preprocess.json (animetimm)
# ---------------------------------------------------------------------------


def _synthetic_preprocess_json(pad: int = 8, size: int = 4, mean=(0.5, 0.5, 0.5)) -> dict:
    return {
        "test": [
            {
                "type": "pad_to_size",
                "size": [pad, pad],
                "interpolation": "bilinear",
                "background_color": "white",
            },
            {
                "type": "resize",
                "size": size,
                "interpolation": "bicubic",
                "max_size": None,
                "antialias": True,
            },
            {"type": "center_crop", "size": [size, size]},
            {"type": "maybe_to_tensor"},
            {"type": "normalize", "mean": list(mean), "std": [0.5, 0.5, 0.5]},
        ]
    }


def test_preprocess_json_adapter_golden() -> None:
    adapter = PreprocessJsonAdapter.from_dict(_synthetic_preprocess_json(8, 4))
    assert adapter.target_size == (4, 4)
    assert adapter.mean == (0.5, 0.5, 0.5)
    assert adapter.std == (0.5, 0.5, 0.5)
    assert adapter.interpolation == "bicubic"
    assert adapter.pad_color == "white"
    assert adapter.unknown_ops == []

    out = adapter(_solid((8, 4), (255, 0, 0)))
    assert out.shape == (4, 4, 3)
    assert out.dtype == np.float32
    # the white letterbox band is visible at the top and bottom after the resize
    assert out[0, 0].min() > 150.0
    assert out[2, 2, 0] > 200.0 and out[2, 2, 1] < 60.0 and out[2, 2, 2] < 60.0


def test_preprocess_json_is_parsed_not_hardcoded() -> None:
    small = PreprocessJsonAdapter.from_dict(_synthetic_preprocess_json(8, 4))
    large = PreprocessJsonAdapter.from_dict(_synthetic_preprocess_json(16, 8))
    assert small.target_size == (4, 4)
    assert large.target_size == (8, 8)
    assert small(_solid((8, 4))).shape == (4, 4, 3)
    assert large(_solid((8, 4))).shape == (8, 8, 3)


def test_preprocess_json_from_file_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "preprocess.json"
    path.write_text(json.dumps(_synthetic_preprocess_json(8, 4)), encoding="utf-8")
    adapter = PreprocessJsonAdapter.from_file(path)
    assert adapter.target_size == (4, 4)
    assert adapter.source == str(path)

    with pytest.raises(FileNotFoundError):
        PreprocessJsonAdapter.from_file(tmp_path / "missing.json")


def test_preprocess_json_unknown_ops_are_recorded_and_skipped() -> None:
    data = {"test": [{"type": "pad_to_size", "size": [4, 4]}, {"type": "warp_galaxy"}]}
    adapter = PreprocessJsonAdapter.from_dict(data)
    assert adapter.unknown_ops == ["warp_galaxy"]
    assert adapter(_solid((2, 2))).shape == (4, 4, 3)


def test_preprocess_json_validation_against_the_spec_card() -> None:
    spec = registry.get("animetimm-caformer-b36")  # target 384, bicubic, white, ImageNet

    bad_target = _synthetic_preprocess_json(8, 4)
    with pytest.raises(ValueError, match="target size"):
        PreprocessJsonAdapter.from_dict(bad_target, spec=spec)

    bad_mean = _synthetic_preprocess_json(384, 384, mean=(0.1, 0.1, 0.1))
    bad_mean["test"][0]["size"] = [512, 512]
    with pytest.raises(ValueError, match="normalize"):
        PreprocessJsonAdapter.from_dict(bad_mean, spec=spec)

    good = _synthetic_preprocess_json(512, 384, mean=spec.preprocess.mean)
    good["test"][4]["std"] = list(spec.preprocess.std)
    adapter = PreprocessJsonAdapter.from_dict(good, spec=spec)
    assert adapter.target_size == (384, 384)


def test_preprocess_json_falls_back_to_val_pre_when_test_is_missing() -> None:
    data = _synthetic_preprocess_json(8, 4)
    data["val"] = data.pop("test")
    adapter = PreprocessJsonAdapter.from_dict(data)
    assert adapter.target_size == (4, 4)


@pytest.mark.parametrize("slug", ANIMETIMM_SLUGS)
def test_real_animetimm_preprocess_json_matches_the_card(slug: str) -> None:
    local_dir = paths.default_model_dir() / slug
    if not (local_dir / "preprocess.json").is_file():
        pytest.skip(f"models/{slug}/preprocess.json not present")
    spec = registry.get(slug)
    pre = build_preprocessor(spec, local_dir)
    assert isinstance(pre, PreprocessJsonAdapter)
    assert pre.target_size == tuple(spec.preprocess.target_size)
    assert pre.mean == tuple(spec.preprocess.mean)
    assert pre.std == tuple(spec.preprocess.std)
    out = pre(_solid((40, 20), (255, 0, 0)))
    assert out.shape == (spec.preprocess.target_size[0], spec.preprocess.target_size[1], 3)


# ---------------------------------------------------------------------------
# Builder + card parsing over all 17 models
# ---------------------------------------------------------------------------


def test_resize_mode_counts_match_the_seven_measured_recipes() -> None:
    counts: dict[str, int] = {}
    for slug in SLUGS:
        mode = normalise_resize_mode(registry.get(slug).preprocess.resize_mode)
        assert mode in RESIZE_MODES
        counts[mode] = counts.get(mode, 0) + 1
    assert counts == {
        "letterbox_pad_to_size": 6,
        "pad_to_square_white": 8,
        "letterbox_aspect_preserve": 1,
        "stretch": 1,
        "resize_then_center_pad": 1,
    }


def test_interpolation_and_pad_colour_parse_for_all_17_specs() -> None:
    for slug in SLUGS:
        spec = registry.get(slug)
        assert parse_interpolation(spec.preprocess.interpolation) in {
            Image.NEAREST,
            Image.BILINEAR,
            Image.BICUBIC,
            Image.BOX,
            Image.HAMMING,
            Image.LANCZOS,
        }
        parse_pad_color(spec.preprocess.pad_color)


def test_parse_pad_color_variants() -> None:
    assert parse_pad_color("white") == (255, 255, 255)
    assert parse_pad_color("(124, 116, 104)") == (124, 116, 104)
    assert parse_pad_color("0 (black; pad value 0 after to_tensor)") == (0, 0, 0)
    assert parse_pad_color(None) == (255, 255, 255)
    with pytest.raises(ValueError):
        parse_pad_color("not-a-colour-42")


@pytest.mark.parametrize("slug", SLUGS)
def test_build_preprocessor_for_every_slug(slug: str) -> None:
    spec = registry.get(slug)
    local_dir = paths.default_model_dir() / slug
    if spec.preprocess.resize_mode == "letterbox_pad_to_size" and not (
        local_dir / "preprocess.json"
    ).is_file():
        pytest.skip(f"models/{slug}/preprocess.json not present")
    pre = build_preprocessor(spec, local_dir if local_dir.is_dir() else None)
    assert pre.target_size == tuple(spec.preprocess.target_size)
    out = pre(_solid((32, 16), (200, 100, 50)))
    height, width = spec.preprocess.target_size
    assert out.shape == (height, width, 3)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 255.0


def test_build_preprocessor_requires_the_model_dir_for_animetimm() -> None:
    spec = registry.get("animetimm-caformer-b36")
    with pytest.raises(ValueError, match="preprocess.json"):
        build_preprocessor(spec)


def test_preprocessor_output_feeds_the_layout_adapter() -> None:
    spec = registry.get("wd-vit-v3")
    pre = build_preprocessor(spec)
    layout = LayoutAdapter.from_spec(spec)
    out = layout.apply(pre(_solid((16, 16), (255, 255, 255))))
    assert out.shape == (448, 448, 3)  # WD v3 is NHWC
    assert np.all(out == 255.0)


def test_preprocessing_uses_no_opencv_or_imgutils() -> None:
    for slug in ("wd-vit-v3", "camie-tagger-v2", "cl-tagger-v2", "pixai-tagger-v1"):
        build_preprocessor(registry.get(slug))(_solid((8, 8)))
    assert "cv2" not in sys.modules
    assert "imgutils" not in sys.modules
    assert "dghs_imgutils" not in sys.modules
