"""Tests for the layout adapter (``core/layout.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.layout import LayoutAdapter

SLUGS = registry.all_slugs()
WD_V3_SLUGS = [
    "wd-convnext-v3",
    "wd-eva02-large-v3",
    "wd-swinv2-v3",
    "wd-vit-large-v3",
    "wd-vit-v3",
]


def _sample() -> np.ndarray:
    """A 1x2 HWC image: pixel 0 = (10, 20, 30), pixel 1 = (40, 50, 60)."""
    return np.array([[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]], dtype=np.float32)


def test_only_the_wd_v3_family_is_nhwc_and_the_other_12_are_nchw() -> None:
    nhwc = sorted(slug for slug in SLUGS if LayoutAdapter.from_spec(registry.get(slug)).layout == "NHWC")
    nchw = sorted(slug for slug in SLUGS if LayoutAdapter.from_spec(registry.get(slug)).layout == "NCHW")
    assert nhwc == WD_V3_SLUGS
    assert len(nchw) == 12
    assert len(nhwc) + len(nchw) == 17
    assert set(nhwc) | set(nchw) == set(SLUGS)


@pytest.mark.parametrize("slug", SLUGS)
def test_from_spec_mirrors_the_spec_card(slug: str) -> None:
    spec = registry.get(slug)
    adapter = LayoutAdapter.from_spec(spec)
    assert adapter.layout == spec.input_layout
    assert adapter.channel_order == spec.preprocess.channel_order
    assert adapter.scale == spec.preprocess.scale
    assert tuple(adapter.mean or ()) == tuple(spec.preprocess.mean)
    assert tuple(adapter.std or ()) == tuple(spec.preprocess.std)


@pytest.mark.parametrize("slug", SLUGS)
def test_apply_shape_matches_the_card_layout(slug: str) -> None:
    spec = registry.get(slug)
    adapter = LayoutAdapter.from_spec(spec)
    out = adapter.apply(_sample())
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    if adapter.layout == "NCHW":
        assert out.shape == (3, 1, 2)
    else:
        assert out.shape == (1, 2, 3)


def test_nchw_rgb_scale_0_255_keeps_raw_pixels() -> None:
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,255]")
    out = adapter.apply(_sample())
    assert out.shape == (3, 1, 2)
    assert out[0, 0].tolist() == [10.0, 40.0]
    assert out[1, 0].tolist() == [20.0, 50.0]
    assert out[2, 0].tolist() == [30.0, 60.0]


def test_nhwc_keeps_hwc_order() -> None:
    adapter = LayoutAdapter(layout="NHWC", channel_order="RGB", scale="[0,255]")
    out = adapter.apply(_sample())
    assert out.shape == (1, 2, 3)
    assert out[0, 0].tolist() == [10.0, 20.0, 30.0]


def test_bgr_reverses_the_channel_axis() -> None:
    adapter = LayoutAdapter(layout="NCHW", channel_order="BGR", scale="[0,255]")
    out = adapter.apply(_sample())
    # RGB (10, 20, 30) -> BGR (30, 20, 10)
    assert out[:, 0, 0].tolist() == [30.0, 20.0, 10.0]


def test_scale_0_1_divides_by_255() -> None:
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,1]")
    out = adapter.apply(_sample())
    assert out[0, 0, 0] == pytest.approx(10.0 / 255.0, abs=1e-6)
    assert out[2, 0, 1] == pytest.approx(60.0 / 255.0, abs=1e-6)


def test_scale_minus_1_1_with_mean_std_0_5() -> None:
    adapter = LayoutAdapter(
        layout="NCHW", channel_order="BGR", scale="[-1,1]", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
    )
    out = adapter.apply(_sample())
    # pixel 0 BGR = (30, 20, 10): (30/255 - 0.5)/0.5
    assert out[0, 0, 0] == pytest.approx((30.0 / 255.0 - 0.5) / 0.5, abs=1e-6)
    assert out[1, 0, 0] == pytest.approx((20.0 / 255.0 - 0.5) / 0.5, abs=1e-6)
    assert out[2, 0, 0] == pytest.approx((10.0 / 255.0 - 0.5) / 0.5, abs=1e-6)


def test_per_channel_mean_std() -> None:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,1]", mean=mean, std=std)
    out = adapter.apply(_sample())
    for channel in range(3):
        expected = (np.float32([10.0, 20.0, 30.0][channel]) / np.float32(255.0) - np.float32(mean[channel])) / np.float32(std[channel])
        assert out[channel, 0, 0] == pytest.approx(float(expected), abs=1e-5)


def test_single_value_mean_std_broadcast() -> None:
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,1]", mean=(0.5,), std=(0.5,))
    out = adapter.apply(_sample())
    for channel in range(3):
        value = [10.0, 20.0, 30.0][channel]
        assert out[channel, 0, 0] == pytest.approx((value / 255.0 - 0.5) / 0.5, abs=1e-6)


def test_scale_minus_1_1_without_mean_std_maps_0_255_to_minus1_1() -> None:
    adapter = LayoutAdapter(layout="NHWC", channel_order="RGB", scale="[-1,1]")
    out = adapter.apply(np.array([[[0.0, 127.5, 255.0]]], dtype=np.float32))
    assert out[0, 0].tolist() == pytest.approx([-1.0, 0.0, 1.0], abs=1e-6)


def test_batch_input_is_transposed_per_sample() -> None:
    batch = np.stack([_sample(), _sample() * 2.0])
    nchw = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,255]").apply(batch)
    assert nchw.shape == (2, 3, 1, 2)
    assert nchw[1, 0, 0].tolist() == [20.0, 80.0]
    nhwc = LayoutAdapter(layout="NHWC", channel_order="RGB", scale="[0,255]").apply(batch)
    assert nhwc.shape == (2, 1, 2, 3)
    assert nhwc[1, 0, 0].tolist() == [20.0, 40.0, 60.0]


def test_apply_does_not_modify_the_input() -> None:
    array = _sample()
    before = array.copy()
    LayoutAdapter(layout="NCHW", channel_order="BGR", scale="[0,1]").apply(array)
    assert np.array_equal(array, before)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layout": "NCHW", "channel_order": "RGB", "scale": "[0,1]", "mean": (0.5, 0.5, 0.5)},
        {"layout": "NCHW", "channel_order": "RGB", "scale": "[0,1]", "mean": (0.5, 0.5), "std": (0.5, 0.5)},
        {"layout": "NCHW", "channel_order": "RGB", "scale": "[0,1]", "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5)},
    ],
)
def test_invalid_mean_std_combinations_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LayoutAdapter(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layout": "CHWN", "channel_order": "RGB", "scale": "[0,1]"},
        {"layout": "NCHW", "channel_order": "XYZ", "scale": "[0,1]"},
        {"layout": "NCHW", "channel_order": "RGB", "scale": "[-2,2]"},
    ],
)
def test_invalid_fields_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LayoutAdapter(**kwargs)


def test_apply_rejects_wrong_shapes() -> None:
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,1]")
    with pytest.raises(ValueError):
        adapter.apply(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        adapter.apply(np.zeros((4, 4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        adapter.apply(np.zeros((1, 1, 4, 4, 3), dtype=np.float32))
