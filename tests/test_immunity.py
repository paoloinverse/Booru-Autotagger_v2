"""Immunity tests: D-001 nearest ancestor-or-self flags and their pipeline effect."""

from __future__ import annotations

from pathlib import Path

import pytest
from pipeline_helpers import make_output

from booru_dataset_tagger.core.pipeline import (
    ImmunityFlags,
    PredictOptions,
    effective_flags,
    run_pipeline,
)


def test_default_is_both_false() -> None:
    assert effective_flags("sub/dir/img.png", {}) == ImmunityFlags(False, False)
    assert effective_flags("sub/dir/img.png", None) == ImmunityFlags(False, False)
    assert ImmunityFlags() == ImmunityFlags(False, False)


def test_folder_inheritance() -> None:
    immunity = {"sub": {"immune_negatives": True, "immune_positives": False}}
    assert effective_flags("sub/dir/img.png", immunity) == ImmunityFlags(True, False)
    assert effective_flags("sub/img.png", immunity) == ImmunityFlags(True, False)
    assert effective_flags("other/img.png", immunity) == ImmunityFlags(False, False)
    # the folder node itself is immune too
    assert effective_flags("sub/dir", immunity) == ImmunityFlags(True, False)


def test_child_overrides_its_folder() -> None:
    immunity = {
        "sub": {"immune_negatives": True, "immune_positives": False},
        "sub/dir/img.png": {"immune_negatives": False, "immune_positives": True},
    }
    assert effective_flags("sub/dir/img.png", immunity) == ImmunityFlags(False, True)
    assert effective_flags("sub/dir/other.png", immunity) == ImmunityFlags(True, False)
    assert effective_flags("sub/other.png", immunity) == ImmunityFlags(True, False)


def test_nearest_ancestor_wins_for_each_flag_independently() -> None:
    immunity = {
        "sub": {"immune_negatives": True},
        "sub/dir": {"immune_positives": True},
        "sub/dir/deep": {"immune_negatives": False},
    }
    # negatives: the nearest entry that sets it is sub/dir/deep -> False
    # positives: sub/dir sets it -> True
    assert effective_flags("sub/dir/deep/img.png", immunity) == ImmunityFlags(False, True)
    assert effective_flags("sub/dir/img.png", immunity) == ImmunityFlags(True, True)
    assert effective_flags("sub/img.png", immunity) == ImmunityFlags(True, False)


def test_nearest_ancestor_with_both_keys_overrides_the_folder() -> None:
    immunity = {
        "sub": {"immune_negatives": True, "immune_positives": True},
        "sub/dir": {"immune_negatives": False, "immune_positives": False},
    }
    assert effective_flags("sub/dir/img.png", immunity) == ImmunityFlags(False, False)
    assert effective_flags("sub/img.png", immunity) == ImmunityFlags(True, True)


def test_root_key_applies_to_everything() -> None:
    for root_key in (".", ""):
        immunity = {root_key: {"immune_negatives": True}}
        assert effective_flags("img.png", immunity) == ImmunityFlags(True, False)
        assert effective_flags("a/b/img.png", immunity) == ImmunityFlags(True, False)


def test_path_and_str_and_separator_normalisation() -> None:
    immunity = {"sub/dir": {"immune_negatives": True, "immune_positives": True}}
    for path in (
        "sub/dir/img.png",
        Path("sub/dir/img.png"),
        "./sub/dir/img.png",
        "sub//dir/./img.png",
        "sub\\dir\\img.png",
        Path("sub") / "dir" / "img.png",
    ):
        assert effective_flags(path, immunity) == ImmunityFlags(True, True), path
    # map keys are normalised too (POSIX-style keys are the stored form)
    assert effective_flags("sub/dir/img.png", {"sub\\dir": {"immune_negatives": True}}) == (
        ImmunityFlags(True, False)
    )
    assert effective_flags("sub/dir/img.png", {"./sub/dir/": {"immune_negatives": True}}) == (
        ImmunityFlags(True, False)
    )


def test_absolute_path_needs_root() -> None:
    immunity = {"sub": {"immune_negatives": True}}
    with pytest.raises(ValueError, match="absolute path needs root"):
        effective_flags("/data/ds/sub/img.png", immunity)
    assert effective_flags("/data/ds/sub/img.png", immunity, root="/data/ds") == ImmunityFlags(
        True, False
    )
    assert effective_flags(Path("/data/ds/sub/img.png"), immunity, root=Path("/data/ds")) == (
        ImmunityFlags(True, False)
    )
    assert effective_flags("/data/ds", immunity, root="/data/ds") == ImmunityFlags(False, False)
    with pytest.raises(ValueError, match="not inside root"):
        effective_flags("/other/ds/sub/img.png", immunity, root="/data/ds")


def test_absolute_map_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="must be relative"):
        effective_flags("sub/img.png", {"/sub": {"immune_negatives": True}})


def test_paths_escaping_the_root_are_rejected() -> None:
    with pytest.raises(ValueError, match="escapes the dataset root"):
        effective_flags("../outside/img.png", {})
    with pytest.raises(ValueError, match="escapes the dataset root"):
        effective_flags("sub/../../outside/img.png", {})


def test_malformed_entry_raises() -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        effective_flags("sub/img.png", {"sub": True})  # type: ignore[dict-item]


def test_run_pipeline_uses_the_resolved_flags() -> None:
    model = make_output("m", ["watermark", "1girl"], [0.8, 0.9])
    immunity = {
        "sub": {"immune_negatives": True, "immune_positives": True},
        "sub/keep": {"immune_negatives": False, "immune_positives": False},
    }
    flags = effective_flags("sub/other/img.png", immunity)
    request = PredictOptions(
        positives=[("1girl", 0.5)],
        negatives=["water"],
        immune_negatives=flags.immune_negatives,
        immune_positives=flags.immune_positives,
        max_tags=None,
    )
    # immune to both: the negative filter is skipped and promotion is skipped
    tags = {tag.tag: tag for tag in run_pipeline({"m": model}, request)}
    assert set(tags) == {"watermark", "1girl"}
    assert tags["watermark"].promoted is False
    assert tags["1girl"].promoted is False
    assert tags["1girl"].score == pytest.approx(0.9, abs=1e-7)

    # the child opting back in: negatives apply and promotion is applied
    flags = effective_flags("sub/keep/img.png", immunity)
    request = PredictOptions(
        positives=[("1girl", 0.5)],
        negatives=["water"],
        immune_negatives=flags.immune_negatives,
        immune_positives=flags.immune_positives,
        max_tags=None,
    )
    tags = run_pipeline({"m": model}, request)
    assert [tag.tag for tag in tags] == ["1girl"]
    assert tags[0].promoted is True
    assert tags[0].score > 0.9
