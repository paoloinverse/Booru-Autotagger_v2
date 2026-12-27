"""Tiny hand-made model outputs and tag results for the pure-pipeline tests.

No weights, no real vocabularies: the default ``pytest`` run stays fast and
never touches ``models/``.  Real-shaped decoders live in ``synth_metadata`` /
the ``synthetic_bundles`` fixture.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from booru_dataset_tagger.core.pipeline import ModelOutput, TagResult
from booru_dataset_tagger.core.thresholds import ThresholdArtifacts


def make_output(
    slug: str,
    names: Sequence[str],
    probs: Sequence[float] | np.ndarray,
    categories: Sequence[str] | None = None,
    *,
    artifacts: ThresholdArtifacts | None = None,
    embedding: np.ndarray | None = None,
) -> ModelOutput:
    """A :class:`ModelOutput` with a tiny vocabulary (all ``general`` by default)."""
    if categories is None:
        categories = ["general"] * len(names)
    return ModelOutput(
        slug=slug,
        probs=np.asarray(probs, dtype=np.float32),
        names=list(names),
        categories=np.asarray(categories, dtype=object),
        embedding=embedding,
        artifacts=artifacts,
    )


def make_tag(
    tag: str,
    score: float = 0.9,
    category: str = "general",
    *,
    promoted: bool = False,
    sources: Sequence[str] = ("m",),
) -> TagResult:
    """A :class:`TagResult` for the ordering / filtering tests."""
    return TagResult(
        tag=tag,
        score=score,
        category=category,
        promoted=promoted,
        sources=tuple(sources),
    )
