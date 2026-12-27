#!/usr/bin/env python3
"""Pipeline check: replay the recorded probability matrices through core.pipeline.

For each of the 17 slugs the script reads the handoff's recorded
``reports/outputs/<slug>.npy`` (``[6, n_classes]`` float32 **probabilities**,
rows in ``fixtures/fixtures.json`` order) and ``<slug>.json`` (the recorded
top-50 per fixture), builds the decoder from the model metadata in
``models/<slug>/`` (``decoders.build_decoder`` — **no weights are loaded**),
decodes each row with ``apply_sigmoid=False`` (the matrices are already
probabilities), runs :func:`core.pipeline.run_pipeline` with a neutral request
(no positives/negatives, all categories, static threshold 0.0, no tag cap),
and compares the top-50 by score against the recorded top-50 (same set of
names, |Δ| ≤ 1e-4; ties broken by vocabulary index).

The handoff directory is read-only evidence; the script never writes to it.

Usage::

    python scripts/pipeline_check.py
    python scripts/pipeline_check.py --models models --handoff booru_taggers_abstraction_layer_handoff
    python scripts/pipeline_check.py --slug wd-vit-v3

Exit code: 0 iff every selected model (all 17 by default) reproduces the
recorded top-50 for all 6 fixtures; 1 otherwise (a model whose metadata is
absent is reported and skipped, and counts as not matched).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.decoders import build_decoder
from booru_dataset_tagger.core.pipeline import (
    ModelOutput,
    PredictOptions,
    TagResult,
    run_pipeline,
)

DEFAULT_HANDOFF = ROOT / "booru_taggers_abstraction_layer_handoff"
TOP_N = 50
TOLERANCE = 1e-4


def load_fixture_names(handoff: Path) -> list[str]:
    """Read the fixture order from ``fixtures/fixtures.json`` (read-only)."""
    path = handoff / "fixtures" / "fixtures.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of fixtures")
    return [str(item["name"]) for item in data]


def neutral_request() -> PredictOptions:
    """The neutral request: no lists, all categories, threshold 0.0, no cap."""
    return PredictOptions(
        user_thresholds=None,
        per_tag_layers=None,
        mcut=False,
        enabled_categories=None,
        max_tags=None,
        positives=(),
        negatives=(),
        immune_negatives=False,
        immune_positives=False,
        static_threshold=0.0,
    )


def top_n_by_score(
    tags: list[TagResult], names: list[str], limit: int = TOP_N
) -> list[TagResult]:
    """Sort by descending score, ties broken by vocabulary index, take *limit*."""
    index_of = {name: index for index, name in enumerate(names)}
    ordered = sorted(
        tags,
        key=lambda tag: (-tag.score, index_of.get(tag.tag, len(index_of))),
    )
    return ordered[:limit]


def compare_top50(
    tags: list[TagResult],
    names: list[str],
    recorded_top50: list[list[object]],
    tolerance: float = TOLERANCE,
) -> tuple[bool, float, str]:
    """Compare our top-50 with the recorded ``[[tag, score], ...]`` list."""
    got = top_n_by_score(tags, names)
    want_names = [str(pair[0]) for pair in recorded_top50]
    want_scores = {str(pair[0]): float(pair[1]) for pair in recorded_top50}
    got_names = [tag.tag for tag in got]

    if len(recorded_top50) != TOP_N:
        return False, float("inf"), f"recorded top50 has {len(recorded_top50)} entries, expected {TOP_N}"
    if len(got) != TOP_N:
        return False, float("inf"), f"pipeline emitted {len(got)} tags for top-{TOP_N}"
    missing = sorted(set(want_names) - set(got_names))
    extra = sorted(set(got_names) - set(want_names))
    if missing or extra:
        detail = f"set mismatch: missing={missing[:5]} extra={extra[:5]}"
        return False, float("inf"), detail

    max_delta = 0.0
    for tag in got:
        max_delta = max(max_delta, abs(tag.score - want_scores[tag.tag]))

    if got_names != want_names:
        for rank, (got_name, want_name) in enumerate(zip(got_names, want_names)):
            if got_name != want_name:
                detail = (
                    f"order mismatch at rank {rank}: got {got_name!r} "
                    f"({want_scores.get(got_name)}), recorded {want_name!r}"
                )
                return False, max_delta, detail
    if max_delta > tolerance:
        worst = max(got, key=lambda tag: abs(tag.score - want_scores[tag.tag]))
        detail = (
            f"score mismatch: {worst.tag!r} got {worst.score:.9g}, "
            f"recorded {want_scores[worst.tag]:.9g} (|Δ| {max_delta:.3g} > {tolerance:g})"
        )
        return False, max_delta, detail
    return True, max_delta, ""


@dataclass
class ModelCheck:
    slug: str
    status: str  # "OK" | "SKIP" | "FAIL"
    matched: int = 0
    total: int = 0
    max_delta: float = 0.0
    detail: str = ""


def check_model(
    slug: str,
    models_root: Path,
    handoff: Path,
    fixture_names: list[str],
    tolerance: float = TOLERANCE,
) -> ModelCheck:
    """Run the recorded matrices of one model through the pipeline."""
    spec = registry.get(slug)
    model_dir = models_root / slug
    metadata_path = model_dir / spec.tags.file
    if not metadata_path.is_file():
        return ModelCheck(
            slug=slug,
            status="SKIP",
            total=len(fixture_names),
            detail=f"metadata not found: {metadata_path}",
        )

    try:
        decoder = build_decoder(spec, model_dir)
    except Exception as exc:  # noqa: BLE001 - report the metadata error, keep going
        return ModelCheck(
            slug=slug,
            status="FAIL",
            total=len(fixture_names),
            detail=f"decoder error: {exc}",
        )

    npy_path = handoff / "reports" / "outputs" / f"{slug}.npy"
    json_path = handoff / "reports" / "outputs" / f"{slug}.json"
    if not npy_path.is_file() or not json_path.is_file():
        return ModelCheck(
            slug=slug,
            status="FAIL",
            total=len(fixture_names),
            detail=f"recorded output missing: {npy_path.name} / {json_path.name}",
        )

    try:
        matrix = np.load(npy_path)
        recorded = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return ModelCheck(
            slug=slug,
            status="FAIL",
            total=len(fixture_names),
            detail=f"cannot read the recorded output: {exc}",
        )

    n_tags = len(decoder.names)
    if matrix.shape != (len(fixture_names), n_tags):
        return ModelCheck(
            slug=slug,
            status="FAIL",
            total=len(fixture_names),
            detail=(
                f"recorded matrix shape {matrix.shape} != ({len(fixture_names)}, {n_tags})"
            ),
        )

    artifacts = decoder.threshold_artifacts()
    request = neutral_request()
    matched = 0
    max_delta = 0.0
    details: list[str] = []
    for row, fixture_name in enumerate(fixture_names):
        probabilities = decoder.decode(matrix[row : row + 1], apply_sigmoid=False)[0]
        output = ModelOutput(
            slug=slug,
            probs=probabilities,
            names=decoder.names,
            categories=decoder.categories,
            artifacts=artifacts,
        )
        tags = run_pipeline({slug: output}, request)
        recorded_fixture = recorded.get("fixtures", {}).get(fixture_name)
        if not isinstance(recorded_fixture, dict) or "top50" not in recorded_fixture:
            details.append(f"{fixture_name}: recorded top50 missing")
            continue
        ok, delta, detail = compare_top50(
            tags, decoder.names, recorded_fixture["top50"], tolerance
        )
        if np.isfinite(delta):
            max_delta = max(max_delta, delta)
        if ok:
            matched += 1
        else:
            details.append(f"{fixture_name}: {detail}")

    status = "OK" if matched == len(fixture_names) else "FAIL"
    return ModelCheck(
        slug=slug,
        status=status,
        matched=matched,
        total=len(fixture_names),
        max_delta=max_delta,
        detail="; ".join(details),
    )


def format_result(result: ModelCheck) -> str:
    if result.status == "SKIP":
        return f"{result.slug:<34s} SKIP  {result.detail}"
    line = (
        f"{result.slug:<34s} {result.matched}/{result.total} fixtures  "
        f"max |Δ| {result.max_delta:.2e}  top-50 match {result.matched}/{result.total}  "
        f"{result.status}"
    )
    if result.status == "FAIL" and result.detail:
        line += f"  — {result.detail}"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        type=Path,
        default=None,
        help="model store root (default: the workspace models/ directory)",
    )
    parser.add_argument(
        "--handoff",
        type=Path,
        default=DEFAULT_HANDOFF,
        help="the read-only handoff directory",
    )
    parser.add_argument(
        "--slug",
        action="append",
        default=None,
        help="check only this slug (repeatable; default: all 17)",
    )
    args = parser.parse_args(argv)

    models_root = args.models if args.models is not None else paths.default_model_dir()
    handoff = args.handoff
    slugs = list(args.slug) if args.slug else list(registry.all_slugs())
    unknown = [slug for slug in slugs if slug not in registry.MODEL_REGISTRY]
    if unknown:
        print(f"pipeline_check: unknown slug(s): {unknown}", file=sys.stderr)
        return 2

    fixture_names = load_fixture_names(handoff)
    results: list[ModelCheck] = []
    for slug in slugs:
        result = check_model(slug, models_root, handoff, fixture_names)
        results.append(result)
        print(format_result(result))

    matched_models = sum(1 for result in results if result.status == "OK")
    skipped = sum(1 for result in results if result.status == "SKIP")
    matched_fixtures = sum(result.matched for result in results)
    total_fixtures = sum(result.total for result in results)
    print(
        f"pipeline_check: {matched_models}/{len(results)} models, "
        f"{matched_fixtures}/{total_fixtures} fixtures reproduced "
        f"(top-50 names + scores, |Δ| ≤ {TOLERANCE:g})"
        + (f", {skipped} skipped" if skipped else "")
    )
    return 0 if matched_models == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
