#!/usr/bin/env python3
"""Load each available model, run one fixture, print the tensor shape and the top-1 tag.

Usage::

    python scripts/load_check.py --slug wd-vit-v3
    python scripts/load_check.py --slug wd-vit-v3 --slug camie-tagger-v2
    python scripts/load_check.py --group A
    python scripts/load_check.py --all

``--all`` runs **one subprocess per model** (the sandbox enforces
``RLIMIT_CPU = 600 s`` per process: loading a giant costs ~56–59 CPU-s and one
image 89–110 CPU-s, pixai 154.7 CPU-s), so a model that exhausts its CPU
budget cannot take the rest of the run down with it.  The per-model timeout is
600 s wall, 1800 s for the slugs whose measured cost is ≥ 80 CPU-s/image.

For each slug the script builds the pieces of subplan 05 exactly as the
application will:

1. the preprocessor from the spec card (``core.preprocess.build_preprocessor``;
   animetimm reads its ``preprocess.json`` from the model directory),
2. the layout adapter from the spec card (``core.layout.LayoutAdapter``),
3. the backend from ``spec.loader.framework`` (``core.backends.factory``),
4. the fixture image through the Unicode-safe loader, then ``predict_batch``.

Exit code: 0 iff every selected, ready model loaded and ran the fixture.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import paths  # noqa: E402
from booru_dataset_tagger.core import registry  # noqa: E402
from booru_dataset_tagger.core.backends import create_backend  # noqa: E402
from booru_dataset_tagger.core.layout import LayoutAdapter  # noqa: E402
from booru_dataset_tagger.core.model_specs import ModelSpec  # noqa: E402
from booru_dataset_tagger.core.model_store import ModelStatus, ModelStore  # noqa: E402
from booru_dataset_tagger.core.preprocess import build_preprocessor, load_image  # noqa: E402

DEFAULT_FIXTURE = (
    ROOT
    / "booru_taggers_abstraction_layer_handoff"
    / "fixtures"
    / "images"
    / "01_portrait.png"
)

BASE_TIMEOUT_SECONDS = 600
HUGE_TIMEOUT_SECONDS = 1800
HUGE_CPU_SECONDS_PER_IMAGE = 80.0


def _cpu_seconds() -> float:
    """Process CPU time (user + sys) in seconds."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def read_tag_names(spec: ModelSpec, local_dir: Path) -> list[str]:
    """Read the tag vocabulary in output order.

    A minimal reader for this script's top-1 print; the full decoders (names +
    categories + rating indices) arrive with subplan 06.
    """
    path = Path(local_dir) / spec.tags.file
    fmt = spec.tags.format.lower()
    if fmt.startswith("csv"):
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [row["name"] for row in csv.DictReader(handle)]
    data = json.loads(path.read_text(encoding="utf-8"))
    if "config.tags" in fmt:  # pixai: config.json tags[]
        return [str(tag) for tag in data["tags"]]
    if "dataset_info" in fmt:  # camie: dataset_info.tag_mapping.idx_to_tag
        idx_to_tag = data["dataset_info"]["tag_mapping"]["idx_to_tag"]
        return [str(idx_to_tag[str(index)]) for index in range(len(idx_to_tag))]
    if "idx -> {tag" in fmt:  # cl-tagger: {"0": {"tag": ..., "category": ...}}
        return [str(data[str(index)]["tag"]) for index in range(len(data))]
    if "idx_to_tag" in fmt:  # cl-tagger-v2: model_vocabulary.json
        idx_to_tag = data["idx_to_tag"]
        return [str(idx_to_tag[str(index)]) for index in range(len(idx_to_tag))]
    raise ValueError(f"{spec.slug}: unsupported tag metadata format {spec.tags.format!r}")


def run_one(slug: str, models_root: Path, fixture: Path, threads: int) -> int:
    """Load one model, run the fixture, print one line. Returns 0 on success."""
    spec = registry.get(slug)
    local_dir = models_root / slug
    if not local_dir.is_dir():
        print(f"{slug}: model directory not found: {local_dir}")
        return 1

    cpu_start = _cpu_seconds()
    started = time.perf_counter()
    preprocessor = build_preprocessor(spec, local_dir)
    layout = LayoutAdapter.from_spec(spec)
    backend = create_backend(spec, threads=threads)
    backend.load(local_dir, spec)
    load_seconds = time.perf_counter() - started
    cpu_after_load = _cpu_seconds()

    image = load_image(fixture)
    tensor = layout.apply(preprocessor(image))
    batch = tensor[None, ...]

    infer_started = time.perf_counter()
    scores = backend.predict_batch(batch)
    infer_seconds = time.perf_counter() - infer_started
    cpu_end = _cpu_seconds()
    backend.close()

    if scores.shape != (1, spec.n_classes) or scores.dtype != "float32":
        print(f"{slug}: unexpected output {scores.shape} {scores.dtype} (expected (1, {spec.n_classes}) float32)")
        return 1

    row = scores[0]
    top_index = int(row.argmax())
    raw_top = float(row[top_index])
    prob_top = raw_top if spec.output_kind == "probs" else _sigmoid(raw_top)
    try:
        names = read_tag_names(spec, local_dir)
        top_name = names[top_index] if len(names) == spec.n_classes else f"<index {top_index}>"
    except Exception as exc:  # pragma: no cover - defensive: the print must not fail the load check
        top_name = f"<index {top_index}>"
        print(f"{slug}: tag-name lookup failed: {type(exc).__name__}: {exc}")

    print(
        f"{slug}: input {list(batch.shape)} -> output {list(scores.shape)} float32; "
        f"top1 {top_name} {prob_top:.6f} (index {top_index}, raw {raw_top:.4f}); "
        f"load {load_seconds:.1f}s infer {infer_seconds:.1f}s "
        f"cpu {cpu_end - cpu_start:.1f}s (load {cpu_after_load - cpu_start:.1f}s)"
    )
    return 0


def _timeout_for(slug: str) -> int:
    spec = registry.get(slug)
    if spec.runtime.cpu_seconds_per_image >= HUGE_CPU_SECONDS_PER_IMAGE:
        return HUGE_TIMEOUT_SECONDS
    return BASE_TIMEOUT_SECONDS


def _child_command(slug: str, models_root: Path, fixture: Path, threads: int) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--slug",
        slug,
        "--models",
        str(models_root),
        "--fixture",
        str(fixture),
        "--threads",
        str(threads),
    ]


def run_all(slugs: list[str], models_root: Path, fixture: Path, threads: int) -> int:
    """Run each slug in its own subprocess (RLIMIT_CPU isolation) and summarise."""
    states = ModelStore(models_root).inspect()
    failures = 0
    ran = 0
    total = len(slugs)
    for index, slug in enumerate(slugs, start=1):
        state = states.get(slug)
        if state is None or state.status != ModelStatus.READY:
            reason = state.reason if state is not None else "not inspected"
            print(f"[{index:02d}/{total:02d}] {slug:36s} skipped  ({reason})", flush=True)
            continue
        started = time.perf_counter()
        try:
            result = subprocess.run(
                _child_command(slug, models_root, fixture, threads),
                capture_output=True,
                text=True,
                timeout=_timeout_for(slug),
                check=False,
            )
        except subprocess.TimeoutExpired:
            failures += 1
            print(f"[{index:02d}/{total:02d}] {slug:36s} TIMEOUT after {_timeout_for(slug)}s", flush=True)
            continue
        elapsed = time.perf_counter() - started
        output = (result.stdout or "").strip().splitlines()
        line = output[-1] if output else ""
        if result.returncode != 0:
            failures += 1
            detail = line or (result.stderr or "").strip().splitlines()[-1:] or ["no output"]
            print(
                f"[{index:02d}/{total:02d}] {slug:36s} FAILED  exit {result.returncode} in {elapsed:.1f}s: {detail}",
                flush=True,
            )
            continue
        ran += 1
        print(f"[{index:02d}/{total:02d}] {slug:36s} ok  {line}  [{elapsed:.1f}s]", flush=True)

    print(f"load_check: {ran}/{total} loaded and ran the fixture; {failures} failed", flush=True)
    return 0 if failures == 0 and ran == total else 1


def _selected_slugs(args: argparse.Namespace) -> list[str]:
    if args.all:
        return list(registry.all_slugs())
    if args.group:
        return [slug for slug in registry.all_slugs() if registry.get(slug).group == args.group]
    if args.slug:
        unknown = [slug for slug in args.slug if slug not in registry.MODEL_REGISTRY]
        if unknown:
            raise SystemExit(f"unknown slug(s): {unknown}")
        return list(dict.fromkeys(args.slug))
    raise SystemExit("choose --all, --group A|B|C, or --slug SLUG")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="every model, one subprocess each")
    selection.add_argument("--group", choices=["A", "B", "C"], help="all models of one group")
    selection.add_argument("--slug", action="append", help="one model slug (repeatable)")
    parser.add_argument(
        "--models",
        type=Path,
        default=paths.default_model_dir(),
        help="model storage directory (default: <workspace>/models)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE,
        help="image to run (default: the handoff's 01_portrait.png)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(12, os.cpu_count() or 1),
        help="torch / onnxruntime CPU threads (default: min(12, cpu_count))",
    )
    args = parser.parse_args(argv)

    models_root = args.models.expanduser().resolve()
    fixture = args.fixture.expanduser().resolve()
    if not fixture.is_file():
        raise SystemExit(f"fixture not found: {fixture}")

    slugs = _selected_slugs(args)
    if args.all or args.group or len(slugs) > 1:
        return run_all(slugs, models_root, fixture, args.threads)
    return run_one(slugs[0], models_root, fixture, args.threads)


if __name__ == "__main__":
    raise SystemExit(main())
