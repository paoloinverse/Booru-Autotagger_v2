#!/usr/bin/env python3
"""Capability check: the 17-row capability matrix vs the handoff's model_matrix.md.

Prints one row per model — slug, group, backend, n_classes, output_kind, layout,
rating indices, threshold kind, embeddings dim, batching — built from the
bundled spec cards and the model metadata in the model store (decoders,
threshold artifacts, adapters: **no weights are loaded**), then compares every
row against the handoff's ``docs/model_matrix.md`` table (parsed read-only) and
the batching column of ``docs/abstraction_layer_findings.md`` §2.

Usage::

    python scripts/capability_check.py
    python scripts/capability_check.py --models models --handoff booru_taggers_abstraction_layer_handoff

Exit code: 0 iff all 17 rows match (no mismatches, no unreadable model dirs).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import paths  # noqa: E402
from booru_dataset_tagger.core import adapters, registry  # noqa: E402
from booru_dataset_tagger.core.adapters import describe_bundle  # noqa: E402

DEFAULT_HANDOFF = ROOT / "booru_taggers_abstraction_layer_handoff"

MATRIX_COLUMNS = (
    "slug",
    "repo",
    "group",
    "license",
    "gated",
    "size_gb",
    "weights_file",
    "loader",
    "preprocess",
    "layout",
    "output",
    "tag_metadata",
    "embeddings",
    "cpu_s_per_img",
    "parity",
    "notes",
)

_EN_DASH = "\u2013"


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split(" | ")]


def parse_model_matrix(text: str) -> dict[str, dict[str, str]]:
    """Parse the main table of ``docs/model_matrix.md`` into slug -> columns."""
    rows: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or "model_cards/" not in stripped:
            continue
        cells = _cells(stripped)
        if len(cells) != len(MATRIX_COLUMNS):
            raise ValueError(f"model_matrix.md: expected {len(MATRIX_COLUMNS)} cells, got {len(cells)}")
        match = re.match(r"\[([^\]]+)\]", cells[0])
        if not match:
            raise ValueError(f"model_matrix.md: cannot read the slug from {cells[0]!r}")
        rows[match.group(1)] = dict(zip(MATRIX_COLUMNS, cells))
    return rows


def parse_findings_batching(text: str) -> dict[str, str]:
    """Parse the batching cell of the findings §2 capability matrix."""
    if "## 2. Capability matrix per model" not in text:
        return {}
    section = text.split("## 2. Capability matrix per model", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, str] = {}
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = _cells(stripped)
        if len(cells) == 7 and cells[0] in registry.MODEL_REGISTRY:
            rows[cells[0]] = cells[4]
    return rows


def _parse_matrix_group(cell: str) -> str:
    match = re.search(r"\*\*([ABC])\*\*", cell)
    if not match:
        raise ValueError(f"cannot parse the group from {cell!r}")
    return match.group(1)


def _parse_matrix_output(cell: str) -> tuple[str, int]:
    kind = "probs" if cell.strip().lower().startswith("probs") else "logits"
    number = cell.rsplit("\u00b7", 1)[-1].strip().replace(",", "")
    return kind, int(number)


def _parse_matrix_embeddings(cell: str) -> tuple[bool, int, bool]:
    text = cell.strip()
    if text in ("\u2014", "-", "\u2013", ""):
        return False, 0, False
    dim_match = re.match(r"(\d+)", text)
    if not dim_match:
        raise ValueError(f"cannot parse the embeddings cell {cell!r}")
    return True, int(dim_match.group(1)), "torch only" in text.lower()


def _parse_matrix_ratings(note: str) -> dict[str, int]:
    match = re.search(r"ratings:\s*(.*?)(?:;|$)", note)
    if not match:
        raise ValueError(f"no ratings entry in the notes: {note!r}")
    text = match.group(1).strip()
    if text.lower().startswith("none"):
        return {}
    range_match = re.match(
        r"idx\s+(\d+)\s*[" + _EN_DASH + r"-]\s*(\d+)\s*\(([^)]*)\)", text
    )
    if range_match:
        start, end = int(range_match.group(1)), int(range_match.group(2))
        names = [name.strip() for name in range_match.group(3).split(",") if name.strip()]
        if len(names) != end - start + 1:
            raise ValueError(f"ratings range {start}-{end} does not match {len(names)} names")
        return {name: start + offset for offset, name in enumerate(names)}
    scattered = re.match(r"scattered:\s*(.+)", text)
    if scattered:
        result: dict[str, int] = {}
        for part in scattered.group(1).split(","):
            if "=" not in part:
                raise ValueError(f"cannot parse scattered rating {part!r}")
            name, index = part.split("=", 1)
            result[name.strip()] = int(index.strip())
        return result
    raise ValueError(f"cannot parse the ratings entry {text!r}")


def _expected_threshold_kind(note: str) -> tuple[str, list[float]]:
    match = re.search(r"thr:\s*([^;]+)", note)
    if not match:
        return "none", []
    text = match.group(1).strip()
    low = text.lower()
    numbers = [float(value) for value in re.findall(r"\d+\.\d+", text)]
    if "thresholds.csv + per-tag" in low:
        return "per_category+per_tag", numbers
    if low.startswith("per-category"):
        return "per_category", numbers
    if "macro-f1" in low or " macro /" in low:
        return "operating_point", numbers
    if low.startswith("per-tag best_thr"):
        return "per_tag", numbers
    if low.startswith("none"):
        return "none", numbers
    return f"unknown:{text}", numbers


def _decimals(value: float) -> int:
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 6
    return len(text.split(".")[1]) if "." in text else 0


def _format_ratings(indices: dict[str, int]) -> str:
    if not indices:
        return "none"
    items = sorted(indices.items(), key=lambda item: item[1])
    values = [index for _, index in items]
    if values == list(range(values[0], values[0] + len(values))):
        names = ", ".join(name for name, _ in items)
        return f"{values[0]}-{values[-1]} ({names})"
    return ", ".join(f"{name}={index}" for name, index in items)


def _format_batching(info: dict[str, Any]) -> str:
    if not info.get("supported"):
        return "no"
    return f"yes (max|\u0394| {float(info['max_abs_diff']):.1e})"


def _batching_number(cell: str) -> float | None:
    match = re.search(r"max\|\u0394\|\s*([0-9.]+(?:e[+-]?\d+)?)", cell)
    if match:
        return float(match.group(1))
    return None


def build_rows(models_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Build the capability rows for all 17 slugs (no weights loaded)."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        try:
            bundle = adapters.build_adapter(slug, models_root / slug)
            described = describe_bundle(bundle)
        except Exception as exc:  # noqa: BLE001 - report the row, keep going
            errors.append(f"{slug}: {type(exc).__name__}: {exc}")
            rows.append({"slug": slug, "group": spec.group, "error": f"{type(exc).__name__}: {exc}"})
            continue
        described["batching_text"] = _format_batching(described["batching"])
        rows.append(described)
    return rows, errors


def compare_row(row: dict[str, Any], matrix_row: dict[str, str], findings_batching: str | None) -> list[str]:
    """Return the list of mismatches for one slug."""
    slug = row["slug"]
    mismatches: list[str] = []

    def check(field: str, ours: Any, theirs: Any) -> None:
        if ours != theirs:
            mismatches.append(f"{slug}: {field}: ours={ours!r} matrix={theirs!r}")

    if "error" in row:
        return [f"{slug}: metadata error: {row['error']}"]

    note = matrix_row["notes"]
    check("group", row["group"], _parse_matrix_group(matrix_row["group"]))
    check("backend", row["framework"], matrix_row["loader"].split(" / ")[0].strip())
    expected_kind, expected_n = _parse_matrix_output(matrix_row["output"])
    check("n_classes", row["n_classes"], expected_n)
    check("output_kind", row["output_kind"], expected_kind)
    check("layout", row["layout"]["layout"], matrix_row["layout"].split()[0])
    check("ratings", row["rating_indices"], _parse_matrix_ratings(note))

    expected_threshold_kind, numbers = _expected_threshold_kind(note)
    check("threshold_kind", row["threshold_kind"], expected_threshold_kind)

    tag_match = re.match(r"`([^`]+)`\s*/\s*([\d,]+)", matrix_row["tag_metadata"])
    if tag_match:
        check("tag_file", row.get("tag_file", ""), tag_match.group(1))
        check("n_tags", row["n_tags"], int(tag_match.group(2).replace(",", "")))
    else:
        mismatches.append(f"{slug}: cannot parse the tag metadata cell {matrix_row['tag_metadata']!r}")

    available, dim, torch_only = _parse_matrix_embeddings(matrix_row["embeddings"])
    ours_emb = row["embedding"]
    check("has_embeddings", ours_emb is not None, available)
    if available and ours_emb is not None:
        check("embedding_dim", ours_emb["dim"], dim)
        check("embedding_torch_only", ours_emb["class"] == "WdV3TorchEmbedding", torch_only)

    # threshold details from the note numbers (operating point / per-tag range)
    if expected_threshold_kind == "operating_point" and numbers:
        details = row.get("threshold_details", {})
        operating_point = details.get("operating_point")
        if operating_point is not None:
            if round(float(operating_point), _decimals(numbers[0])) != numbers[0]:
                mismatches.append(
                    f"{slug}: operating_point: ours={operating_point} matrix={numbers[0]}"
                )
        if len(numbers) > 1:
            profiles = [float(v) for v in details.get("profiles", {}).values()]
            if not any(round(v, _decimals(numbers[1])) == numbers[1] for v in profiles):
                mismatches.append(
                    f"{slug}: preset {numbers[1]}: ours={profiles} matrix={numbers[1]}"
                )
    if expected_threshold_kind == "per_tag" and len(numbers) >= 2:
        details = row.get("threshold_details", {})
        low, high = details.get("per_tag_range", (None, None))
        if low is not None:
            if round(float(low), _decimals(numbers[0])) != numbers[0]:
                mismatches.append(f"{slug}: per_tag_min: ours={low} matrix={numbers[0]}")
            if round(float(high), _decimals(numbers[1])) != numbers[1]:
                mismatches.append(f"{slug}: per_tag_max: ours={high} matrix={numbers[1]}")

    if findings_batching is not None:
        expected_batch = _batching_number(findings_batching)
        ours_batch = float(row["batching"]["max_abs_diff"])
        if expected_batch is None or f"{ours_batch:.1e}" != f"{expected_batch:.1e}":
            mismatches.append(
                f"{slug}: batching: ours={ours_batch:.1e} findings={findings_batching!r}"
            )
    return mismatches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=None, help="model store root (default: <workspace>/models)")
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF, help="handoff directory (read-only)")
    args = parser.parse_args(argv)

    models_root = args.models if args.models is not None else paths.default_model_dir()
    matrix_path = args.handoff / "docs" / "model_matrix.md"
    findings_path = args.handoff / "docs" / "abstraction_layer_findings.md"
    if not matrix_path.is_file():
        print(f"missing {matrix_path}", file=sys.stderr)
        return 2
    matrix = parse_model_matrix(matrix_path.read_text(encoding="utf-8"))
    findings_batching = (
        parse_findings_batching(findings_path.read_text(encoding="utf-8"))
        if findings_path.is_file()
        else {}
    )

    rows, errors = build_rows(models_root)

    # the printed 17-row capability matrix (column widths follow the data)
    table: list[dict[str, str]] = []
    for row in rows:
        if "error" in row:
            table.append({
                "slug": row["slug"], "group": row.get("group", ""), "backend": "ERROR",
                "n_classes": "", "output_kind": row["error"], "layout": "", "ratings": "",
                "threshold": "", "embeddings": "", "batching": "",
            })
            continue
        emb = row["embedding"]
        if emb is None:
            emb_text = "-"
        elif emb["class"] == "WdV3TorchEmbedding":
            emb_text = f"{emb['dim']} (torch only)"
        else:
            emb_text = str(emb["dim"])
        table.append({
            "slug": row["slug"],
            "group": row["group"],
            "backend": row["framework"],
            "n_classes": str(row["n_classes"]),
            "output_kind": row["output_kind"],
            "layout": row["layout"]["layout"],
            "ratings": _format_ratings(row["rating_indices"]),
            "threshold": row["threshold_kind"],
            "embeddings": emb_text,
            "batching": row["batching_text"],
        })
    columns = (
        ("slug", "slug"), ("group", "grp"), ("backend", "backend"),
        ("n_classes", "n_classes"), ("output_kind", "output_kind"),
        ("layout", "layout"), ("ratings", "rating indices"),
        ("threshold", "threshold kind"), ("embeddings", "embeddings dim"),
        ("batching", "batching"),
    )
    widths = {
        key: max([len(label), *(len(item[key]) for item in table)])
        for key, label in columns
    }
    header = "  ".join(label.ljust(widths[key]) for key, label in columns)
    print(header)
    print("-" * len(header))
    for item in table:
        print(
            "  ".join(
                (item[key].rjust(widths[key]) if key == "n_classes" else item[key].ljust(widths[key]))
                for key, _ in columns
            ).rstrip()
        )

    # comparison
    mismatches: list[str] = []
    matched = 0
    for row in rows:
        slug = row["slug"]
        matrix_row = matrix.get(slug)
        if matrix_row is None:
            mismatches.append(f"{slug}: not found in docs/model_matrix.md")
            continue
        row_mismatches = compare_row(row, matrix_row, findings_batching.get(slug))
        if row_mismatches:
            mismatches.extend(row_mismatches)
        else:
            matched += 1

    extra = sorted(set(matrix) - {row["slug"] for row in rows})
    for slug in extra:
        mismatches.append(f"{slug}: present in docs/model_matrix.md but not in the registry")

    print()
    if errors:
        print(f"metadata errors: {len(errors)}")
        for error in errors:
            print(f"  {error}")
    if mismatches:
        print(f"mismatches: {len(mismatches)}")
        for mismatch in mismatches:
            print(f"  {mismatch}")
    print(f"matched {matched}/{len(rows)} rows against {matrix_path.name} (+ findings §2 batching)")
    if mismatches or errors or matched != 17:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
