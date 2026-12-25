#!/usr/bin/env python3
"""Print the runtime environment of the Booru Dataset Tagger.

Always exits 0: the report is diagnostic, not a gate.
"""

from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import __version__, paths  # noqa: E402

PACKAGES = (
    "PySide6",
    "onnxruntime",
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "safetensors",
    "huggingface_hub",
    "pillow",
    "numpy",
    "psutil",
    "pyyaml",
    "pytest",
)


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not installed"


def main() -> int:
    print(f"booru-dataset-tagger {__version__}")
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    print(f"platform {platform.platform()}")

    print("package versions:")
    for name in PACKAGES:
        print(f"  {name}: {_version(name)}")

    try:
        import onnxruntime as ort

        print("onnxruntime providers: " + ", ".join(ort.get_available_providers()))
    except Exception as exc:  # pragma: no cover - depends on the environment
        print(f"onnxruntime providers: unavailable ({type(exc).__name__}: {exc})")

    try:
        import torch

        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    except Exception as exc:  # pragma: no cover - depends on the environment
        print(f"torch.cuda.is_available(): unavailable ({type(exc).__name__}: {exc})")

    print(f"cpu_count: {os.cpu_count()}")
    try:
        import psutil

        memory = psutil.virtual_memory()
        print(f"ram_total_gb: {memory.total / (1024 ** 3):.1f}")
        print(f"ram_available_gb: {memory.available / (1024 ** 3):.1f}")
    except Exception as exc:  # pragma: no cover - depends on the environment
        print(f"ram: unavailable ({type(exc).__name__}: {exc})")

    workspace = paths.workspace_root()
    try:
        usage = shutil.disk_usage(workspace)
        print(f"disk_free_gb: {usage.free / (1024 ** 3):.1f} (workspace: {workspace})")
    except Exception as exc:  # pragma: no cover - depends on the environment
        print(f"disk: unavailable ({type(exc).__name__}: {exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
