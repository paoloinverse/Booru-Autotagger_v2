"""Application entry point.

Subplan 01 only provides the CLI version switch and the Qt application
bootstrap.  The main window arrives in subplan 13.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="booru-tagger",
        description="Booru Dataset Tagger",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the application entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version:
        print(f"booru-tagger {__version__}")
        return 0

    # Import Qt lazily: --version must work without a display and without
    # paying for the Qt import.
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1] or ["booru-tagger"])
    app.setApplicationName("booru-dataset-tagger")
    app.setApplicationVersion(__version__)

    # No window yet (subplan 13).  Returning lets the skeleton be tested
    # headlessly without entering a blocking event loop.
    return 0
