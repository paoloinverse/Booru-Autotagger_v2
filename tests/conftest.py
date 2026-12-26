"""Pytest configuration for the Booru Dataset Tagger test-suite."""

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# The test box is headless; Qt must use its offscreen platform plugin.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# Weight-loading tests (``@pytest.mark.weights``) are opt-in: the default run
# must stay fast and pass without the model weights.  Set BDT_WEIGHT_TESTS=1
# to run them (they also skip per test when models/<slug>/ is not ready).
WEIGHT_TESTS_ENV = "BDT_WEIGHT_TESTS"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "weights: loads model weights from the model store (opt-in: BDT_WEIGHT_TESTS=1)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get(WEIGHT_TESTS_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=f"weight-loading test: set {WEIGHT_TESTS_ENV}=1 to run")
    for item in items:
        if "weights" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synthetic_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """All 17 model directories with synthetic metadata only (no weights)."""
    import synth_metadata

    root = tmp_path_factory.mktemp("synthetic_models")
    synth_metadata.write_all(root)
    return root


@pytest.fixture(scope="session")
def synthetic_bundles(synthetic_models: Path):
    """The 17 adapter bundles built once from the synthetic metadata."""
    from booru_dataset_tagger.core import adapters

    return adapters.build_all(synthetic_models)
