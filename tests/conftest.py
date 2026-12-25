"""Pytest configuration for the Booru Dataset Tagger test-suite."""

import os

# The test box is headless; Qt must use its offscreen platform plugin.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
