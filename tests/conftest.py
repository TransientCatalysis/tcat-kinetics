"""Refuse, never skip, when the data standard's examples are absent (`_examples.py`)."""

from __future__ import annotations

import pytest

from _examples import SPECS


def pytest_sessionstart(session):
    if not (SPECS / "model-spec-co-ox-irreversible.json").exists():
        raise pytest.UsageError(
            f"the data standard's example specifications are not at {SPECS}; check out "
            "tcat-data-standard beside this repository or set TCAT_STANDARD_EXAMPLES to "
            "its examples/ directory. These tests refuse rather than skip without them.")
