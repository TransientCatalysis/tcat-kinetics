"""Where the data standard's example specifications live, for every test here.

They are not package data, so a sibling checkout of `tcat-data-standard` exists
locally and need not exist in CI. A test that silently SKIPPED when they were
absent would report success without running (a check that reports success
without running is worse than one that fails), so `conftest.py` REFUSES the
session when the directory is missing. Point `TCAT_STANDARD_EXAMPLES` at the
`examples/` directory when it is not a sibling checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

SPECS = Path(os.environ.get(
    "TCAT_STANDARD_EXAMPLES",
    Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"))
