"""Helpers shared by every tool CLI above the kinetics library.

Two names, and they are the only two that every tool in the old tools.py reached:
the spoke this checkout is, and the artifact short-name canonicaliser. Anything
that grows here should probably be in the hub SDK instead.
"""
from __future__ import annotations

import re

#: This spoke's identity, hashed into every artifact these tools mint.
#: Bump `__version__` in `tcat_coox/__init__.py` whenever a change here
#: alters what a tool OUTPUTS -- that is what makes older artifacts stale
#: instead of silently reused. `tcat-spoke fingerprint --check` enforces it.
SPOKE = "tcat-analysis-coox"


def _short_name(text: str) -> str:
    """A name segment for an artifact id: lowercase, hyphenated, no run of dashes.

    The id grammar allows [a-z0-9] separated by single hyphens. Names here come
    from dataset ids, which already satisfy that, but they are normalised anyway
    so an id is never rejected for a character nobody chose deliberately.
    """
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text.lower())
    return "-".join(part for part in cleaned.split("-") if part) or "artifact"

