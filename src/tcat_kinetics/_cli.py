"""Helpers shared by every tool CLI above the kinetics library.

One name: the artifact short-name canonicaliser every tool CLI uses. (The
spoke constant that lived here until 2026-09-09 moved into each tool's cli.py,
because each tool is now its own repository.) Anything
that grows here should probably be in the hub SDK instead.
"""
from __future__ import annotations

import re



def _short_name(text: str) -> str:
    """A name segment for an artifact id: lowercase, hyphenated, no run of dashes.

    The id grammar allows [a-z0-9] separated by single hyphens. Names here come
    from dataset ids, which already satisfy that, but they are normalised anyway
    so an id is never rejected for a character nobody chose deliberately.
    """
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text.lower())
    return "-".join(part for part in cleaned.split("-") if part) or "artifact"

