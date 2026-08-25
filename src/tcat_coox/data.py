"""Reading tcat dataset artifacts into the shapes the science needs.

Kept separate from the tools so the fitting code can be exercised without a
store, and so the one place that knows the on-disk layout of an artifact is one
place.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

#: Channel naming for this campaign. The canonical CSVs are wide, with each
#: species carrying its OWN time column -- the quadrupole scans its masses in
#: sequence, so they are never sampled at the same instant.
SPECIES_CHANNELS = {
    "CO": ("co_time_s", "co_frac"),
    "O2": ("o2_time_s", "o2_frac"),
    "Ar": ("ar_time_s", "ar_frac"),
    "CO2": ("co2_time_s", "co2_frac"),
}


def read_dataset_document(directory: Path) -> dict:
    """Find and load the dataset document inside an artifact directory."""
    directory = Path(directory)
    for name in ("dataset.json", "document.json"):
        candidate = directory / name
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    matches = [p for p in directory.glob("*.json") if p.name != "provenance.json"]
    if len(matches) == 1:
        return json.loads(matches[0].read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"no dataset document in {directory}: expected dataset.json, found "
        f"{[p.name for p in directory.glob('*.json')]}"
    )


def read_table(directory: Path) -> dict[str, np.ndarray]:
    """Load the single CSV in an artifact directory as named columns."""
    directory = Path(directory)
    csvs = sorted(directory.glob("*.csv"))
    if len(csvs) != 1:
        raise FileNotFoundError(
            f"expected exactly one CSV in {directory}, found {[p.name for p in csvs]}"
        )
    with csvs[0].open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{csvs[0]} has no data rows")
    # An empty cell becomes NaN, not zero. One campaign's export carries no
    # elapsed clock at all, and zero is a perfectly plausible timestamp -- so
    # coercing the gap would put 33,000 simultaneous samples at t = 0 rather
    # than failing or propagating.
    return {
        name: np.array([float(r[name]) if r[name] not in ("", None) else np.nan
                        for r in rows])
        for name in rows[0]
    }


def temperature_K(document: dict) -> float:
    """Pull the run temperature out of the protocol's base conditions."""
    try:
        return float(document["protocol"]["base_conditions"]["temperature_K"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "dataset has no protocol.base_conditions.temperature_K; a transient "
            "fit cannot proceed without knowing the temperature it fits at"
        ) from exc


def applied_correction_names(document: dict) -> set[str]:
    """Which corrections are already baked into these numbers.

    This is what `corrections_applied` is for. Without it a pipeline cannot tell
    a raw ion current from a mole fraction that has already had a fragmentation
    split and a linear calibration applied to it, and applying either twice is
    silent.
    """
    return {
        entry.get("name", "")
        for entry in document.get("corrections_applied", [])
        if isinstance(entry, dict)
    }


def applied_correction_refs(document: dict) -> set[str]:
    return {
        entry["artifact_ref"]
        for entry in document.get("corrections_applied", [])
        if isinstance(entry, dict) and entry.get("artifact_ref")
    }
