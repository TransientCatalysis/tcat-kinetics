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

from .fit import Run, resample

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


def run_from(mech, document, table, dt, observed_species="CO2"):
    """Resample one dataset's channels onto the integrator's uniform grid.

    The driving signal is assembled in the MECHANISM's gas order, so a mechanism
    naming different species picks up the right columns without any change here.
    A species the mechanism declares but the dataset does not measure is fed as
    zero, which is correct for a product that starts absent and is the honest
    failure mode for anything else -- it shows up immediately as a bad fit rather
    than as a silently wrong column.
    """
    temperature = temperature_K(document)
    resampled = {}
    for species, (t_col, y_col) in SPECIES_CHANNELS.items():
        if t_col in table and y_col in table:
            _, values = resample(table[t_col], table[y_col], dt)
            resampled[species] = values

    if observed_species not in resampled:
        raise ValueError(
            f"dataset {document.get('dataset_id')} has no {observed_species} channel "
            f"to fit against; it carries {sorted(resampled)}"
        )
    n = min(len(v) for v in resampled.values())

    columns = []
    for species in mech.gas:
        if species in resampled:
            floor = 1e-9 if species != observed_species else 0.0
            columns.append(np.clip(resampled[species][:n], floor, None))
        else:
            columns.append(np.zeros(n))

    # The observed channel is NOT clipped. It used to be, on the reasoning that a
    # negative mole fraction is a measurement artefact -- which is true of a
    # DRIVING channel, where a negative activity is unphysical input, and false of
    # the FITTED channel, where a small negative is the honest noisy estimate of a
    # near-zero concentration. Clipping it here re-imposed exactly the clamp that
    # `tcat-calibrate --param floor_policy=preserve` exists to lift, so the two
    # policies differed only through interpolation and a comparison between them
    # measured nothing. Any clamping of the fit target is a censoring decision and
    # belongs to the calibration step, where it is declared and flagged.
    censored, bound = _censoring_for(document, table, resampled, observed_species,
                                    dt, n)
    return Run(
        label=document.get("dataset_id", "run"),
        temperature_K=temperature,
        dt=dt,
        y=np.stack(columns, axis=1),
        observed=resampled[observed_species][:n],
        observed_species=observed_species,
        censored=censored,
        censoring_bound=bound,
    )


def _censoring_for(document, table, resampled, observed_species, dt, n):
    """The censoring mask for the fitted channel, on the integrator's grid.

    CONSERVATIVE: a grid point counts as censored only when BOTH source samples
    bracketing it were censored. The observed values are resampled by linear
    interpolation, so a grid point sitting between a clamped sample and an
    unclamped one carries a value strictly above the bound -- it is a genuine
    partial measurement, not a bound, and marking it censored would be a lie
    about that value.

    An earlier version used nearest neighbour, and the error it produced was
    visible: the one-sided objective came out LARGER than the plain sum of
    squares at the same parameters, which is impossible when every one-sided
    residual is bounded by its plain counterpart. The cause was exactly this --
    points flagged as bounds while holding interpolated values above the bound.
    A mask and the values it describes have to be resampled compatibly.
    """
    channel = (document.get("channels") or {}).get(
        SPECIES_CHANNELS[observed_species][1]) or {}
    censoring = channel.get("censoring") or {}
    if censoring.get("kind") in (None, "none"):
        return None, None
    flag_column = censoring.get("flag_column")
    if not flag_column or flag_column not in table:
        raise ValueError(
            f"dataset {document.get('dataset_id')} declares {observed_species} as "
            f"censored but its flag column {flag_column!r} is not in the data "
            f"(columns: {sorted(table)}). The mask is what makes censored points "
            "addressable; without it the declaration cannot be acted on."
        )
    time_column = SPECIES_CHANNELS[observed_species][0]
    source_t = np.asarray(table[time_column], dtype=float)
    flags = np.asarray(table[flag_column], dtype=float) > 0.5
    grid = np.arange(source_t[0], source_t[-1], dt)[:n]
    upper = np.clip(np.searchsorted(source_t, grid), 0, len(flags) - 1)
    lower = np.clip(upper - 1, 0, len(flags) - 1)
    return flags[lower] & flags[upper], float(censoring.get("lower_bound", 0.0))
