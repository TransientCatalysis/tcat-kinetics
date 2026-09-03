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

    **Every channel is resampled onto ONE grid**, spanning the interval all of
    them cover. This used to be one `resample` call per channel, each building
    its own grid from its own first stamp -- so index `i` meant a DIFFERENT
    absolute time in each column, and the fitted channel sat against the driving
    ones with a constant offset equal to the mass-stagger. On this campaign that
    is 0.1135 s between CO2 and CO, and it is not a rounding error: measured
    2026-08-31 at a fixed parameter vector on a 9 s window, rolling the observed
    channel back by the 2 samples the stagger amounts to took CO2 R2 from 0.688
    to 0.834, with a sharp peak there and nowhere else. Every differential fit
    in this tree was absorbing that lag into its rate constants.

    The axial path never had this: `axial_fit.axial_run_from` keeps each
    channel's own stamps and interpolates the model to them, which is why the
    two paths disagreed about a rate constant by more than the reactor model
    accounts for.
    """
    temperature = temperature_K(document)
    present = {species: (np.asarray(table[t_col], dtype=float),
                         np.asarray(table[y_col], dtype=float))
               for species, (t_col, y_col) in SPECIES_CHANNELS.items()
               if t_col in table and y_col in table}

    if observed_species not in present:
        raise ValueError(
            f"dataset {document.get('dataset_id')} has no {observed_species} channel "
            f"to fit against; it carries {sorted(present)}"
        )
    # The common span: start where the LAST channel starts, end where the FIRST
    # one ends. Extrapolating instead would invent the very samples the
    # alignment depends on.
    grid = np.arange(max(t[0] for t, _v in present.values()),
                     min(t[-1] for t, _v in present.values()), dt)
    if len(grid) == 0:
        raise ValueError(
            f"dataset {document.get('dataset_id')}: the channels' time spans do "
            f"not overlap by even one step of {dt} s")
    resampled = {species: np.interp(grid, t, v)
                 for species, (t, v) in present.items()}
    n = len(grid)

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
    # THE OBSERVED CHANNEL KEEPS ITS OWN STAMPS. The driving channels are
    # resampled onto the integrator grid because the integrator needs a value at
    # every step; the FITTED channel is not, because the residual should have one
    # entry per measurement and the model can be interpolated down to it.
    #
    # Resampling the fitted channel up onto the grid instead -- which this did
    # until 2026-09-03 -- has two consequences, both measured on B29. (a) The
    # objective becomes a function of `dt`: at dt=0.05 a 933-sample run scores
    # 5,268 residual points and at dt=0.01 it scores 26,340, so refining the step
    # changes what is being minimised rather than only how accurately it is
    # integrated. That is why the fitted constants moved a median 1.5 decades
    # across a dt sweep while mean R2 moved 0.007. (b) Replicating each datum ~m
    # times leaves s^2 alone but scales J^T J by m, so every standard error came
    # out sqrt(m) too small -- 2.4x at dt=0.05, 5.3x at dt=0.01.
    #
    # The companion notebook had this right from the start, and so does this
    # tree's own axial path (`axial_fit.axial_run_from`). The one-grid rule of
    # fragile point 25 is UNCHANGED and still load-bearing: it is about the
    # DRIVING channels sharing a clock with each other, which they still do.
    t_obs, v_obs = present[observed_species]
    inside = (t_obs >= grid[0]) & (t_obs <= grid[-1])
    if inside.sum() < 16:
        raise ValueError(
            f"dataset {document.get('dataset_id')}: only {int(inside.sum())} "
            f"{observed_species} samples fall inside the span every channel covers; "
            "too few to fit")

    censored, bound = _censoring_for(document, table, observed_species, t_obs[inside])
    return Run(
        label=document.get("dataset_id", "run"),
        temperature_K=temperature,
        dt=dt,
        y=np.stack(columns, axis=1),
        observed=v_obs[inside],
        observed_species=observed_species,
        censored=censored,
        censoring_bound=bound,
        grid_t=grid,
        observed_t=t_obs[inside],
    )


def _censoring_for(document, table, observed_species, target_t):
    """The censoring mask for the fitted channel, at the times it is scored on.

    Since 2026-09-03 `target_t` is the fitted channel's OWN sample stamps, so
    this is an exact per-sample lookup and no resampling happens at all. That
    removes a whole class of defect rather than guarding against it: a mask and
    the values it describes can no longer be resampled incompatibly, because
    neither is resampled.

    The bracketing rule below is kept for the case where a caller scores on
    times that are not the source stamps. CONSERVATIVE: a target time counts as
    censored only when BOTH source samples bracketing it were censored, because
    a point between a clamped sample and an unclamped one carries a value
    strictly above the bound -- a genuine partial measurement, not a bound.

    An earlier version used nearest neighbour, and the error was visible: the
    one-sided objective came out LARGER than the plain sum of squares at the same
    parameters, which is impossible when every one-sided residual is bounded by
    its plain counterpart. The cause was points flagged as bounds while holding
    interpolated values above the bound.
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
    # `target_t` is passed in rather than rebuilt: the mask and the values it
    # describes must sit on the SAME times, and rebuilding them here from this
    # channel's own first stamp is exactly the per-channel-clock error that
    # `run_from` avoids.
    upper = np.clip(np.searchsorted(source_t, target_t), 0, len(flags) - 1)
    lower = np.clip(upper - 1, 0, len(flags) - 1)
    return flags[lower] & flags[upper], float(censoring.get("lower_bound", 0.0))


# --------------------------------------------------------------------------- #
# The axial reactor's view of a dataset
# --------------------------------------------------------------------------- #

def bed_from(document: dict):
    """The packed-bed geometry, as an `axial.Bed`.

    Sibling of `temperature_K`: same document, one key over. The bed block was
    added to the protocol schema precisely because a reactor model cannot run
    without it and the numbers previously existed only inside PSU's analysis
    code -- so its absence here is a data gap to be named, not defaulted around.
    """
    from . import axial

    base = document.get("protocol", {}).get("base_conditions", {})
    bed = base.get("bed")
    if not bed:
        raise ValueError(
            f"dataset {document.get('dataset_id')} carries no "
            "protocol.base_conditions.bed record; an axial fit cannot run without "
            "the bed geometry, and guessing it would put a wrong residence time "
            "under a valid artifact id"
        )
    try:
        return axial.Bed(
            length_m=float(bed["length_mm"]) / 1e3,
            diameter_m=float(bed["diameter_mm"]) / 1e3,
            void_fraction=float(bed["void_fraction"]),
            particle_diameter_m=float(bed["particle_diameter_um"]) * 1e-6,
            catalyst_mass_kg=float(base["catalyst_mass_g"]) / 1e3,
            site_density_mol_per_kg=float(bed["site_density_umol_per_g"]) * 1e-3,
        )
    except KeyError as exc:
        raise ValueError(
            f"dataset {document.get('dataset_id')}'s bed record is missing "
            f"{exc}; length_mm, diameter_mm, void_fraction, particle_diameter_um "
            "and site_density_umol_per_g are all load-bearing"
        ) from exc


#: Standard cm^3/min -> mol-consistent m^3/s at the sccm reference state. The
#: 'standard' in sccm is 0 C / 1 atm here, matching the reference implementation's
#: use of the raw flow numbers; the few-percent choice of reference cancels in
#: every ratio the model actually uses (velocities scale all flows together).
SCCM_TO_M3_S = 1e-6 / 60.0


def axial_conditions(document: dict) -> dict:
    """Everything `axial.build_operators` and `inlet.reconstruct` need.

    NAMING TRAP, recorded where the code lives: the workbook's -- and therefore
    the record's -- `total_flow_sccm` is the CARRIER flow (PSU's QN, 100 sccm).
    The flow through the bed is carrier + injector, which is what the fixture's
    QT = 107.53 sccm confirms. Renaming the record field would misstate what the
    workbook says; converting here keeps the record honest and the model right.
    """
    base = document.get("protocol", {}).get("base_conditions", {})
    try:
        carrier_m3_s = float(base["total_flow_sccm"]) * SCCM_TO_M3_S
        injector_m3_s = float(base["injector_sccm"]) * SCCM_TO_M3_S
        injector_mol_frac = dict(base["injector_mol_frac"])
        feed_mol_frac = dict(base.get("feed_mol_frac", {}))
        pressure_Pa = float(base["pressure_kPa"]) * 1e3
    except KeyError as exc:
        raise ValueError(
            f"dataset {document.get('dataset_id')} is missing {exc} in "
            "protocol.base_conditions; the axial reactor needs the flows, the "
            "injector composition, and the pressure"
        ) from exc
    return {
        "pressure_Pa": pressure_Pa,
        "carrier_m3_s": carrier_m3_s,
        "injector_m3_s": injector_m3_s,
        "total_flow_m3_s": carrier_m3_s + injector_m3_s,
        "injector_mol_frac": injector_mol_frac,
        "carrier": base.get("carrier", "He"),
        # SECOND TRAP, same origin: `feed_mol_frac` mixes two conventions. The
        # steady species' value (O2: 0.2) is the CARRIER stream's own fraction --
        # PSU's fO2, straight from the workbook -- while the tracer's (Ar: 0.0035)
        # is the measured MIXED-feed fraction, fAr x QS/QT. The fixture confirms
        # both readings (yO2 feed = 0.186 = 0.2 x 100/107.5; yAr = 0.0035). So the
        # carrier composition is taken verbatim, not re-inflated.
        "carrier_mol_frac": {
            name: value for name, value in feed_mol_frac.items()
            if name not in injector_mol_frac
        },
        "feed_mol_frac": feed_mol_frac,
    }


def axial_channels(document: dict, table: dict, species) -> dict:
    """Per-species (stamps, values) pairs, raw and unresampled.

    The quadrupole timestamps each mass separately, so the channels are never
    interpolated onto a shared grid here: the axial fit evaluates the MODEL at
    each channel's own stamps instead, which avoids inventing a 57 ms alignment
    the instrument never had. NaN rows (a channel that stops early) are dropped
    per channel rather than truncating the others to match.
    """
    out = {}
    for name in species:
        t_col, y_col = SPECIES_CHANNELS.get(name, (None, None))
        if t_col is None or t_col not in table or y_col not in table:
            continue
        stamps = np.asarray(table[t_col], dtype=float)
        values = np.asarray(table[y_col], dtype=float)
        keep = np.isfinite(stamps) & np.isfinite(values)
        if keep.sum() < 16:
            continue
        out[name] = (stamps[keep], values[keep])
    return out


def axial_censoring(document: dict, table: dict, species: str):
    """(mask, bound) for one channel, on that channel's OWN stamps.

    Far simpler than the differential `_censoring_for`, and deliberately: with no
    resampling there is no conservative mask-propagation question. The flag column
    is aligned row-for-row with the channel it flags.
    """
    t_col, y_col = SPECIES_CHANNELS[species]
    declaration = (document.get("channels") or {}).get(y_col, {}).get("censoring")
    if not declaration:
        return None, None
    flag_column = declaration.get("flag_column")
    if not flag_column or flag_column not in table:
        return None, None
    stamps = np.asarray(table[t_col], dtype=float)
    values = np.asarray(table[y_col], dtype=float)
    flags = np.asarray(table[flag_column], dtype=float)
    keep = np.isfinite(stamps) & np.isfinite(values)
    bound = declaration.get("lower_bound")
    return flags[keep] > 0.5, (float(bound) if bound is not None else None)
