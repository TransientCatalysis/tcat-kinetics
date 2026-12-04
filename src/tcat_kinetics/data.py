"""Reading tcat dataset artifacts into the shapes the science needs.

Kept separate from the tools so the fitting code can be exercised without a
store, and so the one place that knows the on-disk layout of an artifact is one
place.
"""

from __future__ import annotations

import jax.numpy as jnp
from dataclasses import dataclass
from . import integrate as _int
from . import thermo as _thermo

import csv
import json
from pathlib import Path

import numpy as np



#: Which measured species a `channels` value fits. Data-layer: it names columns
#: of a run, and the simultaneous transcription needs it as much as the fitter does.
#: Which channels each fitting mode scores. Oxygen is deliberately absent from
#: both: the reference implementation carries it in the residual with a zero
#: weight (WO2 = ... * 0 in objlqsf.m), i.e. it fits CO and CO2 only, and this
#: module makes that choice explicit rather than inherited.
FIT_CHANNELS = {"co2": ("CO2",), "co-and-co2": ("CO", "CO2")}


# ----------------------------------------------------------------------------
# The parameter vector and the residual. Moved here from fit.py on 2026-09-08:
# a run object, a resampler and "model + run -> residual" are data-layer
# concepts, and while they lived in fit.py the CALIBRATION tool's import
# closure included the whole fitter -- so a calibration artifact would have
# re-hashed on every fitter fix. fit.py re-imports them from here.
# ----------------------------------------------------------------------------

#: Fallback log10 bounds for a rate constant whose specification declares none.
#: Wide enough not to shape the answer, narrow enough to keep the optimiser out
#: of regions where the ODE stops being integrable.
#: Fallback box for a constant whose specification declares no bounds. A
#: numerical guardrail only -- see the bounds note in the standard's
#: make_examples.py: binding at the optimum makes it an undeclared prior and
#: voids the interval in that direction. 1e14 clears kT/h (~1e13) and the
#: collision limit (~10^8.4 on the mole-fraction basis).
DEFAULT_LOG10_BOUNDS = (-8.0, 14.0)

def constant_bounds(mech):
    """Per-constant log10 bounds, from the specification where it gives them.

    Bounds belong to the mechanism, not to this module: they are part of what a
    hypothesis asserts, and a second implementation of the same specification
    should use the same ones or the two fits are not comparable.
    """
    declared = {p["name"]: p.get("bounds") for p in mech.document.get("free_parameters", [])}
    rows = []
    for name in mech.constant_names:
        bounds = declared.get(name) or DEFAULT_LOG10_BOUNDS
        rows.append([float(bounds[0]), float(bounds[1])])
    return np.array(rows)

#: The name the site-count scale factor answers to in a `pins` mapping.
SCALE_PIN_NAME = "log10_scale"

# The site-count scale's physics lives in `scale` (numpy only), so a data spoke that
# simulates records can compute it without importing jax or the integrators.
from .scale import (  # noqa: E402,F401 -- part of this module's public surface
    LOG10_SCALE_BOUNDS, PHYSICAL_SCALE_FIELDS, SCCM_MOLAR_VOLUME_CM3, campaign_physical_scale,
    fitted_scale_box, physical_log10_scale, record_log10_scale, scale_box,
)


#: How to score a residual at a point whose observation is a BOUND rather than a
#: measurement. Not a style choice: on this corpus 18.4% of the fitted channel is
#: censored, and the two treatments give materially different uncertainties.
CENSORING_TREATMENTS = ("ignore", "one_sided")

@dataclass
class Run:
    """One measured transient, resampled onto a uniform grid.

    `y` is (n_grid, n_gas) in the mechanism's own gas order, so a mechanism with
    different species needs no change here. `observed` is the measured trace of
    `observed_species` that the fit is scored against.

    `censored` marks points where `observed` is a bound rather than a
    measurement -- the source pipeline clamped them -- and `censoring_bound` is
    the value it clamped to. Carried on the run rather than looked up later
    because a residual function cannot ask a dataset document anything.
    """

    label: str
    temperature_K: float
    dt: float
    y: np.ndarray
    observed: np.ndarray
    observed_species: str = "CO2"
    censored: np.ndarray = None
    censoring_bound: float = None
    #: Absolute times of the INTEGRATOR grid rows; ``len == y.shape[0]``.
    grid_t: np.ndarray = None
    #: Absolute times of the OBSERVED samples; ``len == len(observed)``.
    #:
    #: These are the fitted channel's OWN stamps, not the integrator grid: the
    #: residual carries one entry per measurement and the model is interpolated
    #: down to it. Scoring on the integrator grid instead makes the objective a
    #: function of `dt` and shrinks every standard error by sqrt(oversampling).
    #: See `data.run_from` for the measurements.
    #:
    #: Defaults to `grid_t` when omitted, which is right for a SYNTHETIC run
    #: whose observed trace was generated on the grid, and is why the tests that
    #: build a `Run` positionally still mean what they meant.
    observed_t: np.ndarray = None
    #: log10 sites per total molar flow from the record (`record_log10_scale`), or
    #: None with the record fields that were missing in `scale_missing`.
    physical_log10_scale: float = None
    scale_missing: tuple = ()

    def __post_init__(self):
        n_grid = np.asarray(self.y).shape[0]
        if self.grid_t is None:
            self.grid_t = np.arange(n_grid) * self.dt
        self.grid_t = np.asarray(self.grid_t, dtype=float)
        if len(self.grid_t) != n_grid:
            raise ValueError(
                f"{self.label}: {len(self.grid_t)} grid times for {n_grid} "
                "driving-signal rows")
        n = len(self.observed)
        if self.observed_t is None:
            # No stamps given: the observation is taken to sit on the integrator
            # grid, which is what a synthetic run means -- and then the lengths
            # must match, exactly as before this field existed.
            if n_grid != n:
                raise ValueError(
                    f"{self.label}: driving signal has {n_grid} rows "
                    f"but the observed trace has {n}; channel lengths differ. "
                    "Pass `observed_t` if the observation has its own stamps."
                )
            self.observed_t = self.grid_t
        self.observed_t = np.asarray(self.observed_t, dtype=float)
        if len(self.observed_t) != n:
            raise ValueError(
                f"{self.label}: {len(self.observed_t)} observed times for {n} "
                "observed values")
        if n < 16:
            raise ValueError(f"{self.label}: only {n} samples; too few to fit")
        if self.censored is not None:
            self.censored = np.asarray(self.censored, dtype=bool)
            if len(self.censored) != n:
                raise ValueError(
                    f"{self.label}: censoring mask has {len(self.censored)} entries "
                    f"but the observed trace has {n}"
                )
            if self.censored.any() and self.censoring_bound is None:
                raise ValueError(
                    f"{self.label}: {int(self.censored.sum())} points are marked "
                    "censored but no censoring_bound was given. A one-sided "
                    "residual needs the bound; without it the mask cannot be used "
                    "and silently ignoring it would be the bug this guards."
                )

    @property
    def scored_on_grid(self) -> bool:
        """True when the observed trace sits on the integrator grid itself.

        Synthetic runs generate the observation on the grid, so interpolating
        would be a no-op; real ones do not, and the residual must be taken at the
        measurement stamps.
        """
        return (self.observed_t is self.grid_t
                or (len(self.observed_t) == len(self.grid_t)
                    and np.array_equal(self.observed_t, self.grid_t)))

    @property
    def censored_fraction(self) -> float:
        if self.censored is None:
            return 0.0
        return float(self.censored.mean())

def _make_residual(mech, run, censoring="ignore", solver=None):
    """Residual function for one mechanism and one run, differentiable in JAX.

    Two treatments of a censored point, and the difference is not cosmetic.

    `ignore` is what ordinary least squares does: the clamp value is treated as
    an exact observation. Every censored point then pulls the model toward the
    bound from one side only -- a clamped point can be "missed" from above but
    never from below -- so the pull does not average out, and the parameters the
    channel informs are biased toward it. This is the default because it is what
    the previous fits did, and changing a default silently would change every
    artifact id that depends on it.

    `one_sided` says what the datum actually asserts, and the statement is about
    the ESTIMATOR rather than about the concentration. The recorded value sits on
    a floor; what that tells you is that the calibrated estimate fell at or below
    the floor. The concentration itself is non-negative -- zero is its LOWER
    bound, not an upper one -- and the estimate can dip beneath it because the
    estimate is sensitivity x (counts - background) plus noise, not a
    concentration. So a model prediction at or below the floor is consistent with
    the observation and contributes nothing; only a prediction above it is a
    misfit. That is the censored-least-squares residual, and it removes the
    one-directional pull without inventing a value for the point.

    The `max(., 0)` is not differentiable at the bound, which is fine here:
    trust-region least squares needs a subgradient, and the kink is measure-zero
    in the parameters. Using a smooth surrogate would trade a real property for
    a cosmetic one.

    WHEN THIS IS A NO-OP, which is worth knowing before reaching for it. The
    one-sided residual differs from the plain one only where the model predicts
    BELOW the bound. For the CO-oxidation data this was written on the bound is exactly zero and
    the irreversible mechanism's CO2 production is a rate constant times a
    non-negative coverage, so the prediction is never below it and the two
    treatments coincide exactly. The consequence is not a limitation of this code
    but a fact about the data: **a clamp at zero cannot be repaired by a better
    likelihood when the model cannot predict below zero.** Undoing it requires
    the pre-clamp value, which means the raw counts.

    It does bite in two cases that will arrive. A bound above zero -- an
    instrument detection limit rather than a background subtraction -- leaves room
    for the model to sit under it. And a mechanism whose net production can go
    negative, such as the reversible-closure variant where CO2 readsorption is
    free, can predict below zero at a bound of zero.
    """
    if censoring not in CENSORING_TREATMENTS:
        raise ValueError(
            f"censoring must be one of {CENSORING_TREATMENTS}, got {censoring!r}"
        )
    _integrate, production = _int.compile_integrator(
        mech, solver or _int.DEFAULT_SOLVER)
    n_k = mech.n_constants
    theta0 = _int.clean_surface(mech)
    y = jnp.asarray(run.y)
    observed = jnp.asarray(run.observed)

    # A closed reverse constant is computed at THIS RUN's temperature from the
    # gas tables and the other constants, inside the traced function -- so its
    # dependence on the fitted parameters flows through the Jacobian and the
    # covariance sees the coupling. Built once per run: the closure map is an
    # affine function of the log-constants whose coefficients depend only on
    # (mechanism, temperature).
    cmap = _thermo.closure_map(mech, run.temperature_K) if mech.derived_names else None

    use_mask = (censoring == "one_sided" and run.censored is not None
                and run.censored.any())
    if use_mask:
        mask = jnp.asarray(run.censored)
        bound = float(run.censoring_bound)

    # The model is integrated on the grid and READ AT THE MEASUREMENT TIMES.
    # Built once, outside `predict`, so the branch is a compile-time constant and
    # a synthetic run whose observation already sits on the grid pays nothing.
    if run.scored_on_grid:
        def _at_observed(rate):
            return rate
    else:
        grid_t = jnp.asarray(run.grid_t)
        obs_t = jnp.asarray(run.observed_t)

        def _at_observed(rate):
            return jnp.interp(obs_t, grid_t, rate)

    def _require_full_vector(log10_params):
        """JAX CLAMPS an out-of-range index instead of raising. Guard the slot.

        `log10_params[n_k]` is the scale. Hand this closure a vector of only
        `n_k` entries -- the constants without the scale, which is the natural
        mistake because every other API here takes exactly that -- and NumPy
        would raise IndexError while `jnp` silently returns element `n_k - 1`.
        The scale then reads the last RATE CONSTANT, the residual is computed
        for a different model, and nothing anywhere says so.

        It cost a full profile-likelihood run on 2026-09-04: every walk was
        minimising the wrong function, and the only symptom was the profiler's
        own `reference_moved` coming back at 100% -- a diagnostic that exists
        for an unrelated reason and happened to catch this.

        Costs nothing at run time: shapes are static under tracing, so this
        raises while the graph is being built, not per evaluation.
        """
        shape = getattr(log10_params, "shape", None)
        n = shape[0] if shape else len(log10_params)
        if n != n_k + 1:
            raise ValueError(
                f"this residual takes {n_k + 1} values -- {n_k} log10 rate "
                f"constants and then log10_scale -- but got {n}. A short vector "
                "does not raise under JAX: the scale slot would silently read "
                f"{'the last rate constant' if n == n_k else 'another element'}."
            )

    def predict(log10_params):
        _require_full_vector(log10_params)
        if cmap is not None:
            k = cmap.extend_log10(log10_params[:n_k])
        else:
            k = 10.0 ** log10_params[:n_k]
        scale = 10.0 ** log10_params[n_k]
        return _at_observed(
            scale * production(k, y, run.dt, theta0, run.observed_species))

    def residual(log10_params):
        _require_full_vector(log10_params)
        plain = predict(log10_params) - observed
        if not use_mask:
            return plain
        # A clamped datum says the calibrated ESTIMATE fell at or below the
        # floor. A prediction at or below the floor is consistent with that, so
        # there is nothing to penalise; only a prediction above it is a miss.
        # (This is the sign of d/dmu of -log P(estimate <= floor), which
        # increases with mu.)
        one_sided = jnp.maximum(predict(log10_params) - bound, 0.0)
        return jnp.where(mask, one_sided, plain)

    def newton_worst(log10_params):
        # The integrator's convergence certificate at one parameter vector.
        _require_full_vector(log10_params)
        if cmap is not None:
            k = cmap.extend_log10(log10_params[:n_k])
        else:
            k = 10.0 ** log10_params[:n_k]
        _traj, worst = _integrate(k, y, run.dt, theta0)
        return float(worst)

    return predict, residual, newton_worst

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
    # coercing the gap would put every sample of the run at t = 0 rather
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


#: Seconds of the pre-pulse feed simulated, not scored, before the first pulse
#: of a windowed run: the surface starts clean at the window's first row and
#: relaxes to its pre-pulse state (adsorption under the O2 feed is complete in
#: well under a second at the temperatures fitted so far). A constant of the window,
#: hashed through the tool's `pulses` parameter.
PULSE_BUFFER_S = 5.0


def window(run, start_time=None, end_time=None, *, buffer_s=PULSE_BUFFER_S):
    """The run cut to the scored interval [start_time, end_time], in the record's clock (s).

    Stamps inside the interval are scored; the integrator starts `buffer_s`
    before `start_time` (or at the record's start, whichever is later) from a
    clean surface, so the initial condition has washed out by the first scored
    stamp. Either bound may be None: the record's own start or end. The steady
    dead time before the first forcing pulse carries no information about the
    constants (the product signal is flat there) and scoring it only inflates the
    sample count, which is why a window starts just before the first rising edge
    of the forcing. Measured 2026-09-29 on PRBS data: a window
    of several pulses keeps every constant of a reduced model identifiable at
    a fraction of the cost of the full record.

    The buffer washes out a clean-surface start. Before the first pulse the
    surface relaxes under a constant feed, so 5 s is ample; a start_time in the
    middle of a pulse train asks more of it, and the buffer is then part of what
    the window means -- which is why it is a constant, not a knob.
    """
    import dataclasses

    grid_t = np.asarray(run.grid_t)
    observed_t = np.asarray(grid_t if run.observed_t is None else run.observed_t)
    t0 = float(grid_t[0]) if start_time is None else float(start_time)
    t1 = float(grid_t[-1]) if end_time is None else float(end_time)
    if t1 <= t0:
        raise ValueError(f"{run.label}: end_time {t1} s is not after start_time {t0} s")
    grid = (grid_t >= t0 - buffer_s - 1e-9) & (grid_t <= t1 + 1e-9)
    stamps = (observed_t >= t0 - 1e-9) & (observed_t <= t1 + 1e-9)
    if grid.sum() < 2 or not stamps.any():
        raise ValueError(
            f"{run.label}: the window {t0}-{t1} s holds no measurement; the record spans "
            f"{grid_t[0]:.2f}-{grid_t[-1]:.2f} s")
    return dataclasses.replace(
        run, label=run.label, y=np.asarray(run.y)[grid], grid_t=grid_t[grid],
        observed=np.asarray(run.observed)[stamps], observed_t=observed_t[stamps],
        censored=None if run.censored is None else np.asarray(run.censored)[stamps])


def run_from(mech, document, table, dt, observed_species="CO2"):
    """Resample one dataset's channels onto the integrator's uniform grid.

    The driving signal is assembled in the MECHANISM's gas order, so a mechanism
    naming different species picks up the right columns without any change here.
    A species the mechanism declares but the dataset does not measure is fed as
    zero, which is correct for a product that starts absent and is the honest
    failure mode for anything else -- it shows up immediately as a bad fit rather
    than as a silently wrong column.

    **Every channel is resampled onto ONE grid**, spanning the interval all of
    them cover. This used to be one resampling call per channel, each building
    its own grid from its own first stamp -- so index `i` meant a DIFFERENT
    absolute time in each column, and the fitted channel sat against the driving
    ones with a constant offset equal to the mass-stagger. That is a tenth of a
    second or so between two masses of one scan, and it is not a rounding error:
    measured 2026-08-31 at a fixed parameter vector on a short window, rolling the
    observed channel back by the samples the stagger amounts to raised the CO2
    R2 markedly, with a sharp peak there and nowhere else. Every differential fit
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
    # until 2026-09-03 -- has two consequences, both measured on real PRBS runs.
    # (a) The objective becomes a function of `dt`: a finer step scores
    # proportionally more residual points from the same samples, so refining the
    # step changes what is being minimised rather than only how accurately it is
    # integrated. That is why the fitted constants moved by more than a decade
    # across a dt sweep while the fit quality barely moved. (b) Replicating each
    # datum ~m times leaves s^2 alone but scales J^T J by m, so every standard
    # error came out sqrt(m) too small -- a factor of several at the steps used.
    #
    # The axial path (`axial_fit.axial_run_from` in tcat-fit) had this right from
    # the start. The one-grid rule above is UNCHANGED and still load-bearing: it
    # is about the DRIVING channels sharing a clock with each other, which they
    # still do.
    t_obs, v_obs = present[observed_species]
    inside = (t_obs >= grid[0]) & (t_obs <= grid[-1])
    if inside.sum() < 16:
        raise ValueError(
            f"dataset {document.get('dataset_id')}: only {int(inside.sum())} "
            f"{observed_species} samples fall inside the span every channel covers; "
            "too few to fit")

    censored, bound = _censoring_for(document, table, observed_species, t_obs[inside])
    physical, missing = record_log10_scale(document)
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
        physical_log10_scale=physical,
        scale_missing=tuple(missing),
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
    #
    # A target time that IS a source stamp takes that sample's own flag. The
    # bracketing rule alone read an exact stamp as bracketed by the sample before
    # it (searchsorted's left side), so the first sample of every censored stretch
    # -- and every isolated censored sample -- was dropped from the mask.
    target_t = np.asarray(target_t, dtype=float)
    index = np.clip(np.searchsorted(source_t, target_t), 0, len(flags) - 1)
    exact = source_t[index] == target_t
    lower = np.clip(index - 1, 0, len(flags) - 1)
    bracketed = flags[lower] & flags[index]
    return np.where(exact, flags[index], bracketed), float(censoring.get("lower_bound", 0.0))


# --------------------------------------------------------------------------- #
# The axial reactor's view of a dataset
# --------------------------------------------------------------------------- #

def bed_from(document: dict):
    """The packed-bed geometry, as an `axial.Bed`.

    Sibling of `temperature_K`: same document, one key over. The bed block was
    added to the protocol schema precisely because a reactor model cannot run
    without it and the numbers previously existed only inside the reference
    analysis code -- so its absence here is a data gap to be named, not defaulted around.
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
    the record's -- `total_flow_sccm` is the CARRIER flow (the reference model's QN).
    The flow through the bed is carrier + injector, which is what the reference
    model's QT confirms. Renaming the record field would misstate what the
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
        # steady species' value (O2) is the CARRIER stream's own fraction --
        # the reference model's fO2, straight from the workbook -- while the
        # tracer's (Ar) is the measured MIXED-feed fraction, fAr x QS/QT. The
        # reference trajectory confirms both readings. So the carrier
        # composition is taken verbatim, not re-inflated.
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
        raise ValueError(
            f"dataset {document.get('dataset_id')} declares {species} ({y_col}) as "
            f"censored but its flag column {flag_column!r} is not in the data; the "
            "declaration cannot be acted on without the mask")
    stamps = np.asarray(table[t_col], dtype=float)
    values = np.asarray(table[y_col], dtype=float)
    flags = np.asarray(table[flag_column], dtype=float)
    keep = np.isfinite(stamps) & np.isfinite(values)
    bound = declaration.get("lower_bound")
    return flags[keep] > 0.5, (float(bound) if bound is not None else None)


# ----------------------------------------------------------------------------
# Sorting a fit's provenance inputs into specification, data and seeds.
#
# Every tool that rebuilds a fit's residual from its provenance (the profile,
# the reduction ladder) and the fitter itself has to answer the same question
# about each input after the specification: is it data, or a seed? A seed is
# RECORDED but not NEEDED (contract 0.4.0: an anchor is a seed, not audited), so
# a store may lack it; data is needed, so its absence must refuse. Each tool used
# to answer this inline, and they drifted: two of them knew a fit anchor
# (`report.json`, no `dataset.json`) but not a reduction rung's parent seed
# (`reduce-report.json`, no `dataset.json`) and read the seed as a dataset -- a
# FileNotFoundError traceback instead of an answer. One definition, here, because
# this is the module every such tool already imports. Stdlib only.
# ----------------------------------------------------------------------------

#: Artifact-id prefixes of the tools whose artifacts a fit takes only as SEEDS, never
#: as data: a fit (its report is an anchor), a profile (its report.json is an anchor
#: carrying the walk's best point), a reduction (its parent-seed.json). An absent
#: input with one of these prefixes was a seed, so the residual does not need it.
SEED_PREFIXES = ("fit", "prof", "red")

ANCHOR = "anchor"            # report.json and no dataset.json
PARENT_SEED = "parent-seed"  # reduce-report.json and no dataset.json
ABSENT_SEED = "absent-seed"  # not in this store; a seed by its minting tool


class FitInputsError(ValueError):
    """The fit's inputs cannot be sorted, or a needed one is missing. The message
    names the input."""


@dataclass(frozen=True)
class FitInputs:
    #: input 0: the specification (a tcat-spec artifact, or a reduction's child)
    spec: str
    #: the data inputs, in provenance order -- the runs the residual is built from
    data: tuple
    #: (artifact id, kind, input index) for every seed, kind one of ANCHOR,
    #: PARENT_SEED, ABSENT_SEED; the index is the input's position in the provenance
    seeds: tuple


def classify_fit_inputs(store, record: dict) -> FitInputs:
    """Sort `record["inputs"]` (a fit's provenance, or a fit's own `--in` list).

    The rule for a present input after the specification: no `dataset.json` plus
    `reduce-report.json` is a parent seed, no `dataset.json` plus `report.json` is
    an anchor, anything else is data. An ABSENT input is a seed when its prefix is
    a seed-minting tool's (`SEED_PREFIXES`) and refused otherwise, by name, because
    the residual cannot be rebuilt without it. The fitter itself needs the seed it
    is given, so it refuses ABSENT_SEED; a tool rebuilding a recorded fit skips it.

    `store` needs `exists(id)` and `get(id) -> path`.
    """
    inputs = list(record.get("inputs") or [])
    if not inputs:
        raise FitInputsError("the fit's provenance names no inputs; input 0 must be its "
                             "specification")
    found, seeds = [], []
    for index, artifact_id in enumerate(inputs[1:], start=1):
        if not store.exists(artifact_id):
            if artifact_id.split("-", 1)[0] in SEED_PREFIXES:
                seeds.append((artifact_id, ABSENT_SEED, index))
                continue
            raise FitInputsError(
                f"input {index} of the fit ({artifact_id}) is not in this store, and it is "
                "data, not a seed: the fit's residual cannot be rebuilt without it. Pull it "
                "into the store first.")
        directory = Path(store.get(artifact_id))
        if not (directory / "dataset.json").exists():
            if (directory / "reduce-report.json").exists():
                seeds.append((artifact_id, PARENT_SEED, index))
                continue
            if (directory / "report.json").exists():
                seeds.append((artifact_id, ANCHOR, index))
                continue
        found.append(artifact_id)
    if not found:
        raise FitInputsError("the fit's provenance names no data artifact after the "
                             "specification")
    return FitInputs(spec=inputs[0], data=tuple(found), seeds=tuple(seeds))
