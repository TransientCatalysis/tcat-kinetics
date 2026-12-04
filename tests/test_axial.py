"""The axially-dispersed packed-bed reactor.

The load-bearing test here is `test_the_reference_trajectory_is_reproduced`. Every
other implementation in this repository is checked against a property, an analytic
limit, or another piece of our own code; this one is checked against an independent
implementation, written by other people, in another language (Penn State's MATLAB
reactor model, of which `axial.py` is a port). That is the only check that can catch a shared
misunderstanding rather than a coding slip -- which is exactly the failure mode a
reactor model is prone to, because a wrong reactor still produces a smooth curve that
fits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import axial as ax
from tcat_kinetics import inlet as inl
from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics import transport as tr

#: The reference trajectory is another group's unpublished result, so it is not in this
#: repository. Whoever holds it points TCAT_AXIAL_REFERENCE at the file; without it these
#: tests are skipped BY NAME below, never passed.
FIXTURE = Path(os.environ.get("TCAT_AXIAL_REFERENCE")
               or Path(__file__).parent / "fixtures" / "axial_reference.npz")
from _examples import SPECS

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason="the external axial reference trajectory is not distributed with this repository; "
           "set TCAT_AXIAL_REFERENCE to its path to run these tests",
)

#: Which saved field is which species' outlet. The reference's names are not obvious: `CO2f`
#: is molecular OXYGEN (C-O2-f), `CCO2f` is carbon dioxide (C-CO2-f).
FIELD = {"CO": "CCOf", "O2": "CO2f", "CO2": "CCO2f"}


@pytest.fixture(scope="module")
def ref():
    return np.load(FIXTURE)


@pytest.fixture(scope="module")
def bed(ref):
    s = lambda k: float(ref[k])
    return ax.Bed(length_m=s("Hb"), diameter_m=s("Di"), void_fraction=s("void"),
                  particle_diameter_m=s("dp"), catalyst_mass_kg=s("mc"),
                  site_density_mol_per_kg=s("Ct"))


@pytest.fixture(scope="module")
def psu_mechanism():
    """The reference model's five-step network, on its activity basis.

    The shipped spec declares mole fractions; the reference's rate expressions carry `R T C`,
    i.e. partial pressure in pascals. Same mechanism, different units on the gas
    activity -- and therefore different units on every adsorption rate constant, so
    the basis has to match before any constant can be compared with theirs.
    """
    document = json.loads(
        (SPECS / "model-spec-co-ox-reversible-full.json").read_text(encoding="utf-8")
    )
    document["mechanism"]["activity_basis"] = "partial_pressure"
    return mech_mod.from_document(document)


def _dispersion(ref, bed):
    """The axial dispersion coefficient of the reference's own bed and feed, computed
    from its geometry and gas properties -- so no test carries a number of that bed."""
    s = lambda k: float(ref[k])
    names = ["CO", "O2", "CO2", "He", "Ar"]
    binary = tr.binary_diffusivity_matrix(names, s("T"), s("P"))
    y = np.array([s("yCO"), s("yO2"), s("yCO2"), 0.0, s("yAr")])
    y[3] = 1.0 - y.sum()
    molecular = tr.wilke_mixture_diffusivity(y, binary)[4]
    us0 = s("QT") / bed.area_m2
    return float(tr.axial_dispersion(molecular, us0, bed.particle_diameter_m,
                                     bed.void_fraction))


def _operators(ref, bed, mech, grid, dt):
    s = lambda k: float(ref[k])
    return ax.build_operators(
        mech, bed, grid, temperature_K=s("T"), pressure_Pa=s("P"),
        feed_mol_frac={"CO": s("yCO"), "O2": s("yO2"), "CO2": 0.0, "Ar": s("yAr")},
        total_flow_m3_s=s("QT"), dt=dt, carrier="He", tracer="Ar",
        injector_fraction=s("fCO"), injector_species="CO")


def _replay(ref, bed, mech, n_nodes, dt, velocity="psu-variable", tend=None):
    grid = ax.AxialGrid(n_nodes=n_nodes, outlet="psu")
    t_ref = ref["tR"]
    grid_t = np.arange(0.0, (tend if tend else t_ref[-1]) + dt, dt)
    columns = [np.interp(grid_t, t_ref, ref[name])
               for name in ("COinput", "O2input", "CO2input")]
    feed = jnp.asarray(np.stack(columns, axis=1))
    ops = _operators(ref, bed, mech, grid, dt)
    integrate, _outlet = ax.compile_axial_integrator(mech, bed, grid, ops,
                                                     velocity=velocity)
    theta0, c0 = ax.clean_bed(mech, grid)
    gas, theta, _worst = integrate(jnp.asarray(ref["k5stepf"], dtype=float), feed, theta0, c0)
    return grid_t, np.asarray(gas), np.asarray(theta)


def _outlet_error(ref, grid_t, gas):
    """Per-species RMSE at the outlet, as a fraction of the reference's own range."""
    out = {}
    for column, species in enumerate(("CO", "O2", "CO2")):
        stamps = ref["tsample" + species]
        ours = np.interp(stamps, grid_t, gas[:, -1, column])
        theirs = np.interp(stamps, ref["ts2"], ref[FIELD[species]][:, -1])
        span = theirs.max() - theirs.min()
        out[species] = float(np.sqrt(np.mean((ours - theirs) ** 2)) / span)
    return out


# --------------------------------------------------------------------------- #
# The reference check
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_the_reference_trajectory_is_reproduced(ref, bed, psu_mechanism):
    """Every outlet channel within 1% of the reference's own range, at its fitted constants.

    1% rather than something tighter because two differences remain by choice: the
    dispersion coefficient is evaluated once at the feed composition where the reference
    recomputes it per node per step, and the expansion correction is explicit where
    theirs is inside the implicit solve. Both are named in `axial.py`. Tightening the
    tolerance would mean removing them, not tuning.
    """
    grid_t, gas, _ = _replay(ref, bed, psu_mechanism, 21, 2e-3)
    error = _outlet_error(ref, grid_t, gas)
    assert error["CO"] < 0.01, error
    assert error["O2"] < 0.01, error
    assert error["CO2"] < 0.01, error


@pytest.mark.slow
def test_freezing_the_velocity_costs_the_oxygen_channel(ref, bed, psu_mechanism):
    """The expansion correction is not a refinement; it is most of the O2 response.

    Opening the injector raises the total flow by several percent, which dilutes the
    carrier. Oxygen IS the carrier's cargo, so its whole pulse-synchronous structure
    is that dilution -- freezing the velocity does not blur it, it removes it. CO and
    CO2 barely notice, which is why this is easy to miss on a CO2-only fit.
    """
    _, frozen, _ = _replay(ref, bed, psu_mechanism, 21, 2e-3, velocity="frozen")
    grid_t, varying, _ = _replay(ref, bed, psu_mechanism, 21, 2e-3)
    bad = _outlet_error(ref, grid_t, frozen)
    good = _outlet_error(ref, grid_t, varying)
    assert bad["O2"] > 10 * good["O2"], (bad, good)
    assert good["O2"] < 0.01


def test_an_unstable_courant_number_is_refused_not_integrated(ref, bed, psu_mechanism):
    """A NaN trajectory would reach the optimiser as one failed multistart, not an error.

    `fit_run` catches a non-finite cost per start and moves on, so an unstable
    discretisation would degrade a fit silently rather than stopping it.
    """
    grid = ax.AxialGrid(n_nodes=101, outlet="psu")
    ops = _operators(ref, bed, psu_mechanism, grid, 1e-3)
    with pytest.raises(ValueError, match="Courant"):
        ax.compile_axial_integrator(psu_mechanism, bed, grid, ops)


def test_the_courant_error_says_to_coarsen_the_grid(ref, bed, psu_mechanism):
    """Refining is the usual fix and here it is the opposite of one.

    The message has to say so, because the instinct on an unstable PDE is to add
    nodes, and that makes this worse.
    """
    grid = ax.AxialGrid(n_nodes=101, outlet="psu")
    ops = _operators(ref, bed, psu_mechanism, grid, 1e-3)
    with pytest.raises(ValueError) as caught:
        ax.compile_axial_integrator(psu_mechanism, bed, grid, ops)
    assert "COARSEN" in str(caught.value)


# --------------------------------------------------------------------------- #
# Transport, with no chemistry in the way
# --------------------------------------------------------------------------- #

def test_the_tracer_channel_is_reproduced_with_no_fitted_parameters(ref, bed):
    """Argon is inert and co-fed, so its outlet measures transport and nothing else.

    The dispersion coefficient here is computed from geometry and gas properties, not
    fitted, so this either works or it does not. It is the cheapest falsification of
    everything built on top.
    """
    s = lambda k: float(ref[k])
    dispersion = _dispersion(ref, bed)

    stamps = np.concatenate([[0.0], ref["timeAr"] + s("steady")])
    measured = np.concatenate([[ref["CoutAr"][0]], ref["CoutAr"]])
    dt = 5e-3
    grid_t = np.arange(0.0, stamps[-1] + dt, dt)
    feed = np.clip(inl.tracer_shift(stamps, measured, grid_t,
                                    residence_time_s=s("tao")), 0.0, None)
    out = ax.simulate_tracer(bed, ax.AxialGrid(n_nodes=21, outlet="psu"), feed, dt,
                             dispersion=dispersion, total_flow_m3_s=s("QT"))
    predicted = np.interp(ref["timeAr"] + s("steady"), grid_t, out)
    span = ref["CoutAr"].max() - ref["CoutAr"].min()
    rmse = np.sqrt(np.mean((predicted - ref["CoutAr"]) ** 2))
    assert rmse / span < 0.01, rmse / span


def test_a_step_input_eventually_fills_the_bed_to_the_inlet_value(ref, bed):
    """Conservation, in the only form that needs no reference: with no reaction and a
    held inlet, the outlet must reach the inlet exactly. Any imbalance in the
    discretisation shows up as a plateau that is not 1."""
    dt = 2e-3
    feed = np.ones(int(3.0 / dt))
    out = ax.simulate_tracer(bed, ax.AxialGrid(n_nodes=21, outlet="convective"),
                             feed, dt, dispersion=_dispersion(ref, bed),
                             total_flow_m3_s=float(ref["QT"]))
    assert abs(out[-1] - 1.0) < 1e-6, out[-1]


def test_less_dispersion_delays_the_breakthrough(ref, bed):
    """The dispersion coefficient must act like dispersion.

    A sign error or a factor on D_L still produces a smooth breakthrough curve, so
    the direction has to be asserted: a less dispersive bed runs closer to plug flow,
    and its front arrives later and steeper.
    """
    dt = 1e-3
    feed = np.ones(int(1.0 / dt))
    grid = ax.AxialGrid(n_nodes=41, outlet="convective")
    weak = ax.simulate_tracer(bed, grid, feed, dt, dispersion=1e-6,
                              total_flow_m3_s=float(ref["QT"]))
    strong = ax.simulate_tracer(bed, grid, feed, dt, dispersion=1e-3,
                                total_flow_m3_s=float(ref["QT"]))
    arrival = lambda y: int(np.argmax(y > 0.5))
    assert arrival(weak) > arrival(strong)


def test_the_reference_outlet_closure_costs_only_a_transient(ref, bed):
    """The reference drops the convective term in the last cell, leaving it no outflow.

    Reproducing their constants means reproducing their discretisation, so `psu` is
    the default -- but the defect should be measured rather than inherited silently.
    It is benign in a specific, checkable way: a uniform field still satisfies the
    broken cell's balance, so BOTH closures reach the inlet value exactly at steady
    state and they differ only while a front is passing. The transient gap shrinks
    with refinement, which is what makes this a one-cell discretisation error rather
    than a difference in the model being fitted.

    That matters because the fit is scored on a transient, so "vanishes at steady
    state" is not by itself reassuring. The size is what settles it, and it depends
    strongly on how sharp the front is: on a step input it is of order a percent of
    amplitude at 21 nodes, but on a real measured inlet -- already smeared by the bed
    and band-limited by the instrument's scan cycle -- it is roughly ten times smaller,
    and falls further with more nodes. At the operating resolution, matching the
    reference here costs nothing measurable.
    """
    dt = 1e-3
    step = np.ones(int(1.0 / dt))

    s = lambda k: float(ref[k])
    stamps = np.concatenate([[0.0], ref["timeAr"] + s("steady")])
    measured = np.concatenate([[ref["CoutAr"][0]], ref["CoutAr"]])
    grid_t = np.arange(0.0, stamps[-1] + dt, dt)
    real = np.clip(inl.tracer_shift(stamps, measured, grid_t,
                                    residence_time_s=s("tao")), 0.0, None)

    dispersion = _dispersion(ref, bed)

    def gap(n_nodes, feed):
        out = []
        for closure in ("psu", "convective"):
            out.append(ax.simulate_tracer(
                bed, ax.AxialGrid(n_nodes=n_nodes, outlet=closure), feed, dt,
                dispersion=dispersion, total_flow_m3_s=s("QT")))
        return out[0], out[1], float(np.abs(out[0] - out[1]).max())

    sharp, smooth = [], []
    for n_nodes in (21, 41, 81):
        theirs, ours, d = gap(n_nodes, step)
        # Uniform is a steady state of both closures, so both must land on the inlet.
        assert abs(theirs[-1] - 1.0) < 1e-9, n_nodes
        assert abs(ours[-1] - 1.0) < 1e-9, n_nodes
        sharp.append(d)
        smooth.append(gap(n_nodes, real)[2] / (real.max() - real.min()))

    assert sharp[0] < 0.02, sharp
    assert sharp[0] > sharp[1] > sharp[2], sharp
    # The real signal is where the fit lives, and there it is an order of magnitude
    # smaller than the step-input figure.
    assert smooth[0] < 0.005, smooth
    assert smooth[-1] < 1e-4, smooth


# --------------------------------------------------------------------------- #
# Properties the reactive model must hold whatever the mechanism
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_the_site_balance_holds_at_every_node_and_every_time(ref, bed, psu_mechanism):
    """Sum below one site's worth everywhere; coverages non-negative to
    within discretisation error. The 2026-08-29 step rework returns the
    CONVERGED backward-Euler root instead of a clamped iterate, and the exact
    root of the discrete equations can sit a few 1e-4 below zero on a stiff
    component within a step -- backward Euler does not guarantee positivity.
    That excursion is the honest discrete solution (the old step silently
    clamped it, which is what broke the tangents); the invariant that must
    hold exactly is the site TOTAL, which the vacancy-as-remainder
    construction enforces."""
    _, _, theta = _replay(ref, bed, psu_mechanism, 21, 2e-3, tend=20.0)
    total = theta.sum(axis=-1)
    assert np.all(total <= 1.0 + 1e-9), total.max()
    assert np.all(theta >= -2e-3), theta.min()


@pytest.mark.slow
def test_the_conditioning_period_leaves_the_bed_uniform(ref, bed, psu_mechanism):
    """Before the first pulse the inlet is constant, so the bed must be flat.

    The reference prepends a period of pure O2/He so the surface reaches a defined state
    rather than being fitted from an arbitrary one. A gradient during that window
    would mean the conditioning had not converged, and every constant afterwards
    would be reading a start-up transient.
    """
    _, _, theta = _replay(ref, bed, psu_mechanism, 21, 2e-3, tend=50.0)
    late = theta[-1]
    assert np.ptp(late, axis=0).max() < 1e-6, np.ptp(late, axis=0)
    # ...and it is a real surface, not an empty one: oxygen has taken the sites.
    assert late[:, psu_mechanism.adsorbates.index("O*")].min() > 0.1


@pytest.mark.slow
def test_coverage_is_strongly_non_uniform_once_the_pulses_start(ref, bed,
                                                                psu_mechanism):
    """The whole reason this module exists.

    A differential model asserts one coverage for the entire bed. If the axial model
    agreed, it would be an expensive way to reach the same answer -- so the size of
    the gradient is the thing to measure, and it is not a correction: CO* spans a large
    fraction of a monolayer between inlet and outlet at the peak of a pulse. The inlet
    saturates with CO while the outlet is still oxygen-covered, and since every rate
    is nonlinear in coverage, a single lumped value cannot stand for both.

    Compared against the reference's own field rather than a threshold picked here.
    """
    _, _, theta = _replay(ref, bed, psu_mechanism, 21, 2e-3, tend=80.0)
    co_star = theta[:, :, psu_mechanism.adsorbates.index("CO*")]
    ours = float(np.ptp(co_star, axis=1).max())
    theirs = float(np.ptp(ref["theCOaf"], axis=1).max())
    assert ours > 0.2, ours
    assert abs(ours - theirs) / theirs < 0.25, (ours, theirs)


@pytest.mark.slow
def test_the_trajectory_is_differentiable_and_matches_a_finite_difference(
        ref, bed, psu_mechanism):
    """Exact sensitivities are the main thing this has over the reference.

    `fit.py`, `campaign.py` and `design.py` all take `jax.jacfwd` straight through
    the trajectory; if the split or the cached propagator ever broke that, every one
    of them would degrade quietly rather than fail.
    """
    grid = ax.AxialGrid(n_nodes=11, outlet="psu")
    dt = 4e-3
    t_ref = ref["tR"]
    grid_t = np.arange(0.0, 8.0 + dt, dt)
    columns = [np.interp(grid_t, t_ref, ref[name])
               for name in ("COinput", "O2input", "CO2input")]
    feed = jnp.asarray(np.stack(columns, axis=1))
    ops = _operators(ref, bed, psu_mechanism, grid, dt)
    _integrate, outlet = ax.compile_axial_integrator(psu_mechanism, bed, grid, ops)
    theta0, c0 = ax.clean_bed(psu_mechanism, grid)
    base = np.asarray(ref["k5stepf"], dtype=float)

    def predict(scale):
        return outlet(jnp.asarray(base) * jnp.exp(scale), feed, theta0, c0, "CO2")

    analytic = np.asarray(jax.jacfwd(predict)(0.0))
    assert np.all(np.isfinite(analytic))
    h = 1e-6
    numeric = (np.asarray(predict(h)) - np.asarray(predict(-h))) / (2 * h)
    scale = max(np.abs(analytic).max(), 1e-300)
    assert np.abs(analytic - numeric).max() / scale < 1e-6


# --------------------------------------------------------------------------- #
# Configuration is refused, not approximated
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kwargs, match", [
    ({"n_nodes": 2}, "at least 3"),
    ({"convection": "quick"}, "convection scheme"),
    ({"outlet": "danckwerts"}, "outlet closure"),
])
def test_an_unimplemented_discretisation_is_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ax.AxialGrid(**kwargs)


def test_a_bed_that_is_more_solid_than_volume_is_refused():
    with pytest.raises(ValueError, match="void fraction"):
        tr.bed_void_fraction(1.0, 2000.0, 1.0, 2710.0, 1e-9)


def test_an_unimplemented_inlet_reconstruction_is_refused():
    with pytest.raises(ValueError, match="not implemented"):
        inl.reconstruct([0.0, 1.0], [0.0, 1.0], [0.5], residence_time_s=0.0,
                        injector_fractions={"Ar": 0.05}, carrier_fractions={},
                        carrier_flow=1.0, method="deconvolution")


def test_a_tracer_that_is_not_co_fed_is_refused():
    """A tracer in the carrier measures nothing about the switching, so accepting one
    would produce a flat inlet and a fit that blamed the kinetics for it."""
    with pytest.raises(KeyError, match="not in injector_fractions"):
        inl.reconstruct([0.0, 1.0], [0.0, 1.0], [0.5], residence_time_s=0.0,
                        injector_fractions={"CO": 0.5}, carrier_fractions={"Ar": 0.05},
                        carrier_flow=1.0, tracer="Ar")
