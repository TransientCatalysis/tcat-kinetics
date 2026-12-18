"""What the bed holds when a run begins: `bed_start` (`axial.BED_STARTS`).

`clean` is the reference's convention and the default: an empty tube and a bare
surface, then the inlet is switched on. Its first feed front is the sharpest a run
ever sees, and on tcat-kinetics#7's real-data sweep it was where the transport
undershoot and the negative coverages lived. `feed` starts the bed as a reactor
that has run on its first inlet row for a long time: that row in the gas at every
node, the steady surface under it. These tests pin what `feed` means and that it is
refused where it would be a state the equations do not hold.

Everything here is the invented example bed (`make_axial_golden.py`) and the
synthetic stress case of tcat-kinetics#7: no measured data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                             # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_axial_golden as g                                       # noqa: E402
from test_axial_surface_step import GATED, _stress                  # noqa: E402
from tcat_kinetics import axial as ax                               # noqa: E402
from tcat_kinetics.integrate import NEWTON_ADMISSIBLE               # noqa: E402


def _golden(bed_start, surface_step=ax.DEFAULT_SURFACE_STEP):
    mech, bed, grid, op, k, inlet, theta0, c0, reactor = g.problem()
    integrate, outlet = ax.compile_axial_integrator(
        mech, bed, grid, op, velocity=reactor["velocity"], rate_basis=reactor["rate_basis"],
        surface_step=surface_step, bed_start=bed_start)
    return integrate, outlet, (k, inlet, theta0, c0), op


def test_an_unknown_bed_start_is_refused_by_name():
    mech, bed, grid, op, *_, reactor = g.problem()
    with pytest.raises(ValueError, match="bed_start 'warm'"):
        ax.compile_axial_integrator(mech, bed, grid, op, bed_start="warm")


def test_the_default_start_is_the_clean_bed_and_computes_what_it_always_did():
    """Absent means `clean`, bit for bit: every artifact minted before the
    option existed was computed from the clean bed."""
    assert ax.DEFAULT_BED_START == "clean"
    default, _, args, _ = _golden(ax.DEFAULT_BED_START)
    mech, bed, grid, op, k, inlet, theta0, c0, reactor = g.problem()
    plain, _ = ax.compile_axial_integrator(
        mech, bed, grid, op, velocity=reactor["velocity"], rate_basis=reactor["rate_basis"])
    for a, b in zip(default(*args), plain(*args)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    theta, c, residual = default.start(*args)
    np.testing.assert_array_equal(np.asarray(theta), np.asarray(theta0))
    np.testing.assert_array_equal(np.asarray(c), np.asarray(c0))
    assert float(residual) == 0.0


def test_the_feed_start_is_the_first_inlet_row_over_a_steady_surface():
    integrate, _, args, op = _golden("feed")
    k, inlet, theta0, c0 = args
    theta, c, residual = integrate.start(*args)
    np.testing.assert_array_equal(np.asarray(c), np.tile(np.asarray(inlet[0]), (c.shape[0], 1)))
    assert np.ptp(np.asarray(theta), axis=0).max() == 0.0          # one surface, every node
    assert float(residual) < 1e-12
    assert np.asarray(theta).min() >= 0.0 and np.asarray(theta).sum(axis=1).max() <= 1.0 + 1e-12
    # the trajectory begins AT the start, and its certificate is clean
    gas, coverage, worst = integrate(*args)
    np.testing.assert_array_equal(np.asarray(gas[0]), np.asarray(c))
    np.testing.assert_array_equal(np.asarray(coverage[0]), np.asarray(theta))
    assert float(worst) <= NEWTON_ADMISSIBLE


def test_a_bed_held_at_its_feed_does_not_move_when_the_feed_does_not():
    """The stress case of #7 feeds one constant row. Started from that row's
    steady state, the bed is stationary: every later state is the start, and
    nothing leaves the physical region. The strongest check that `feed` is a
    steady state of the BED's discrete equations, not only of the surface's."""
    _clean, args, _ = _stress("upwind2", GATED)
    feed_integrate = _stress_under("feed")
    gas, coverage, worst = feed_integrate(*args)
    assert float(worst) <= NEWTON_ADMISSIBLE
    assert np.abs(np.asarray(gas) - np.asarray(gas[0])).max() <= 1e-9 * np.abs(np.asarray(gas[0])).max()
    assert np.abs(np.asarray(coverage) - np.asarray(coverage[0])).max() <= 1e-9
    excursions = feed_integrate.feasibility(*args)
    assert max(float(np.max(np.asarray(v))) for v in excursions.values()) == 0.0


def _stress_under(bed_start):
    """The stress case's integrator (`upwind2`, gated step) under `bed_start`."""
    import json

    from _examples import SPECS
    from test_axial_surface_step import STRESS_DT
    from tcat_kinetics import mechanism

    m = mechanism.from_document(json.loads(
        (SPECS / "model-spec-co-ox-axial-tst.json").read_text()))
    bed = ax.Bed(**g.BED)
    grid = ax.AxialGrid(n_nodes=11, convection="upwind2", outlet="psu")
    op = ax.build_operators(
        m, bed, grid, temperature_K=450., pressure_Pa=1e5,
        feed_mol_frac={"CO": 0., "O2": .2, "CO2": 0.}, total_flow_m3_s=100 * g.SCCM,
        dt=STRESS_DT, injector_species="CO", injector_fraction=.5)
    integrate, _ = ax.compile_axial_integrator(
        m, bed, grid, op, velocity="psu-variable", rate_basis="per-site",
        surface_step=GATED, bed_start=bed_start)
    return integrate


def test_the_feed_start_removes_the_startup_front_of_the_clean_bed():
    """On the golden bed the clean start's first front is the worst excursion of
    the run (gas -0.9%, coverages -1.4% in the first 0.5 s); started from the feed,
    what is left is the pulse edges, an order of magnitude smaller."""
    first = int(round(0.5 / g.DT))
    worst = {}
    for start in ("clean", "feed"):
        integrate, _, args, _ = _golden(start)
        f = integrate.feasibility(*args)
        worst[start] = max(float(np.max(np.asarray(f[name])[:first]))
                           for name in ("gas_after_transport", "surface_after_reaction"))
    assert worst["clean"] > 5e-3
    assert worst["feed"] < worst["clean"] / 10


def test_a_first_row_that_reacts_is_refused_by_the_certificate():
    """Uniform gas is a steady state of the bed only when nothing reacts. A first
    row carrying CO with the O2 is not one, so the start's residual -- measured
    over one transit, so no step size can hide it -- fails the run's certificate."""
    integrate, outlet, (k, inlet, theta0, c0), op = _golden("feed")
    reactive = inlet.at[0].set(inlet[0] + jnp.asarray([0.05, 0.0, 0.0]) * op["concentration_total"])
    _theta, _c, residual = integrate.start(k, reactive, theta0, c0)
    assert float(residual) > NEWTON_ADMISSIBLE
    assert float(integrate(k, reactive, theta0, c0)[2]) > NEWTON_ADMISSIBLE
    assert float(outlet.with_certificate(k, reactive, theta0, c0)[1]) > NEWTON_ADMISSIBLE


def test_the_feed_start_is_one_state_under_either_surface_step():
    """The hold always uses the gated step, so `feed` names one state whatever
    step the run then marches with."""
    a = _golden("feed")[0].start(*_golden("feed")[2])
    b = _golden("feed", GATED)[0].start(*_golden("feed", GATED)[2])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_the_outlet_derivative_through_the_feed_start_matches_finite_differences():
    """The start depends on the constants, so a fit's Jacobian runs through the
    hold. Its tangent is the implicit-function solve of each hold step; checked
    against a central difference on the outlet, one constant at a time."""
    _integrate, outlet, (k, inlet, theta0, c0), _ = _golden("feed")
    log10_k = jnp.log10(k)

    def trace(lk):
        return outlet.all(10.0 ** lk, inlet, theta0, c0)

    jac = np.asarray(jax.jacfwd(trace)(log10_k))
    h = 1e-4
    for j in range(len(log10_k)):
        e = jnp.zeros_like(log10_k).at[j].set(h)
        fd = (np.asarray(trace(log10_k + e)) - np.asarray(trace(log10_k - e))) / (2 * h)
        scale = max(np.abs(fd).max(), 1e-12)
        assert np.abs(jac[..., j] - fd).max() <= 1e-4 * scale + 1e-12, j
