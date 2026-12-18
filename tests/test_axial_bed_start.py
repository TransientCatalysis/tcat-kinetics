"""What the bed holds when a run begins: `bed_start` (`axial.BED_STARTS`).

`clean` is the reference's convention and the default: an empty tube and a bare
surface, then the inlet is switched on. Its first feed front is the sharpest a run
ever sees, and on tcat-kinetics#7's real-data sweep it was where the transport
undershoot and the negative coverages lived. `carrier` starts the bed as a reactor
that has run on its carrier stream alone (the injector shut) for a long time: that
composition in the gas at every node, the equilibrium surface under it. These tests
pin what `carrier` means, that its surface is the closed-form (Boltzmann)
equilibrium, and that it is refused where it would be a state the equations do not
hold.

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
from tcat_kinetics import boltzmann                                 # noqa: E402
from tcat_kinetics.integrate import NEWTON_ADMISSIBLE               # noqa: E402

CARRIER = {"O2": g.CARRIER_O2}


def _operators(carrier=CARRIER):
    """The golden bed's operators, with the carrier stream declared."""
    mech, bed, grid, op, k, inlet, theta0, c0, reactor = g.problem()
    total = g.CARRIER_M3_S + g.INJECTOR_M3_S
    share = g.INJECTOR_M3_S / total
    op = ax.build_operators(
        mech, bed, grid, temperature_K=g.TEMPERATURE_K, pressure_Pa=g.PRESSURE_PA,
        feed_mol_frac={"CO": g.INJECTOR_CO * share, "O2": g.CARRIER_O2 * (1.0 - share),
                       "CO2": 0.0},
        total_flow_m3_s=total, dt=g.DT, carrier="He",
        injector_fraction=g.INJECTOR_CO, injector_species="CO", carrier_mol_frac=carrier)
    return mech, bed, grid, op, k, inlet, theta0, c0, reactor


def _golden(bed_start, surface_step=ax.DEFAULT_SURFACE_STEP, carrier=CARRIER):
    mech, bed, grid, op, k, inlet, theta0, c0, reactor = _operators(carrier)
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


def test_the_carrier_start_is_the_carrier_over_a_steady_physical_surface():
    integrate, _, args, op = _golden("carrier")
    theta, c, residual = integrate.start(*args)
    carrier_c = op["carrier_mol_frac"] * op["concentration_total"]
    np.testing.assert_array_equal(np.asarray(c), np.tile(carrier_c, (c.shape[0], 1)))
    assert np.ptp(np.asarray(theta), axis=0).max() == 0.0          # one surface, every node
    assert float(residual) < 1e-12
    assert np.asarray(theta).min() >= 0.0 and np.asarray(theta).sum(axis=1).max() <= 1.0 + 1e-12
    # the trajectory begins AT the start, and its certificate is clean
    gas, coverage, worst = integrate(*args)
    np.testing.assert_array_equal(np.asarray(gas[0]), np.asarray(c))
    np.testing.assert_array_equal(np.asarray(coverage[0]), np.asarray(theta))
    assert float(worst) <= NEWTON_ADMISSIBLE


def test_the_carrier_start_reads_neither_the_inlet_nor_the_passed_state():
    """`carrier` is the declared stream, never the reconstructed first row: a first
    row carrying trace CO (what the tracer shift leaves on measured runs) changes
    nothing about where the bed starts."""
    integrate, _, (k, inlet, theta0, c0), op = _golden("carrier")
    a = integrate.start(k, inlet, theta0, c0)
    noisy = inlet.at[0, 0].set(1e-4 * op["concentration_total"])
    b = integrate.start(k, noisy, theta0 + 0.1, c0 + 1.0)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_the_equilibrium_guess_is_the_closed_form_co_oxidation_equilibrium():
    """Under O2 alone the five-step mechanism forms O2* and O* and nothing else;
    the Boltzmann coverages are theta_O2 = K2 y theta_v and theta_O^2 = K3
    theta_O2 theta_v with the vacancy closing the balance."""
    mech, *_rest = _operators()
    k = _rest[3]
    guess, info = boltzmann.equilibrium_guess(mech, ["O2"])
    assert info["formed"] == ["O2*", "O*"] and info["determined"]
    y = jnp.asarray([0.0, g.CARRIER_O2, 0.0])
    theta = np.asarray(guess(k, y))
    K2 = float(k[2] / k[3]); K3 = float(k[4] / k[5])
    v = 1.0 - theta.sum()
    assert theta[0] == 0.0 and theta[3] == 0.0
    np.testing.assert_allclose(theta[1], K2 * g.CARRIER_O2 * v, rtol=1e-10)
    np.testing.assert_allclose(theta[2] ** 2, K3 * theta[1] * v, rtol=1e-10)


def test_the_hold_leaves_an_exact_equilibrium_where_it_is():
    """Under a carrier that drives no net reaction the guess is the steady state,
    so the polish has nothing to do. (The golden mechanism's activities are mole
    fractions, so the carrier's activity is its composition.)"""
    integrate, _, args, op = _golden("carrier")
    mech, *_r = _operators()
    assert mech.activity_basis == "mole_fraction"
    guess, _ = boltzmann.equilibrium_guess(mech, ["O2"])
    theta = np.asarray(integrate.start(*args)[0][0])
    np.testing.assert_allclose(
        theta, np.asarray(guess(args[0], jnp.asarray(op["carrier_mol_frac"]))), atol=1e-12)


def test_the_carrier_start_needs_the_declared_carrier():
    mech, bed, grid, op, *_, reactor = g.problem()
    with pytest.raises(ValueError, match="carrier_mol_frac"):
        ax.compile_axial_integrator(mech, bed, grid, op, bed_start="carrier")


def test_the_feed_start_is_withdrawn():
    """`feed` (contract 0.14.0) started from the reconstructed first row, which on
    measured runs carries trace CO; it is refused by name, not silently re-meant."""
    mech, bed, grid, op, *_, reactor = _operators()
    with pytest.raises(ValueError, match="bed_start 'feed'"):
        ax.compile_axial_integrator(mech, bed, grid, op, bed_start="feed")


def test_a_bed_held_at_its_carrier_does_not_move_when_the_inlet_does_not():
    """The stress case of #7 feeds one constant row, its carrier. Started from the
    carrier's equilibrium, the bed is stationary: every later state is the start,
    and nothing leaves the physical region. The strongest check that `carrier` is a
    steady state of the BED's discrete equations, not only of the surface's."""
    _clean, args, _ = _stress("upwind2", GATED)
    carrier_integrate = _stress_under("carrier")
    gas, coverage, worst = carrier_integrate(*args)
    assert float(worst) <= NEWTON_ADMISSIBLE
    assert np.abs(np.asarray(gas) - np.asarray(gas[0])).max() <= 1e-9 * np.abs(np.asarray(gas[0])).max()
    assert np.abs(np.asarray(coverage) - np.asarray(coverage[0])).max() <= 1e-9
    excursions = carrier_integrate.feasibility(*args)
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
        dt=STRESS_DT, injector_species="CO", injector_fraction=.5,
        carrier_mol_frac={"O2": .2})
    integrate, _ = ax.compile_axial_integrator(
        m, bed, grid, op, velocity="psu-variable", rate_basis="per-site",
        surface_step=GATED, bed_start=bed_start)
    return integrate


def test_the_carrier_start_removes_the_startup_front_of_the_clean_bed():
    """On the golden bed the clean start's first front is the worst excursion of
    the run (gas -0.9%, coverages -1.4% in the first 0.5 s); started from the
    carrier, what is left is the pulse edges, an order of magnitude smaller."""
    first = int(round(0.5 / g.DT))
    worst = {}
    for start in ("clean", "carrier"):
        integrate, _, args, _ = _golden(start)
        f = integrate.feasibility(*args)
        worst[start] = max(float(np.max(np.asarray(f[name])[:first]))
                           for name in ("gas_after_transport", "surface_after_reaction"))
    assert worst["clean"] > 5e-3
    assert worst["carrier"] < worst["clean"] / 10


def test_a_carrier_that_reacts_is_refused_by_the_certificate():
    """Uniform gas is a steady state of the bed only when nothing reacts. A carrier
    declared with CO in it is not one, so the start's residual -- measured over one
    transit, so no step size can hide it -- fails the run's certificate."""
    integrate, outlet, (k, inlet, theta0, c0), op = _golden(
        "carrier", carrier={"O2": g.CARRIER_O2, "CO": 0.05})
    _theta, _c, residual = integrate.start(k, inlet, theta0, c0)
    assert float(residual) > NEWTON_ADMISSIBLE
    assert float(integrate(k, inlet, theta0, c0)[2]) > NEWTON_ADMISSIBLE
    assert float(outlet.with_certificate(k, inlet, theta0, c0)[1]) > NEWTON_ADMISSIBLE


def test_the_carrier_start_is_one_state_under_either_surface_step():
    """The hold has its own budget, so `carrier` names one state whatever step the
    run then marches with."""
    a = _golden("carrier")[0].start(*_golden("carrier")[2])
    b = _golden("carrier", GATED)[0].start(*_golden("carrier", GATED)[2])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_the_outlet_derivative_through_the_carrier_start_matches_finite_differences():
    """The start depends on the constants, so a fit's Jacobian runs through the
    equilibrium guess and the hold. Checked against a central difference on the
    outlet, one constant at a time."""
    _integrate, outlet, (k, inlet, theta0, c0), _ = _golden("carrier")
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


def test_an_exact_equilibrium_survives_a_stiff_pair_the_hold_cannot_condition():
    """A fitted basin had O2* near saturation, O* near 1e-7 and O2 dissociation's
    reverse constant near 1e17 (Pd unbounded, examples#1). The equilibrium guess is
    exact there, but backward-Euler Newton at the hold's long steps is conditioned
    past double precision and walked it to a residual of 3e4. The start keeps
    whichever of the guess and the hold certifies better. Invented constants in the
    same regime: without that rule this start's residual is 4e4."""
    integrate, _, (k, inlet, theta0, c0), op = _golden("carrier")
    stiff = k.at[2].set(2e4).at[3].set(3e2).at[4].set(2.6e4).at[5].set(1e17)
    theta, _c, residual = integrate.start(stiff, inlet, theta0, c0)
    assert float(residual) <= NEWTON_ADMISSIBLE
    mech, *_r = _operators()
    guess, _ = boltzmann.equilibrium_guess(mech, ["O2"])
    np.testing.assert_allclose(np.asarray(theta[0]),
                               np.asarray(guess(stiff, jnp.asarray(op["carrier_mol_frac"]))),
                               rtol=1e-12, atol=1e-18)
    assert 1e-8 < float(theta[0][2]) < 1e-6 and float(theta[0][1]) > 0.9
