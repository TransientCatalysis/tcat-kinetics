"""The bed's node-local surface solve, by name, and the bed's feasibility diagnostic.

tcat-kinetics#7: the bed certificate rose past the 1e-6 gate as `dt` shrank while
the outlet had stopped moving. Gabriel's synthetic reproduction on the example bed
showed the certificate was right: the 6 + 6 Newton budget of
`backward-euler-damped` runs out on a node's local solve at small steps, and three
more iterations finish it. `backward-euler-gated-20x20` is that budget raised and
stopped at convergence, under its own name, so the old name keeps meaning what
every artifact minted under it was computed with.

The same reproduction found the second effect these tests pin: the `upwind2`
stencil undershoots below zero at a sharp front, and a surface solved against a
negative gas activity can return a CONVERGED root with negative coverages. The
Newton certificate passes it, because it is a root of the discrete equations, so
`integrate.feasibility` reports it separately.

Everything here is the invented example bed (`make_axial_golden.py`) and the
synthetic stress case from tcat-kinetics#7: no measured data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                             # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_axial_golden as g                                       # noqa: E402
from _examples import SPECS                                         # noqa: E402
from tcat_kinetics import axial as ax                               # noqa: E402
from tcat_kinetics import mechanism                                 # noqa: E402

GATED = "backward-euler-gated-20x20"

#: The synthetic stress case of tcat-kinetics#7: a clean bed fed a 20% O2 step
#: with saturating constants, per-site basis. INVENTED constants.
STRESS_K = [1e4, 1., 2e4, 100., 1e4, 1e-8, 1e7, 1e8, 1e12, 1e-6]
STRESS_DT = 0.00009375


def _stress(convection, surface_step):
    m = mechanism.from_document(json.loads(
        (SPECS / "model-spec-co-ox-axial-tst.json").read_text()))
    bed = ax.Bed(**g.BED)
    grid = ax.AxialGrid(n_nodes=11, convection=convection, outlet="psu")
    theta, c = ax.clean_bed(m, grid)
    op = ax.build_operators(
        m, bed, grid, temperature_K=450., pressure_Pa=1e5,
        feed_mol_frac={"CO": 0., "O2": .2, "CO2": 0.}, total_flow_m3_s=100 * g.SCCM,
        dt=STRESS_DT, injector_species="CO", injector_fraction=.5)
    integrate, _ = ax.compile_axial_integrator(
        m, bed, grid, op, velocity="psu-variable", rate_basis="per-site",
        surface_step=surface_step)
    inlet = jnp.tile(jnp.array([0., .2, 0.]) * op["concentration_total"],
                     (1 + round(.024 / STRESS_DT), 1))
    return integrate, (jnp.asarray(STRESS_K), inlet, theta, c), op["concentration_total"]


def _golden(surface_step):
    mech, bed, grid, op, k, inlet, theta0, c0, reactor = g.problem()
    integrate, outlet = ax.compile_axial_integrator(
        mech, bed, grid, op, velocity=reactor["velocity"],
        rate_basis=reactor["rate_basis"], surface_step=surface_step)
    return integrate, outlet, (k, inlet, theta0, c0), op["concentration_total"]


def test_an_unknown_surface_step_is_refused_by_name():
    mech, bed, grid, op, *_ , reactor = g.problem()
    with pytest.raises(ValueError, match="surface_step 'newton-forever'"):
        ax.compile_axial_integrator(mech, bed, grid, op, surface_step="newton-forever")


def test_the_original_bed_step_is_still_the_default_and_still_six_plus_six():
    """Its name is hashed into every axial artifact minted so far."""
    from tcat_kinetics.integrate import AXIAL_NEWTON_BUDGET

    assert ax.DEFAULT_SURFACE_STEP == "backward-euler-damped"
    assert ax.SURFACE_STEPS["backward-euler-damped"] == (AXIAL_NEWTON_BUDGET, None)
    assert AXIAL_NEWTON_BUDGET == (6, 6)


def test_the_two_steps_agree_on_the_stress_case_under_the_monotone_stencil():
    """Under upwind1 every state stays physical and the capped solve converges
    (measured 1.3e-16), so the two names must describe one trajectory."""
    capped, args, c_total = _stress("upwind1", "backward-euler-damped")
    gated, _, _ = _stress("upwind1", GATED)
    gas_c, _, cert_c = capped(*args)
    gas_g, _, cert_g = gated(*args)
    assert float(cert_c) <= 1e-12 and float(cert_g) <= 1e-12
    assert float(jnp.max(jnp.abs(gas_c - gas_g))) / c_total < 1e-10


def test_the_capped_budget_runs_out_under_upwind2_at_a_small_step_and_the_gated_step_finishes():
    """tcat-kinetics#7's failure, reproduced: under upwind2 at 0.094 ms the 6 + 6
    solve misses the 1e-6 gate (measured 3.7e-4) and the gated solve certifies.
    It is upwind2's negative gas that makes these local solves hard; the same
    case under upwind1 converges in budget (the test above)."""
    capped, args, _ = _stress("upwind2", "backward-euler-damped")
    gated, _, _ = _stress("upwind2", GATED)
    assert float(capped(*args)[2]) > 1e-6, "the capped budget no longer runs out here"
    assert float(gated(*args)[2]) <= 1e-12


def test_the_gated_step_reproduces_the_golden_outlet_where_the_capped_step_converged():
    """On the golden problem the capped solve certifies at machine precision, so
    the gated one must land on the same root: the new name changes how a root is
    reached, never which root a converged solve describes."""
    _, capped, args, c_total = _golden("backward-euler-damped")
    _, gated, _, _ = _golden(GATED)
    a, cert_a = capped.with_certificate(*args)
    b, cert_b = gated.with_certificate(*args)
    assert float(cert_a) < 1e-12 and float(cert_b) <= 1e-12
    assert float(jnp.max(jnp.abs(a - b))) / c_total < 1e-12


def test_feasibility_reads_the_states_integrate_visits():
    """The coverages after the reaction step ARE the coverage field `integrate`
    returns, so the diagnostic must agree with it exactly; the gas `integrate`
    returns is the state after the second transport half."""
    integrate, _, args, c_total = _golden("backward-euler-damped")
    gas, theta, _ = integrate(*args)
    f = integrate.feasibility(*args)
    # One value per step, aligned with the states after row 0. The replay is a
    # separately compiled program, so XLA may fuse it differently and move the
    # last bit (measured 2e-16 relative on the gas; fragile 37): equal to
    # rounding, not to the byte.
    assert f["surface_after_reaction"].shape == (theta.shape[0] - 1,)
    np.testing.assert_allclose(
        np.asarray(f["surface_after_reaction"]),
        np.maximum(0.0, -np.asarray(theta[1:]).min(axis=(1, 2))), rtol=1e-12, atol=1e-18)
    # The gas `integrate` returns is the state after the SECOND transport half,
    # one of the two states the diagnostic's maximum covers.
    assert np.all(np.asarray(f["gas_after_transport"]) * (1 + 1e-12) + 1e-18
                  >= np.maximum(0.0, -np.asarray(gas[1:]).min(axis=(1, 2)) / c_total))


def test_a_monotone_stencil_stays_physical_on_the_stress_case():
    integrate, args, _ = _stress("upwind1", GATED)
    f = {k: float(jnp.max(v)) for k, v in integrate.feasibility(*args).items()}
    assert max(f.values()) < 1e-20, f


def test_upwind2_leaves_the_physical_region_and_the_newton_certificate_does_not_see_it():
    """The reason the diagnostic exists: a certified trajectory with negative gas
    and negative coverages. Measured on the stress case: gas below -0.4% of the
    total, coverages below -0.7%, certificate at 1e-14."""
    integrate, args, _ = _stress("upwind2", GATED)
    _, _, cert = integrate(*args)
    f = {k: float(jnp.max(v)) for k, v in integrate.feasibility(*args).items()}
    assert float(cert) <= 1e-12
    assert f["gas_after_transport"] > 1e-3
    assert f["surface_after_reaction"] > 1e-3
