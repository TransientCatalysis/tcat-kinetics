"""`sdirk2-gated-20x40`: the capped solver's root, reached without the idle iterations.

The gated solver is SDIRK2 with each Newton phase stopped once converged
(`integrate._phase`). It is a different computation under its own name, so it
is not held to bit identity with `sdirk2-damped-20x40`. It is held to three
things: on every mechanism path it certifies as admissible and lands on the same
trajectory to well inside the solver's own error; its derivatives agree with the
capped solver's (the tangent rule is untouched); and the phase helper stops
exactly when it should, which is the whole of what the name promises.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tcat_kinetics import integrate as it                          # noqa: E402
from test_production_certificate import (                          # noqa: E402
    IRREV, _equilibrated, _lumped, _plain, _quasi_steady)

pytestmark = pytest.mark.skipif(not IRREV.exists(), reason="spec examples not generated")

PATHS = [("plain", _plain), ("equilibrated", _equilibrated), ("lumped", _lumped),
         ("quasi-steady", _quasi_steady)]

#: How close the gated trajectory must sit to the capped one. Both are roots of the
#: same stage equations to ~1e-14; what separates them is where each stopped.
#: SDIRK2 is off by a small fraction of a residual sigma at the data grid, so 1e-8
#: relative is many orders inside the scheme's own error.
TRACE_RTOL = 1e-8


def test_the_gated_name_is_a_marching_solver_with_the_capped_budget_and_its_own_constants():
    assert it.SDIRK2_GATED_SOLVER in it.MARCHING_SOLVERS
    assert it.SDIRK2_GATED_SOLVER not in it.NEWTON_BUDGETS        # not a backward-Euler budget
    assert it._budget(it.SDIRK2_GATED_SOLVER) == it._budget(it.SDIRK2_SOLVER)
    assert it._gate(it.SDIRK2_GATED_SOLVER) == (it.GATED_PROJECTED_TOL, it.GATED_POLISH_TOL)
    assert it._gate(it.SDIRK2_SOLVER) is None                     # the capped name stays capped
    assert it.DEFAULT_SOLVER == it.SDIRK2_SOLVER                  # the default is the PI's call


@pytest.mark.parametrize("label,build", PATHS, ids=[p[0] for p in PATHS])
def test_every_mechanism_path_certifies_and_lands_on_the_capped_trajectory(label, build):
    mech, k, y, dt = build()
    theta0 = it.clean_surface(mech)
    out = {}
    for solver in (it.SDIRK2_SOLVER, it.SDIRK2_GATED_SOLVER):
        _integrate, production = it.compile_integrator(mech, solver)
        trace, cert = production(k, y, dt, theta0, "CO2", with_certificate=True)
        out[solver] = (np.asarray(trace), float(cert))
    (capped, c_cert), (gated, g_cert) = out[it.SDIRK2_SOLVER], out[it.SDIRK2_GATED_SOLVER]
    assert np.isfinite(g_cert) and g_cert <= it.NEWTON_ADMISSIBLE, (label, g_cert)
    scale = float(np.max(np.abs(capped)))
    assert float(np.max(np.abs(gated - capped))) <= TRACE_RTOL * scale, (
        f"{label}: gated trace differs from the capped one by "
        f"{float(np.max(np.abs(gated - capped))) / scale:.2e} relative")


def test_the_gated_jacobian_agrees_with_the_capped_one():
    mech, k, y, dt = _plain()
    theta0 = it.clean_surface(mech)
    y = y[:401]
    J = {}
    for solver in (it.SDIRK2_SOLVER, it.SDIRK2_GATED_SOLVER):
        _integrate, production = it.compile_integrator(mech, solver)
        J[solver] = np.asarray(jax.jacfwd(
            lambda lk: production(10.0 ** lk, y, dt, theta0, "CO2"))(jnp.log10(k)))
    a, b = J[it.SDIRK2_SOLVER], J[it.SDIRK2_GATED_SOLVER]
    assert np.all(np.isfinite(b))
    assert float(np.max(np.abs(a - b))) <= 1e-6 * float(np.max(np.abs(a)))


def test_a_gated_phase_stops_at_convergence_and_never_exceeds_its_cap():
    """Count the iterations: `body` halves the residual each time."""
    f = lambda x: x
    body = lambda x: 0.5 * x
    run = lambda x0, n, tol: float(it._phase(body, jnp.asarray([x0]), n, f, tol)[0])
    # gated: stops at the first iterate at or below tol
    assert run(1.0, 40, 0.25) == 0.25                 # 1 -> .5 -> .25: two iterations
    assert run(1.0, 3, 1e-30) == 0.125                # never converges: the cap stops it
    assert run(1e-3, 40, 1e-2) == 1e-3                # already converged: zero iterations
    # capped: always exactly n
    assert run(1.0, 3, None) == 0.125
    assert run(1e-3, 2, None) == 2.5e-4


def test_a_non_finite_residual_ends_a_gated_phase_and_reads_as_inadmissible():
    f = lambda x: x
    body = lambda x: x * 2.0
    out = it._phase(body, jnp.asarray([jnp.nan]), 40, f, 1e-14)
    assert np.isnan(float(out[0]))
