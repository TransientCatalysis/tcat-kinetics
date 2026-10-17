"""`production(..., with_certificate=True)` is one integration, not a new computation.

A joint fit gates every trial point on the integrator's certificate. Until
2026-10-17 it read the trace through `production` and the certificate through
`integrate`, integrating each trajectory twice (half of every joint residual,
`WALLTIME-FLOOR-2026-10-16.md`). The combined call is only an optimisation if
both outputs are the ones the two calls gave: the trace BIT FOR BIT, the
certificate EXACTLY. "Agrees to tolerance" would let a fused program move a fit's
optimum in the last bits and call it the same solver. Every compile path is
covered, because each builds its own `production`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tcat_kinetics import integrate as it          # noqa: E402
from tcat_kinetics import mechanism as mech_mod    # noqa: E402

SPECS = HERE.parents[1] / "tcat-data-standard" / "examples"
IRREV = SPECS / "model-spec-co-ox-irreversible.json"
pytestmark = pytest.mark.skipif(not IRREV.exists(), reason="spec examples not generated")


def _plain():
    from test_integrate_step import SATURATED_LOG10_K, _switching_gas
    mech = mech_mod.from_document(json.loads(IRREV.read_text("utf-8")))
    return mech, 10.0 ** jnp.asarray(SATURATED_LOG10_K), _switching_gas(), 0.05


def _equilibrated():
    import test_equilibrated as te
    _parent, child, log10, _K = te._child(3)
    return child, 10.0 ** log10, te._switching_gas(), te.DT


def _lumped():
    import test_lumped as tl
    mech = mech_mod.from_document(tl._lumped_child())
    k = jnp.asarray([10.0 ** tl.LOG10_K[n] for n in mech.constant_names])
    return mech, k, tl._switching_gas(), tl.DT


def _quasi_steady():
    import test_quasi_steady as tq
    mech = mech_mod.from_document(tq._child(tq.VACANCY))
    log10 = tq._child_constants([tq.VACANCY])
    k = jnp.asarray([10.0 ** log10[n] for n in mech.constant_names])
    return mech, k, tq._gas(), tq.DT


CASES = [
    ("plain", _plain, "backward-euler-damped-20x20"),
    ("plain", _plain, it.SDIRK2_SOLVER),
    ("equilibrated", _equilibrated, it.SDIRK2_SOLVER),
    ("equilibrated", _equilibrated, "backward-euler-damped-20x20"),
    ("lumped", _lumped, it.SDIRK2_SOLVER),
    ("quasi-steady", _quasi_steady, it.SDIRK2_SOLVER),
    ("quasi-steady", _quasi_steady, "backward-euler-damped-20x20"),
]


@pytest.mark.parametrize("label,build,solver", CASES, ids=[f"{c[0]}-{c[2]}" for c in CASES])
def test_the_certified_trace_and_certificate_are_the_two_calls_outputs_bit_for_bit(
        label, build, solver):
    mech, k, y, dt = build()
    integrate, production = it.compile_integrator(mech, solver)
    theta0 = it.clean_surface(mech)

    plain = np.asarray(production(k, y, dt, theta0, "CO2"))
    _traj, worst = integrate(k, y, dt, theta0)
    trace, cert = production(k, y, dt, theta0, "CO2", with_certificate=True)

    assert np.asarray(trace).tobytes() == plain.tobytes(), (
        f"{label}/{solver}: the certified trace is not the plain trace bit for bit")
    assert np.asarray(cert).tobytes() == np.asarray(worst).tobytes(), (
        f"{label}/{solver}: certificate {float(cert)!r} != integrate's {float(worst)!r}")
    # the plain program is still the one cached under the plain key: asking for
    # the certificate must not change what a later plain call computes
    assert np.asarray(production(k, y, dt, theta0, "CO2")).tobytes() == plain.tobytes()


def test_the_error_controlled_solver_also_returns_its_certificate_from_one_solve():
    pytest.importorskip("diffrax")
    import test_alternative_solvers as ta
    mech = ta._mech()
    k = 10.0 ** jnp.asarray(ta.LOG10_K)
    y = ta._feed()
    integrate, production = it.compile_integrator(mech, it.KVAERNO3_SOLVER)
    theta0 = it.clean_surface(mech)
    plain = np.asarray(production(k, y, ta.DT, theta0, "CO2"))
    _traj, worst = integrate(k, y, ta.DT, theta0)
    trace, cert = production(k, y, ta.DT, theta0, "CO2", with_certificate=True)
    assert np.asarray(trace).tobytes() == plain.tobytes()
    assert float(cert) == float(worst)


def test_the_certificate_is_not_differentiated_through_and_the_trace_is():
    """A Jacobian of the combined call's trace equals the plain call's Jacobian."""
    mech, k, y, dt = _plain()
    _integrate, production = it.compile_integrator(mech, it.SDIRK2_SOLVER)
    theta0 = it.clean_surface(mech)
    y = y[:201]
    J_plain = jax.jacfwd(lambda kk: production(kk, y, dt, theta0, "CO2"))(k)
    J_cert = jax.jacfwd(lambda kk: production(kk, y, dt, theta0, "CO2",
                                              with_certificate=True)[0])(k)
    assert np.asarray(J_cert).tobytes() == np.asarray(J_plain).tobytes()


def test_a_first_call_inside_a_trace_does_not_poison_later_transforms():
    """The cached program must close over no tracer. Its stoichiometric
    coefficients were built on the first call for each key, so a first call made
    inside a jit-traced Jacobian left a tracer in the cache, and the next
    transform (a Hessian) raised UnexpectedTracerError -- found by the lever-1
    proof, where the joint fitter's first PLAIN call moved inside its Jacobian."""
    mech, k, y, dt = _plain()
    _integrate, production = it.compile_integrator(mech, it.SDIRK2_SOLVER)
    theta0 = it.clean_surface(mech)
    y = y[:101]
    f = lambda kk: jnp.sum(production(kk, y, dt, theta0, "CO2") ** 2)
    jax.jit(jax.jacfwd(f))(k)                         # first call: inside a trace
    jax.jacfwd(jax.jacfwd(f))(k)                      # a different transform afterwards
    production(k, y, dt, theta0, "CO2")               # and a concrete call
