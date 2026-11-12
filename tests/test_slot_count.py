"""Every rate body refuses a constant vector whose length is not the slot count.

JAX clamps an out-of-range index where NumPy raises: a vector one slot short used to
integrate with the last constant standing in for the missing one, and a vector one
slot long (a scale slot left on) integrated with the extra slot ignored -- both a
different model with no error. The check is at trace time, so it costs nothing per
evaluation and every compile path is covered because each builds its own body.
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
    _equilibrated, _lumped, _plain, _quasi_steady)

PATHS = [("plain", _plain), ("equilibrated", _equilibrated), ("lumped", _lumped),
         ("quasi-steady", _quasi_steady)]


@pytest.mark.parametrize("label,build", PATHS, ids=[p[0] for p in PATHS])
@pytest.mark.parametrize("delta", [-1, +1], ids=["short", "long"])
def test_a_constant_vector_of_the_wrong_length_is_refused_while_the_program_is_built(
        label, build, delta):
    mech, k, y, dt = build()
    k = np.asarray(k)
    assert k.shape[0] == mech.n_slots, f"{label}: the fixture itself is the wrong length"
    wrong = k[:-1] if delta < 0 else np.concatenate([k, [1.0]])
    integrate, production = it.compile_integrator(mech, "backward-euler-damped-20x20")
    theta0 = it.clean_surface(mech)
    with pytest.raises(ValueError, match="slots"):
        integrate(jnp.asarray(wrong), y, dt, theta0)
    with pytest.raises(ValueError, match="slots"):
        production(jnp.asarray(wrong), y, dt, theta0, "CO2")


def test_the_right_length_still_integrates():
    mech, k, y, dt = _plain()
    integrate, _ = it.compile_integrator(mech, "backward-euler-damped-20x20")
    _traj, worst = integrate(k, y, dt, it.clean_surface(mech))
    assert float(worst) < it.NEWTON_ADMISSIBLE


def test_compile_integrator_returns_one_program_per_mechanism_and_solver():
    """The cache is keyed by the document and the solver: a second call for the same
    pair returns the same compiled functions, a different solver does not."""
    mech, k, y, dt = _plain()
    first = it.compile_integrator(mech, "backward-euler-damped-20x20")
    again = it.compile_integrator(mech, "backward-euler-damped-20x20")
    other = it.compile_integrator(mech, it.SDIRK2_SOLVER)
    assert first[0] is again[0] and first[1] is again[1]
    assert other[0] is not first[0]
    trace_a = np.asarray(first[1](k, y, dt, it.clean_surface(mech), "CO2"))
    fresh = it._compile_integrator(mech, "backward-euler-damped-20x20")
    trace_b = np.asarray(fresh[1](k, y, dt, it.clean_surface(mech), "CO2"))
    assert trace_a.tobytes() == trace_b.tobytes()
