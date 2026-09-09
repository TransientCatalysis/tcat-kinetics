"""The implicit step's convergence and tangent-consistency guarantees.

These are the acceptance tests for the 2026-08-29 rework (projected
globalisation + damped unprojected polish). Each guards a measured failure of
the old step: an unconverged, projected iterate whose custom_root tangents
described a point the primal never visited (soft Jacobian columns 270-660%
wrong at a saturated optimum), and a path-dependent primal whose finite
differences grew like 1/h below h ~ 3e-3.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import integrate as it
from tcat_kinetics import mechanism as mech_mod

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"

pytestmark = pytest.mark.skipif(
    not (SPECS / "model-spec-co-ox-irreversible.json").exists(),
    reason="spec examples not generated",
)

#: A saturating regime: k1 = 10^6.6 drives CO coverage toward the site limit,
#: which is where the old step's projection went active and its tangents lied.
SATURATED_LOG10_K = np.array([6.6, 2.3, 4.0, 0.9, 3.9, 5.4, 3.6, 2.4])


def _mech():
    doc = json.loads(
        (SPECS / "model-spec-co-ox-irreversible.json").read_text("utf-8"))
    return mech_mod.from_document(doc)


def _switching_gas(n=2001):
    """A square-wave CO feed: the forcing switches are where the explicit
    predictor lands far from the root and globalisation earns its keep."""
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return jnp.asarray(np.column_stack(
        [co, np.full(n, 0.19), np.full(n, 0.001)]))


def test_the_step_returns_a_residual_root_at_the_saturated_optimum():
    """The worst backward-Euler residual over a stiff switching trajectory is
    at rounding level -- the certificate that custom_root's IFT tangent is
    linearising a point the primal actually reached. The old 4-iteration
    projected step left residuals of ~45 here."""
    mech = _mech()
    integ, _production = it.compile_integrator(mech)
    k = 10.0 ** jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    traj, worst = integ(k, _switching_gas(), 0.05,
                        jnp.zeros(len(mech.adsorbates)))
    assert bool(jnp.isfinite(traj).all())
    assert float(worst) < 1e-9, float(worst)


def test_the_converged_root_stays_essentially_inside_the_simplex():
    """The polish phase is unprojected, so nothing FORCES the root physical;
    the mass-action structure does. A root outside the simplex by more than
    rounding would mean the polish converged to a spurious solution."""
    mech = _mech()
    integ, _production = it.compile_integrator(mech)
    k = 10.0 ** jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    traj, _worst = integ(k, _switching_gas(), 0.05,
                         jnp.zeros(len(mech.adsorbates)))
    assert float(traj.min()) > -1e-8
    assert float(traj.sum(axis=1).max()) < 1.0 + 1e-8


def test_directional_derivatives_stop_growing_as_h_shrinks():
    """Central finite differences of a scalar of the trajectory converge to
    the AD value as h^2 instead of growing like 1/h. The 1/h regime was the
    signature of a micro-discontinuous primal (projection flips and LU pivot
    branches frozen into an unconverged iterate); a converged root is
    path-independent, so it is gone by construction -- this holds it gone."""
    mech = _mech()
    _integ, production = it.compile_integrator(mech)
    k0 = jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    y = _switching_gas()
    theta0 = jnp.zeros(len(mech.adsorbates))

    def scalar(log10k):
        p = production(10.0 ** log10k, y, 0.05, theta0, "CO2")
        return jnp.sum(p * p)

    v = jnp.ones(len(k0)) / np.sqrt(len(k0))
    g_ad = float(jax.jvp(scalar, (k0,), (v,))[1])
    rel = []
    for h in (3e-2, 3e-3, 3e-4):
        fd = (float(scalar(k0 + h * v)) - float(scalar(k0 - h * v))) / (2 * h)
        rel.append(abs(fd - g_ad) / abs(g_ad))
    # Second order: each 10x reduction in h buys ~100x in truncation error.
    # A 1/h noise floor would make rel GROW down this list instead.
    assert rel[1] < 0.1 * rel[0], rel
    assert rel[2] < 0.1 * rel[1], rel
    assert rel[2] < 1e-6, rel


def test_ad_matches_fd_on_every_column_at_the_saturated_point():
    """Per-column agreement with NO normalisation by the largest column --
    the old test's relative-to-max tolerance is exactly what let soft columns
    be 100% wrong while the suite stayed green."""
    mech = _mech()
    _integ, production = it.compile_integrator(mech)
    k0 = jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    y = _switching_gas()
    theta0 = jnp.zeros(len(mech.adsorbates))

    def predict(log10k):
        return production(10.0 ** log10k, y, 0.05, theta0, "CO2")

    analytic = np.asarray(jax.jacfwd(predict)(k0))
    h = 3e-3
    for j in range(len(k0)):
        e = np.zeros(len(k0)); e[j] = 1.0
        column = (np.asarray(predict(k0 + h * e))
                  - np.asarray(predict(k0 - h * e))) / (2 * h)
        scale = np.linalg.norm(column)
        assert np.linalg.norm(analytic[:, j] - column) < 1e-3 * scale + 1e-10, (
            mech.constant_names[j])
