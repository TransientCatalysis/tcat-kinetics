"""The equilibrium (Boltzmann) coverages of `boltzmann.equilibrium_guess`.

Each reversible step at equilibrium is one linear row in x = ln(theta/theta_*), and
a species the gas present cannot form starts at zero. These tests hold the rows
against hand-derived equilibria on the shipped five-step CO-oxidation mechanism
(invented constants, no measured data), and the structural edge cases: a species
reachable only through a step with no reverse, a gas the mechanism does not know,
and a mechanism the guess does not cover.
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

from _examples import SPECS                                         # noqa: E402
from tcat_kinetics import boltzmann, mechanism                      # noqa: E402

SPEC = SPECS / "model-spec-co-ox-axial-tst.json"


def _mech():
    return mechanism.from_document(json.loads(SPEC.read_text()))


def _k(mech, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(10.0 ** rng.uniform(-2, 4, mech.n_slots))


def test_a_species_the_gas_cannot_form_starts_at_zero():
    """Under O2 alone CO* needs CO and CO2* needs CO* (or a CO2 re-adsorption the
    mechanism does not have): both are exactly zero, whatever the constants."""
    mech = _mech()
    guess, info = boltzmann.equilibrium_guess(mech, ["O2"])
    assert info["formed"] == ["O2*", "O*"]
    theta = np.asarray(guess(_k(mech), jnp.asarray([0.0, 0.2, 0.0])))
    assert theta[mech.adsorbates.index("CO*")] == 0.0
    assert theta[mech.adsorbates.index("CO2*")] == 0.0
    assert 0.0 < theta.sum() < 1.0


def test_the_guess_under_co_alone_is_the_co_adsorption_isotherm():
    """CO alone forms CO*, and nothing reverses step 4, so CO2* cannot form; the
    coverage is the Langmuir isotherm K1 y / (1 + K1 y)."""
    mech = _mech()
    k = _k(mech, 1)
    guess, info = boltzmann.equilibrium_guess(mech, ["CO"])
    assert info["formed"] == ["CO*"] and info["determined"]
    y = 0.05
    theta = np.asarray(guess(k, jnp.asarray([y, 0.0, 0.0])))
    K1 = float(k[0] / k[1])
    np.testing.assert_allclose(theta[0], K1 * y / (1 + K1 * y), rtol=1e-12)


def test_a_strongly_bound_species_neither_overflows_nor_underflows():
    """ln(theta/theta_*) of a few hundred is ordinary for an oxygen-covered metal:
    the vacancy must come out tiny and positive, the coverage one, nothing NaN."""
    mech = _mech()
    k = _k(mech, 2).at[4].set(1e150).at[5].set(1e-150)               # K3 = 1e300
    theta = np.asarray(boltzmann.equilibrium_guess(mech, ["O2"])[0](
        k, jnp.asarray([0.0, 0.2, 0.0])))
    assert np.all(np.isfinite(theta)) and theta.min() >= 0.0
    np.testing.assert_allclose(theta.sum(), 1.0, rtol=0, atol=1e-12)


def test_the_guess_is_differentiable_in_the_constants():
    mech = _mech()
    guess, _ = boltzmann.equilibrium_guess(mech, ["O2"])
    y = jnp.asarray([0.0, 0.2, 0.0])
    f = lambda lk: guess(10.0 ** lk, y)
    lk = jnp.log10(_k(mech, 3))
    jac = np.asarray(jax.jacfwd(f)(lk))
    h = 1e-6
    for j in range(len(lk)):
        e = jnp.zeros_like(lk).at[j].set(h)
        fd = (np.asarray(f(lk + e)) - np.asarray(f(lk - e))) / (2 * h)
        np.testing.assert_allclose(jac[:, j], fd, atol=1e-7)


def test_a_gas_the_mechanism_does_not_know_is_refused_by_name():
    with pytest.raises(ValueError, match=r"\['N2'\]"):
        boltzmann.equilibrium_guess(_mech(), ["O2", "N2"])


def test_a_mechanism_with_several_site_types_is_refused():
    mech = _mech()
    multi = type("M", (), {**{a: getattr(mech, a) for a in dir(mech) if not a.startswith("_")},
                           "multisite": {"sites": ["a", "b"]}})()
    with pytest.raises(ValueError):
        boltzmann.equilibrium_guess(multi, ["O2"])
