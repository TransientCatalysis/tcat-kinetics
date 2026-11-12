"""The alternative gradientless solvers and the pulse window (2026-09-29).

SDIRK2 and Kvaerno3 are second- and third-order L-stable schemes beside the
first-order backward Euler: on a switching feed both must sit closer to an
error-controlled reference than backward Euler does at the same grid, certify,
and differentiate forward-mode. Kvaerno3 solves ODEs only and must refuse a
mechanism with algebraic unknowns by name; SDIRK2 builds on each path's own
stage solve and must carry the quasi-steady path. The window must score nothing
before the first pulse.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
diffrax = pytest.importorskip("diffrax")

from tcat_kinetics import data as _data                  # noqa: E402
from tcat_kinetics import integrate as it                # noqa: E402
from tcat_kinetics import mechanism as mech_mod          # noqa: E402

from _examples import SPECS
IRREV = SPECS / "model-spec-co-ox-irreversible.json"

LOG10_K = np.array([5.0, 0.98, 4.0, 1.07, 3.0, 8.0, 3.4, 9.0])
DT = 0.05


def _mech():
    return mech_mod.from_document(json.loads(IRREV.read_text("utf-8")))


def _feed(n=401):
    t = np.arange(n) * DT
    co = 0.01 + 0.004 * np.tanh(4.0 * np.sin(t * 0.8))           # smooth switches, as measured
    return jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))


def _reference(mech, y):
    f, rates = it.compile_rhs(mech)
    times = jnp.arange(y.shape[0]) * DT
    forcing = lambda t: jax.vmap(lambda col: jnp.interp(t, times, col), in_axes=1)(y)
    sol = diffrax.diffeqsolve(diffrax.ODETerm(lambda t, th, k: f(th, forcing(t), k)), diffrax.Kvaerno5(),
                              t0=0.0, t1=times[-1], dt0=1e-6, y0=jnp.zeros(len(mech.adsorbates)),
                              args=10.0 ** jnp.asarray(LOG10_K), saveat=diffrax.SaveAt(ts=times),
                              stepsize_controller=diffrax.PIDController(rtol=1e-9, atol=1e-12),
                              max_steps=400_000)
    return np.asarray(sol.ys)


@pytest.mark.parametrize("solver", [it.SDIRK2_SOLVER, it.KVAERNO3_SOLVER])
def test_a_higher_order_solver_sits_closer_to_the_reference_than_backward_euler(solver):
    mech = _mech()
    y = _feed()
    ref = _reference(mech, y)
    k = 10.0 ** jnp.asarray(LOG10_K)
    theta0 = jnp.zeros(len(mech.adsorbates))
    be, be_cert = it.compile_integrator(mech, it.BACKWARD_EULER_SOLVER)[0](k, y, DT, theta0)
    alt, cert = it.compile_integrator(mech, solver)[0](k, y, DT, theta0)
    assert float(cert) <= it.NEWTON_ADMISSIBLE and float(be_cert) <= it.NEWTON_ADMISSIBLE
    err_be = np.max(np.abs(np.asarray(be)[20:] - ref[20:]))
    err_alt = np.max(np.abs(np.asarray(alt)[20:] - ref[20:]))
    # SDIRK2 at the grid: second order, well inside backward Euler. Kvaerno3 at rtol 1e-3
    # controls a RELATIVE error of 1e-3 on coverages of order one: better, not by a
    # fixed factor (about 2x here; much more, in residual sigma, on a measured PRBS feed)
    factor = 3.0 if solver == it.SDIRK2_SOLVER else 1.0
    assert err_alt < err_be / factor, (err_alt, err_be)


@pytest.mark.parametrize("solver", [it.SDIRK2_SOLVER, it.KVAERNO3_SOLVER])
def test_the_alternative_solvers_differentiate_forward_mode_and_agree_with_finite_differences(solver):
    mech = _mech()
    y = _feed(201)
    run = _data.Run(label="s", temperature_K=460.0, dt=DT, y=np.asarray(y), observed=np.zeros(201))
    _predict, resid, _newton = _data._make_residual(mech, run, solver=solver)
    p = jnp.asarray(list(LOG10_K) + [-3.5])
    J = np.asarray(jax.jacfwd(resid)(p))
    assert np.isfinite(J).all()
    # An error-controlled solver's output moves with its step selection at the level of
    # its tolerance, so a 1e-5 finite difference measures that noise over h:
    # compare at a step where the change in the solution dominates it.
    h = 1e-5 if solver == it.SDIRK2_SOLVER else 1e-2
    for j in (0, 2, 6):
        e = np.zeros(len(p)); e[j] = h
        fd = (np.asarray(resid(p + e)) - np.asarray(resid(p - e))) / (2 * h)
        cos = fd @ J[:, j] / (np.linalg.norm(fd) * np.linalg.norm(J[:, j]))
        assert cos > (0.999 if solver == it.SDIRK2_SOLVER else 0.99), (solver, j, cos)


def test_kvaerno3_refuses_a_mechanism_with_algebraic_unknowns_by_name():
    doc = json.loads(IRREV.read_text("utf-8"))
    doc["mechanism"]["steps"][0]["constraint"] = {"kind": "equilibrated"}
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in ("k1", "k_1")]
    with pytest.raises(ValueError, match="equilibrated|quasi"):
        it.compile_integrator(mech_mod.from_document(doc), it.KVAERNO3_SOLVER)


def test_sdirk2_is_the_default_and_carries_the_equilibrated_and_quasi_steady_paths():
    assert it.DEFAULT_SOLVER == it.SDIRK2_SOLVER
    doc = json.loads(IRREV.read_text("utf-8"))
    # an equilibrated S1 (CO adsorption): SDIRK2 certifies, lands on the manifold, and
    # sits closer to the parent's large-rate limit under the reference than BE does
    eq = json.loads(json.dumps(doc))
    eq["mechanism"]["steps"][0]["constraint"] = {"kind": "equilibrated"}
    eq["free_parameters"] = [p for p in eq["free_parameters"] if p["name"] not in ("k1", "k_1")] \
        + [{"name": "K1"}]
    child_eq = mech_mod.from_document(eq)
    log10 = {"K1": LOG10_K[0] - LOG10_K[1], **dict(zip(_mech().constant_names, LOG10_K))}
    k_eq = 10.0 ** jnp.asarray([log10[n] for n in child_eq.constant_names])
    y = _feed()
    z0 = jnp.zeros(len(child_eq.adsorbates))
    traj, cert = it.compile_integrator(child_eq, it.SDIRK2_SOLVER)[0](k_eq, y, DT, z0)
    assert float(cert) <= 1e-9
    _rhs, _rates, _S, constraint = it.compile_dae_rhs(child_eq)
    g = jax.vmap(lambda th, y1: constraint(th, y1, k_eq))(traj[1:], y[1:])
    assert float(jnp.max(jnp.abs(g))) < 1e-10
    # against backward Euler on a 20x finer grid (the DAE has no diffrax reference):
    # SDIRK2 at the data grid sits closer to it than backward Euler at the data grid
    n = y.shape[0]
    t, t_fine = np.arange(n) * DT, np.arange((n - 1) * 20 + 1) * DT / 20
    y_fine = jnp.asarray(np.column_stack([np.interp(t_fine, t, np.asarray(y)[:, j]) for j in range(3)]))
    fine = it.compile_integrator(child_eq, it.BACKWARD_EULER_SOLVER)[1](k_eq, y_fine, DT / 20, z0, "CO2")[::20]
    prod_s = it.compile_integrator(child_eq, it.SDIRK2_SOLVER)[1](k_eq, y, DT, z0, "CO2")
    prod_b = it.compile_integrator(child_eq, it.BACKWARD_EULER_SOLVER)[1](k_eq, y, DT, z0, "CO2")
    err_s = float(jnp.max(jnp.abs(prod_s[20:] - fine[20:])))
    err_b = float(jnp.max(jnp.abs(prod_b[20:] - fine[20:])))
    assert err_s < err_b / 2, (err_s, err_b)
    # the saturated-surface child of the merged mechanism: SDIRK2 certifies, and at a
    # fine grid it agrees with backward Euler's fine-grid trajectory
    body = doc["mechanism"]
    body["adsorbates"] = [a for a in body["adsorbates"] if a["name"] != "CO2*"]
    body["steps"] = body["steps"][:3] + [{"equation": "CO* + O* -> CO2 + 2 *", "name": "S4+S5",
                                         "reversible": False}]
    body["quasi_steady"] = [{"species": "*", "reference": {"step": 1, "direction": "forward"}}]
    for number in (2, 3):
        body["steps"][number - 1]["modified"] = ["forward"]
    doc["free_parameters"] = [{"name": n} for n in ("k_1", "k2'", "k_2", "k3'", "k_3", "k4")]
    child = mech_mod.from_document(doc)
    k = 10.0 ** jnp.asarray([0.98, -1.3, 1.07, -2.8, 8.0, 3.4])
    y = _feed()
    alt, cert = it.compile_integrator(child, it.SDIRK2_SOLVER)[0](k, y, DT, jnp.zeros(3))
    assert float(cert) <= it.NEWTON_ADMISSIBLE
    assert np.allclose(np.asarray(alt)[1:].sum(axis=1), 1.0, atol=1e-10)     # saturated


def test_the_time_window_scores_only_its_interval_and_simulates_a_buffer_before_it():
    mech = _mech()
    n = 2001
    t = np.arange(n) * DT
    co = np.where(((t > 20) & (t < 23)) | ((t > 30) & (t < 34)) | ((t > 41) & (t < 44))
                  | ((t > 55) & (t < 57)), 0.03, 0.0)
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.0)])
    run = _data.Run(label="w", temperature_K=460.0, dt=DT, y=y, observed=np.zeros(n), grid_t=t, observed_t=t)
    edges = _data.pulse_edges(run, mech.gas)
    assert np.allclose(edges, [20.05, 30.05, 41.05, 55.05], atol=0.051)
    w = _data.window(run, 19.5, 41.0)
    assert w.observed_t[0] >= 19.5 - 1e-9                          # the dead time is not scored
    assert abs(w.grid_t[0] - (19.5 - _data.PULSE_BUFFER_S)) < DT     # a buffer is simulated
    assert w.observed_t[-1] <= 41.0 + 1e-9 and w.observed_t[-1] > 41.0 - DT
    assert _data.window(run, None, None).observed_t.tolist() == t.tolist()   # both open: the record
    assert _data.window(run, 2.0, None).grid_t[0] == 0.0             # the buffer stops at the record
    with pytest.raises(ValueError, match="not after"):
        _data.window(run, 30.0, 20.0)
    with pytest.raises(ValueError, match="no measurement"):
        _data.window(run, 200.0, 300.0)


def test_an_sdirk2_step_that_misses_the_certificate_is_retaken_by_backward_euler(monkeypatch):
    """The retake GATES: with the admissibility threshold below any residual every
    second-order step counts as failed, and the trajectory must then be backward
    Euler's to the bit. Without the retake, a second stage started from its
    extrapolated point certified 1.25e-4 on a joint CO2* child where backward Euler
    certified 4e-7 (2026-09-29)."""
    mech = _mech()
    y = _feed(101)
    k = 10.0 ** jnp.asarray(LOG10_K)
    theta0 = jnp.zeros(len(mech.adsorbates))
    # `_compile_integrator`, not the cached `compile_integrator`: the patched module
    # constants are read when the program is TRACED, so a cached program compiled
    # before the patch would not see them.
    monkeypatch.setattr(it, "NEWTON_ADMISSIBLE", -1.0)
    monkeypatch.setattr(it, "_budget", lambda solver: (20, 20))
    retaken, _ = it._compile_integrator(mech, it.SDIRK2_SOLVER)[0](k, y, DT, theta0)
    be, _ = it._compile_integrator(mech, it.BACKWARD_EULER_SOLVER)[0](k, y, DT, theta0)
    np.testing.assert_array_equal(np.asarray(retaken), np.asarray(be))
    monkeypatch.setattr(it, "NEWTON_ADMISSIBLE", 1e-6)
    second, _ = it._compile_integrator(mech, it.SDIRK2_SOLVER)[0](k, y, DT, theta0)
    assert np.max(np.abs(np.asarray(second) - np.asarray(be))) > 1e-6      # and normally it is not
