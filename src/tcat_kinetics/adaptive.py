"""An error-controlled implicit integrator for the same bed, through the bed's interface.

`axial.compile_axial_integrator` marches a fixed-step Strang split and certifies
each implicit solve; its step error is first order and was measured against the
solver below at the reference model's fitted constants: the CO2 outlet differs by a
few percent of range at a millisecond-scale step, halving with the step, while two
tolerances of this solver agree far more closely. The reference MATLAB model's own
ode15s was error-controlled, so the objective it minimised contained no
under-resolution region; a fixed step does.

This module integrates the SAME semi-discrete equations -- the transport operator
from `axial.transport_matrix`, `compile_rhs`'s surface kinetics, the velocity
correction -- with diffrax's Kvaerno5 (an ESDIRK method: L-stable, order 5,
embedded error estimate) under a PID step controller. Derivatives go through
`diffrax.ForwardMode`, so `jax.jacfwd` of a residual built on it works, and the
result is audited against finite differences by the same `derivcheck` as every
other Jacobian in this tree.

It is deliberately not a dependency of the spoke: diffrax is imported lazily,
the solver is not registered in `axial_fit.AXIAL_SOLVERS`, and nothing minted by
a tool can reach it until that registration is a decision. The solver NAME
carries the tolerance, because a different tolerance is a different computation.
"""

from __future__ import annotations

import os

# A FAILED INNER SOLVE MUST NOT KILL THE FIT. diffrax's `throw=False` covers the
# integrator's own step failures, but Kvaerno5's implicit stage solve is an
# optimistix/lineax solve whose failures are raised by equinox through
# `jax.pure_callback` -- so at a wild parameter vector an optimiser trying its
# third multistart got `_EquinoxRuntimeError: A linear solver returned non-finite
# output` and the whole run died (measured 2026-09-03 on the estimability sweep).
# `nan` makes the same failure return NaN, which every fitter here already
# tolerates: a non-finite residual fails that start and the search moves on.
# Read by equinox AT IMPORT, so it is set here, before diffrax pulls equinox in.
os.environ.setdefault("EQX_ON_ERROR", "nan")

import jax
import jax.numpy as jnp
import numpy as np

from .axial import Bed, AxialGrid, RATE_BASES, VELOCITY_MODES, transport_matrix
from .integrate import compile_rhs

SOLVER_FAMILY = "kvaerno5-diffrax"


def _fail_soft() -> None:
    """Make equinox return NaN from a failed solve instead of raising.

    The environment variable above only works if nothing imported equinox first,
    and that is not something this module can guarantee -- a caller that imports
    `diffrax` before `tcat_kinetics.adaptive` (a test file's `importorskip`, say) gets
    the raising mode and then one bad multistart takes the whole fit down.

    So the mode is also set directly. `equinox._errors` resolves it PER CALL from
    its own module global (`if on_error == "default": on_error = EQX_ON_ERROR`), so
    assigning there takes effect for solves that follow, whatever the import order
    was. It is a third-party private global and this is the one place that touches
    it: process-local, strictly more forgiving than the default, and stated rather
    than silent. Refuses if the assignment does not take, because the alternative
    is a fit that dies hours in.
    """
    import equinox

    if getattr(equinox._errors, "EQX_ON_ERROR", "nan") == "raise":
        equinox._errors.EQX_ON_ERROR = "nan"
    mode = getattr(equinox._errors, "EQX_ON_ERROR", None)
    if mode != "nan":
        raise ValueError(
            f"equinox is in EQX_ON_ERROR={mode!r} mode, so a failed inner solve "
            "would raise and take the whole fit down instead of failing one start; "
            "this spoke could not change it. Set EQX_ON_ERROR=nan in the "
            "environment before importing diffrax or equinox.")


def solver_name(rtol: float) -> str:
    return f"{SOLVER_FAMILY}-rtol{rtol:g}"


def mol_rhs(mech, bed: Bed, grid: AxialGrid, operators: dict, *,
            velocity: str = "psu-variable", rate_basis: str = "per-catalyst-mass"):
    """``F(t, x, (k, inlet_t, inlet_c)) -> dx/dt`` and the state layout.

    x = [gas at nodes 1..n-1 (n_unk, n_gas).ravel(), coverages (n_node, n_ads).ravel()].
    The inlet is a linear table in time, passed as arguments so one compiled RHS
    serves every run.
    """
    if velocity not in VELOCITY_MODES:
        raise ValueError(f"velocity mode {velocity!r} not in {list(VELOCITY_MODES)}")
    if rate_basis not in RATE_BASES:
        raise ValueError(f"rate_basis {rate_basis!r} not in {list(RATE_BASES)}")
    dtheta_dt, rates = compile_rhs(mech)
    n_gas, n_ads, n_node = len(mech.gas), len(mech.adsorbates), grid.n_nodes
    n_unk = n_node - 1
    us0 = operators["superficial_velocity"]
    A, b = [], []
    for d in operators["dispersion"]:
        Ai, bi = transport_matrix(float(d), us0, grid, bed.length_m, bed.void_fraction)
        A.append(Ai)
        b.append(bi)
    A = jnp.asarray(np.stack(A))
    b = jnp.asarray(np.stack(b))
    G = operators["gradient"]
    void = operators["void_fraction"]
    c_total = operators["concentration_total"]
    inert_feed = operators["inert_feed_fraction"]
    f_inj = operators["injector_fraction"]
    weight = jnp.asarray([(1.0 / f_inj) if name == operators["injector_species"] else 1.0
                          for name in mech.gas])
    site_density = bed.site_density_mol_per_kg
    surface_divisor = site_density if rate_basis == "per-catalyst-mass" else 1.0
    coupling = bed.bulk_density_kg_per_m3 / bed.void_fraction
    if rate_basis == "per-site":
        coupling = coupling * site_density
    basis = mech.activity_basis
    if basis == "partial_pressure":
        rt = mech.gas_constant * operators["temperature_K"]
        to_activity = lambda c: c * rt
    elif basis == "mole_fraction":
        to_activity = lambda c: c / c_total
    elif basis == "concentration":
        to_activity = lambda c: c
    else:
        raise ValueError(f"activity_basis {basis!r} is not implemented")
    nu = np.zeros((len(mech.steps), n_gas))
    index = {name: i for i, name in enumerate(mech.gas)}
    for j, step in enumerate(mech.steps):
        if step["gas_product"] is not None:
            nu[j, index[step["gas_product"]]] += 1.0
        if step["gas_reactant"] is not None:
            nu[j, index[step["gas_reactant"]]] -= 1.0
    nu = jnp.asarray(nu)

    def F(t, x, args):
        k, inlet_t, inlet_c = args
        c = x[: n_unk * n_gas].reshape(n_unk, n_gas)
        theta = x[n_unk * n_gas:].reshape(n_node, n_ads)
        c_in = jnp.stack([jnp.interp(t, inlet_t, inlet_c[:, j]) for j in range(n_gas)])
        c_full = jnp.vstack([c_in[None, :], c])
        activity = to_activity(c_full)
        dtheta = jax.vmap(lambda th, a: dtheta_dt(th, a, k) / surface_divisor)(theta, activity)
        r = jax.vmap(lambda th, a: rates(th, a, k))(theta, activity)
        dc = jnp.einsum("snm,ms->ns", A, c) + b.T * c_in + coupling * (r @ nu)[1:]
        if velocity == "psu-variable":
            non_inert = c_full @ weight
            inert_local = c_total - non_inert
            u_local = us0 * c_total * inert_feed / inert_local
            grad_c = G @ c_full
            grad_total = G @ non_inert
            u_in = u_local[1:]
            drift = -(u_in - us0)[:, None] / void * grad_c
            expand = -(c_full[1:] / void) * (u_in / inert_local[1:] * grad_total)[:, None]
            dc = dc + drift + expand
        return jnp.concatenate([dc.ravel(), dtheta.ravel()])

    return F, (n_unk, n_gas, n_node, n_ads)


def accepted_step_times(mech, bed: Bed, grid: AxialGrid, operators: dict, k,
                        inlet, theta0, c0, *, rtol: float = 1e-6,
                        atol: float | None = None, velocity: str = "psu-variable",
                        rate_basis: str = "per-catalyst-mass",
                        inlet_knots=None, max_steps: int = 400_000):
    """WHERE the controller chose to put its steps, as a diagnostic.

    `compile_kvaerno5_integrator` saves on the CALLER's uniform grid, because
    that is what a fitter needs. The step locations the controller actually
    selected are more informative than the count of them: they are the solver's
    own statement about where this problem is hard, read off the error estimate
    rather than guessed.

    The use that motivated it: the collocation transcription's accuracy is set by
    its ELEMENT GRID, and a uniform grid is coarse exactly where an adaptive
    solver refines. Feeding these times in as element boundaries separates the
    question "is collocation a different method" from "was collocation given a
    worse grid" -- which cannot be answered while the two differ in both.

    Purely additive and diagnostic: it mints nothing, no fitter calls it, and it
    does not change what any existing solver returns. Returns the accepted step
    times as a 1-D numpy array, first to last.
    """
    import diffrax

    _fail_soft()
    atol = rtol * 1e-3 if atol is None else atol
    F, _shape = mol_rhs(mech, bed, grid, operators, velocity=velocity,
                        rate_basis=rate_basis)
    dt = operators["dt"]
    jumps = None if inlet_knots is None else jnp.asarray(np.asarray(inlet_knots, float))
    n_step = np.asarray(inlet).shape[0]
    times = jnp.arange(n_step) * dt
    x0 = jnp.concatenate([jnp.asarray(c0).ravel(), jnp.asarray(theta0).ravel()])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(F), diffrax.Kvaerno5(), t0=0.0, t1=float(times[-1]),
        dt0=dt / 10.0, y0=x0, args=(jnp.asarray(k), times, jnp.asarray(inlet)),
        # `steps=True` records every ACCEPTED step; rejected ones never appear,
        # which is what makes this the grid the solver settled on rather than
        # the grid it explored.
        saveat=diffrax.SaveAt(steps=True),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol,
                                                  jump_ts=jumps),
        max_steps=max_steps, adjoint=diffrax.ForwardMode(), throw=False)
    ts = np.asarray(sol.ts, dtype=float).ravel()
    return ts[np.isfinite(ts)]


def compile_kvaerno5_integrator(mech, bed: Bed, grid: AxialGrid, operators: dict, *,
                                rtol: float = 1e-6, atol: float | None = None,
                                velocity: str = "psu-variable",
                                rate_basis: str = "per-catalyst-mass",
                                inlet_knots=None, inlet_table=None,
                                max_steps: int = 400_000):
    """``(integrate, outlet)`` with the bed's signatures, on Kvaerno5.

    `integrate(k, inlet, theta0, c0)` takes the inlet ON THE CALLER'S GRID
    (`operators["dt"]` spacing, as the Strang solver does) and returns the gas
    and coverage fields on that grid plus a certificate slot holding the number
    of REJECTED steps (an error-controlled solver's analogue of an unconverged
    implicit solve is a step it had to redo; zero is clean). `inlet_knots`, when
    given, are the times where the inlet table is only C0 -- the reference model's `tR` -- and
    become forced step boundaries; without them the controller finds the kinks
    itself at the cost of rejected steps.

    `max_steps` bounds the solve; with `throw=False` a solve that exhausts it
    returns +inf in the certificate slot instead of raising, and a fitter treats
    that start as failed. 400k steps is ~50x what a converged 260 s record needs
    at rtol 1e-6; a start that needs more is in a regime the model should not be
    fitted in, and letting it run to millions of steps only makes that slow.

    `inlet_table=(t, c)` replaces the grid table inside the right-hand side by a
    sparse one (the reference model's `tR` knots, say): a table on a 2 ms grid has a kink at
    every grid point, and an error-controlled solver must resolve each of them.
    The `inlet` argument then only sets the output grid. When given, the
    integration is of the sparse table, which is the inlet as the reference model used it.
    """
    import diffrax

    _fail_soft()

    atol = rtol * 1e-3 if atol is None else atol
    F, (n_unk, n_gas, n_node, n_ads) = mol_rhs(mech, bed, grid, operators,
                                              velocity=velocity, rate_basis=rate_basis)
    dt = operators["dt"]
    c_total = operators["concentration_total"]
    term = diffrax.ODETerm(F)
    solver = diffrax.Kvaerno5()
    jumps = None if inlet_knots is None else jnp.asarray(np.asarray(inlet_knots, float))
    controller = diffrax.PIDController(rtol=rtol, atol=atol, jump_ts=jumps)
    table = None if inlet_table is None else (jnp.asarray(np.asarray(inlet_table[0], float)),
                                              jnp.asarray(np.asarray(inlet_table[1], float)))

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        n_step = inlet.shape[0]
        times = jnp.arange(n_step) * dt
        x0 = jnp.concatenate([c0.ravel(), theta0.ravel()])
        sol = diffrax.diffeqsolve(
            term, solver, t0=0.0, t1=times[-1], dt0=dt / 10.0, y0=x0,
            args=((k, times, inlet) if table is None else (k, table[0], table[1])),
            saveat=diffrax.SaveAt(ts=times),
            stepsize_controller=controller, max_steps=max_steps,
            adjoint=diffrax.ForwardMode(), throw=False)
        gas = sol.ys[:, : n_unk * n_gas].reshape(n_step, n_unk, n_gas)
        theta = sol.ys[:, n_unk * n_gas:].reshape(n_step, n_node, n_ads)
        # The certificate slot: rejected steps when the solve succeeded, +inf when
        # it did not -- `throw=False` keeps the failure differentiable-through and
        # silent, so it is surfaced here the way an unconverged Newton solve is
        # surfaced by the Strang scheme.
        #
        # NON-FINITE OUTPUT COUNTS AS FAILURE. Under EQX_ON_ERROR=nan a failed
        # stage solve returns NaN while `sol.result` can still read successful and
        # the rejected-step count stays finite -- so a certificate built on the
        # status alone would call a NaN trajectory admissible, which is the one
        # thing this slot exists to prevent.
        rejected = sol.stats["num_rejected_steps"].astype(jnp.float64)
        ok = (sol.result == diffrax.RESULTS.successful) & jnp.isfinite(sol.ys).all()
        return gas, theta, jnp.where(ok, rejected, jnp.inf)

    @jax.jit
    def outlet_all(k, inlet, theta0, c0):
        gas, _, _ = integrate(k, inlet, theta0, c0)
        return gas[:, -1, :] / c_total

    index = {name: i for i, name in enumerate(mech.gas)}

    def outlet(k, inlet, theta0, c0, species):
        if species not in index:
            raise ValueError(f"{species!r} is not a gas species of {list(mech.gas)}")
        return outlet_all(k, inlet, theta0, c0)[:, index[species]]

    outlet.all = outlet_all
    outlet.rtol, outlet.atol = rtol, atol
    return integrate, outlet
