"""A fast, differentiable transient integrator for ANY microkinetic mechanism.

The mechanism is not built in. `compile_rhs` and `compile_integrator` take a
`Mechanism` parsed from a model-spec artifact and close over its structure, so
adding, removing, or un-reversing a step needs no change here -- which is the
whole point, because comparing mechanisms is the science rather than a
maintenance event.

Why not `discopt.mkm.solve_transient` or `fit_kinetics_transient`? Two measured
limits, both recorded in the analysis hub's AFFILIATED-TOOLS.md:

1. `TransientRun` takes piecewise-constant inlet pressures and solves on a
   collocation mesh whose size follows the **number of input switches**. Our
   driving signal is a measured MS trace, not a clean square wave -- resampled
   to a uniform grid it is thousands of distinct levels, which is not a
   tractable mesh.
2. `TransientRun.scale` is a fixed per-run constant, not an estimated
   parameter, so the shared site-count factor cannot be fitted jointly with the
   rate constants. It has to be, because nobody has measured it for this
   catalyst.

So this module integrates the coverage ODEs directly, under `jax.lax.scan` with
a fixed-step backward Euler and a short Newton iteration. That is the same shape
of approach Kitchin's notebook takes, and for the same reasons -- see `_make_step`
for why backward Euler rather than the trapezoid rule he uses.

**It is verified against discopt, not trusted.** `verify_against_discopt` below
integrates a piecewise-constant problem both ways and reports the largest
coverage difference. A fast integrator that is quietly wrong is worse than a slow
one, and the only defence is to check it against an implementation that was
written by someone else for a different purpose.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def compile_rhs(mech):
    """Build the coverage right-hand side for ANY microkinetic mechanism.

    Returns ``(dtheta_dt, rates)`` closed over the mechanism's structure. The
    structure is Python-level -- it is fixed once the specification is read -- so
    the returned functions trace cleanly under jit and the mechanism costs
    nothing at run time.

    This is what makes switching mechanisms free. Nothing downstream knows how
    many steps there are, which are reversible, or what the species are called.
    """
    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    def rates(theta, y, k):
        """Rate of progress of each step.

        The vacancy is the remainder rather than a state, so the site balance
        holds exactly by construction instead of being something the integrator
        has to conserve.
        """
        theta_v = 1.0 - jnp.sum(theta)
        out = []
        for step in mech.steps:
            fwd = k[step["forward_index"]]
            for idx, stoich in step["reactants"].items():
                fwd = fwd * theta[idx] ** stoich
            fwd = fwd * theta_v ** step["sites_left"]
            if step["gas_reactant"] is not None:
                fwd = fwd * y[gas_index[step["gas_reactant"]]]

            if step["reverse_index"] is None:
                out.append(fwd)
                continue

            rev = k[step["reverse_index"]]
            for idx, stoich in step["products"].items():
                rev = rev * theta[idx] ** stoich
            rev = rev * theta_v ** step["sites_right"]
            if step["gas_product"] is not None:
                rev = rev * y[gas_index[step["gas_product"]]]
            out.append(fwd - rev)
        return jnp.stack(out)

    def dtheta_dt(theta, y, k):
        r = rates(theta, y, k)
        d = jnp.zeros(n_ads)
        for j, step in enumerate(mech.steps):
            for idx, stoich in step["reactants"].items():
                d = d.at[idx].add(-stoich * r[j])
            for idx, stoich in step["products"].items():
                d = d.at[idx].add(stoich * r[j])
        return d

    return dtheta_dt, rates


#: Newton iterations per step. Fixed rather than a convergence loop so the whole
#: trajectory compiles into one `lax.scan` and stays differentiable.
N_NEWTON = 4


def _make_step(dtheta_dt):
    """Close a single backward-Euler step over a mechanism's right-hand side.

    **Backward Euler, not the trapezoid rule.** Both are A-stable and the
    trapezoid rule is second-order, so it looks like the better choice -- but it
    is not L-stable, and this system is stiff enough for that to matter. With
    adsorption and surface reaction several orders of magnitude faster than the
    switching, `dt * k` reaches 1e4 at a timestep chosen to suit the data. The
    trapezoid rule responds to a stiff mode it cannot resolve by ringing: its
    amplification factor tends to -1, so the fast coverage oscillates with barely
    any decay, the Newton solve stops converging, and the trajectory goes to NaN.
    Backward Euler's factor tends to 0, so the fast modes relax to their
    quasi-steady values, which is the physically right answer and the whole
    reason a stiff solver is used here.

    The cost is first-order accuracy. That is acceptable and checked: the fast
    modes are quasi-steady on the timescale being fitted, and
    `verify_against_discopt` measures the actual error against an implicit Radau
    reference rather than assuming it is small.

    The state is clipped into the physical simplex after each step. Newton has no
    idea coverages cannot be negative, and one excursion below zero on a term
    like `theta**2` sends the next step somewhere unrecoverable.
    """

    def _step(theta, y1, k, dt, n_newton=N_NEWTON):
        guess = theta + dt * dtheta_dt(theta, y1, k)

        def residual(x):
            return x - theta - dt * dtheta_dt(x, y1, k)

        def solve(f, x0):
            jac = jax.jacfwd(f)

            def newton(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                return _project(x - step), None

            x, _ = jax.lax.scan(newton, x0, None, length=n_newton)
            return x

        def tangent_solve(g, y):
            # g is the linearisation of the residual at the solution; solving it
            # IS the implicit-function-theorem derivative of the step.
            return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(y)), y)

        # DERIVATIVES GO THROUGH THE IMPLICIT FUNCTION THEOREM, NOT THE UNROLL.
        # The primal is bit-identical to the plain 4-iteration Newton (custom_root
        # calls `solve` for the value), but the tangent is computed by solving the
        # linearised residual AT the solution rather than by differentiating
        # through the unrolled iterations. That distinction is load-bearing at a
        # stiff corner: the unrolled tangent recursion has its own stability
        # boundary, separate from backward Euler's, and past it the sensitivities
        # grow a few tenths of a percent per step -- invisible in any trajectory,
        # e^300 over a fitting window. Measured on the B29 220 C optimum with k5
        # on its 1e9 bound: unrolled-AD Jacobian columns reached 1e150 while
        # central finite differences of the same prediction were O(1e-2). The
        # IFT tangent inherits the primal's L-stability instead, because it is
        # propagated by the same (I - dt J)^{-1} that damps the state.
        return jax.lax.custom_root(residual, _project(guess), solve, tangent_solve)

    return _step


def _project(theta):
    """Clip coverages to [0, 1] and keep their sum below one site's worth."""
    theta = jnp.clip(theta, 0.0, 1.0)
    total = jnp.sum(theta)
    return jnp.where(total > 1.0, theta / total, theta)


def compile_integrator(mech):
    """Compile ``(integrate, production)`` for one mechanism.

    `integrate(k, y, dt, theta0)` returns the coverage trajectory; `y` is
    (n_grid, n_gas) measured mole fractions -- the catalyst is taken to see the
    outlet composition, a gradientless reactor.

    `production(k, y, dt, theta0, species)` returns the net per-site production
    rate of one gas species, summed over every step that releases or consumes it.
    Derived from the mechanism rather than hard-coded to one step, so a mechanism
    with two CO2-producing routes is handled without touching this file.
    """
    dtheta_dt, rates = compile_rhs(mech)
    step_fn = _make_step(dtheta_dt)
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    @jax.jit
    def integrate(k, y, dt, theta0):
        def body(theta, y1):
            nxt = step_fn(theta, y1, k, dt)
            return nxt, nxt

        _, traj = jax.lax.scan(body, theta0, y[1:])
        return jnp.vstack([theta0[None, :], traj])

    def production(k, y, dt, theta0, species):
        if species not in gas_index:
            raise ValueError(f"{species!r} is not a gas species of this mechanism "
                             f"{list(mech.gas)}")
        # Net stoichiometric coefficient of `species` in each step.
        coeffs = []
        for step in mech.steps:
            c = 0
            if step["gas_product"] == species:
                c += 1
            if step["gas_reactant"] == species:
                c -= 1
            coeffs.append(float(c))
        coeff = jnp.asarray(coeffs)

        @jax.jit
        def _run(k, y, dt, theta0):
            traj = integrate(k, y, dt, theta0)

            def at(theta, y1):
                return rates(theta, y1, k)

            r = jax.vmap(at)(traj, y)
            return r @ coeff

        return _run(k, y, dt, theta0)

    return integrate, production


def clean_surface(mech):
    return jnp.zeros(len(mech.adsorbates))


def verify_against_discopt(mech, k, temperature_K, *, segments=None,
                           rtol=1e-9, atol=1e-12, dt=2e-4):
    """Integrate a piecewise-constant problem both ways; report the difference.

    discopt's `integrate_coverages` is an implicit Radau solver at tight
    tolerance -- an independent implementation, by other people, for another
    purpose. Agreement is therefore evidence; self-consistency would not be.

    Works for any mechanism, because the discopt model is rendered from the same
    specification this integrator was compiled from. That matters more than it
    sounds: it means a NEW mechanism arrives already cross-checkable, rather than
    needing someone to hand-write a reference case for it.

    Returns ``(max_abs_difference, ours, theirs)``.
    """
    import discopt.mkm.numeric as num

    from . import mechanism as _mech

    # A free-length vector cannot drive a mechanism with derived slots: JAX
    # clips an out-of-bounds index instead of raising, so the closed step would
    # silently reuse the last constant. Extend here so every caller -- tests,
    # the pipeline's cross-check -- compares the model that actually gets fitted.
    k = np.asarray(k, dtype=float)
    if len(k) == mech.n_constants and mech.derived_names:
        from . import thermo

        k = np.asarray(thermo.closure_map(mech, temperature_K).extend(k))

    integrate, _production = compile_integrator(mech)
    n_gas = len(mech.gas)
    if segments is None:
        # A step from lean to rich and back, piecewise constant so both
        # integrators are solving exactly the same problem.
        lean = {"CO": 0.020, "O2": 0.185}
        rich = {"CO": 0.002, "O2": 0.195}
        segments = [(lean, 4.0), (rich, 4.0), (lean, 4.0)]

    model, _reactor = _mech.build(mech, k, temperature_K)
    gas_objects = {s.name: s for s in model.gas_species}
    ads_objects = {a.name: a for a in _adsorbates(model)}

    theta_ours = np.zeros(len(mech.adsorbates))
    theta_theirs = np.zeros(len(mech.adsorbates))
    worst = 0.0

    for fractions, duration in segments:
        n = int(round(duration / dt)) + 1
        y = jnp.stack(
            [jnp.full(n, float(fractions.get(name, 0.0))) for name in mech.gas], axis=1
        )
        traj = integrate(jnp.asarray(k), y, dt, jnp.asarray(theta_ours))
        theta_ours = np.asarray(traj[-1])

        conc = {gas_objects[name]: float(fractions.get(name, 0.0)) for name in mech.gas}
        # theta0 MUST be keyed by adsorbate objects. String keys are accepted and
        # silently ignored, and the surface then starts clean -- which in a
        # chained comparison like this one looks exactly like an integrator bug.
        theirs = num.integrate_coverages(
            model, conc, temperature_K, np.array([0.0, duration]),
            theta0={ads_objects[name]: float(v)
                    for name, v in zip(mech.adsorbates, theta_theirs)},
            rtol=rtol, atol=atol,
        )
        names = [a.name for a in _adsorbates(model)]
        theta_theirs = np.array(
            [float(np.asarray(theirs.y)[names.index(n), -1]) for n in mech.adsorbates]
        )
        worst = max(worst, float(np.max(np.abs(theta_ours - theta_theirs))))

    return worst, theta_ours, theta_theirs


def _adsorbates(model):
    for attr in ("adsorbates", "adsorbate_species", "surface_species"):
        found = getattr(model, attr, None)
        if found:
            return list(found)
    raise AttributeError("cannot find the adsorbate list on the discopt model")
