"""A fast, differentiable transient integrator for the five-step mechanism.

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
a fixed-step implicit trapezoid and two Newton iterations. That is the same
approach Kitchin's notebook takes, and for the same reasons.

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


def rates(theta, y_co, y_o2, k):
    """Rates of progress for the five steps.

    `theta` is (theta_CO, theta_O2, theta_O, theta_CO2); the vacancy is the
    remainder, so the site balance holds exactly rather than approximately.
    """
    th_co, th_o2, th_o, th_co2 = theta
    th_v = 1.0 - (th_co + th_o2 + th_o + th_co2)
    k1, km1, k2, km2, k3, km3, k4, k5 = k

    r1 = k1 * y_co * th_v - km1 * th_co
    r2 = k2 * y_o2 * th_v - km2 * th_o2
    r3 = k3 * th_o2 * th_v - km3 * th_o * th_o
    r4 = k4 * th_co * th_o
    r5 = k5 * th_co2
    return r1, r2, r3, r4, r5


def dtheta_dt(theta, y_co, y_o2, k):
    r1, r2, r3, r4, r5 = rates(theta, y_co, y_o2, k)
    return jnp.array([r1 - r4, r2 - r3, 2.0 * r3 - r4, r4 - r5])


#: Newton iterations per step. Fixed rather than a convergence loop so the whole
#: trajectory compiles into one `lax.scan` and stays differentiable.
N_NEWTON = 4


def _step(theta, y_co0, y_o20, y_co1, y_o21, k, dt, n_newton=N_NEWTON):
    """One backward-Euler step, solved by a short damped Newton iteration.

    **Backward Euler, not the trapezoid rule.** Both are A-stable and the
    trapezoid rule is second-order, so it looks like the better choice -- but it
    is not L-stable, and this system is stiff enough for that to matter. With
    adsorption and surface reaction several orders of magnitude faster than the
    switching, `dt * k4` reaches 1e4 at a timestep chosen to suit the data.
    The trapezoid rule responds to a stiff mode it cannot resolve by ringing:
    its amplification factor tends to -1, so the fast coverage oscillates with
    barely any decay, the Newton solve stops converging, and the trajectory goes
    to NaN. Backward Euler's factor tends to 0, so the fast modes relax to their
    quasi-steady values, which is the physically right answer and the whole
    reason a stiff solver is used here.

    The cost is first-order accuracy. That is acceptable and checked: the fast
    modes are quasi-steady on the timescale being fitted, and
    `verify_against_discopt` measures the actual error against an implicit Radau
    reference rather than assuming it is small.

    The state is clipped into the physical simplex after each step. Newton has no
    idea coverages cannot be negative, and one excursion below zero on a term
    like `theta_O**2` sends the next step somewhere unrecoverable.
    """
    del y_co0, y_o20  # backward Euler evaluates only at the end of the step
    guess = theta + dt * dtheta_dt(theta, y_co1, y_o21, k)

    def residual(x):
        return x - theta - dt * dtheta_dt(x, y_co1, y_o21, k)

    jac = jax.jacfwd(residual)

    def newton(x, _):
        step = jnp.linalg.solve(jac(x), residual(x))
        return _project(x - step), None

    x, _ = jax.lax.scan(newton, _project(guess), None, length=n_newton)
    return x


def _project(theta):
    """Clip coverages to [0, 1] and keep their sum below one site's worth."""
    theta = jnp.clip(theta, 0.0, 1.0)
    total = jnp.sum(theta)
    return jnp.where(total > 1.0, theta / total, theta)


@jax.jit
def integrate(k, y_co, y_o2, dt, theta0):
    """Integrate coverages over a uniform grid driven by measured gas signals.

    `y_co` and `y_o2` are the measured mole fractions on that grid: the catalyst
    is taken to see the outlet composition (a gradientless reactor). Returns the
    coverage trajectory, one row per grid point.
    """
    def body(theta, inputs):
        y_co0, y_o20, y_co1, y_o21 = inputs
        nxt = _step(theta, y_co0, y_o20, y_co1, y_o21, k, dt)
        return nxt, nxt

    pairs = (y_co[:-1], y_o2[:-1], y_co[1:], y_o2[1:])
    _, traj = jax.lax.scan(body, theta0, pairs)
    return jnp.vstack([theta0[None, :], traj])


@jax.jit
def co2_production(k, y_co, y_o2, dt, theta0):
    """Per-site CO2 production rate over the run: step 5's rate of progress.

    Multiplied by a scale factor (sites per total molar flow) this is the CO2
    mole fraction the MS sees. The scale is fitted, not assumed -- see fit.py.
    """
    traj = integrate(k, y_co, y_o2, dt, theta0)
    return k[7] * traj[:, 3]


def clean_surface():
    return jnp.zeros(4)


def verify_against_discopt(k, temperature_K, *, segments=None, rtol=1e-9, atol=1e-12):
    """Integrate a piecewise-constant problem both ways; report the difference.

    discopt's `integrate_coverages` is an implicit Radau solver at tight
    tolerance. Agreement to a few times 1e-9 means the fast integrator's error is
    dominated by its fixed step, not by a mistake in the mechanism.

    Returns ``(max_abs_difference, ours, theirs)``.
    """
    import discopt.mkm.numeric as num

    from . import mechanism

    if segments is None:
        # A step from lean to rich and back -- piecewise constant so both
        # integrators are solving exactly the same problem.
        segments = [(0.020, 0.185, 4.0), (0.002, 0.195, 4.0), (0.020, 0.185, 4.0)]

    dt = 2e-4
    theta_ours = np.zeros(4)
    theta_theirs = np.zeros(4)
    worst = 0.0

    model, _reactor = mechanism.build(k, temperature_K)
    gas = {s.name: s for s in model.gas_species}
    ads = {a.name: a for a in _adsorbates(model)}
    ads_order = ["CO*", "O2*", "O*", "CO2*"]

    for y_co, y_o2, duration in segments:
        n = int(round(duration / dt)) + 1
        grid_co = jnp.full(n, y_co)
        grid_o2 = jnp.full(n, y_o2)
        traj = integrate(jnp.asarray(k), grid_co, grid_o2, dt, jnp.asarray(theta_ours))
        theta_ours = np.asarray(traj[-1])

        conc = {gas["CO"]: y_co, gas["O2"]: y_o2, gas["CO2"]: 0.0}
        t_eval = np.array([0.0, duration])
        # theta0 MUST be keyed by adsorbate objects. String keys are accepted
        # and silently ignored, and the surface then starts clean -- which in a
        # chained comparison like this one looks exactly like an integrator bug.
        theirs = num.integrate_coverages(
            model, conc, temperature_K, t_eval,
            theta0={ads[name]: float(v) for name, v in zip(ads_order, theta_theirs)},
            rtol=rtol, atol=atol,
        )
        theta_theirs = np.array([_final(theirs, model, name) for name in ads_order])

        worst = max(worst, float(np.max(np.abs(theta_ours - theta_theirs))))

    return worst, theta_ours, theta_theirs


def _final(result, model, adsorbate_name):
    """Pull the last coverage for one adsorbate out of discopt's return value.

    `integrate_coverages` returns an OdeResult whose `y` is (state, time), with
    states in the model's own adsorbate order -- so the name lookup goes through
    the model rather than assuming this module's ordering matches theirs.
    """
    names = [a.name for a in _adsorbates(model)]
    if adsorbate_name not in names:
        raise KeyError(f"{adsorbate_name!r} not among discopt adsorbates {names}")
    return float(np.asarray(result.y)[names.index(adsorbate_name), -1])


def _adsorbates(model):
    for attr in ("adsorbates", "adsorbate_species", "surface_species"):
        found = getattr(model, attr, None)
        if found:
            return list(found)
    raise AttributeError("cannot find the adsorbate list on the discopt model")
