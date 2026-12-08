"""A fast, differentiable transient integrator for ANY microkinetic mechanism.

The mechanism is not built in. `compile_rhs` and `compile_integrator` take a
`Mechanism` parsed from a model-spec artifact and close over its structure, so
adding, removing, or un-reversing a step needs no change here -- which is the
whole point, because comparing mechanisms is the science rather than a
maintenance event.

Why not `discopt.mkm.solve_transient` or `fit_kinetics_transient`? Two measured
limits:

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


def require_slot_count(k, n_slots: int, where: str) -> None:
    """Refuse a constant vector whose length is not the mechanism's slot count.

    JAX CLAMPS an out-of-range index where NumPy raises, so a vector one slot
    short reads the last constant in the missing slot's place and every rate is
    computed against a different model with no error (a parameter vector missing
    its closure slots, or carrying a scale slot it should not). Shapes are static
    under tracing, so this raises while the program is built and costs nothing per
    evaluation. Called at the top of every rate body.
    """
    shape = jnp.shape(k)
    if len(shape) != 1 or shape[0] != n_slots:
        raise ValueError(
            f"{where}: the constant vector has shape {tuple(shape)}, and this mechanism "
            f"takes exactly {n_slots} slots (free constants plus derived ones); extend a "
            "free-length vector with thermo.closure_map(...).extend first")


def _denominator_at(step, theta, theta_v, y, k, gas_index):
    """`constant_term + sum k[slot] * factors` of a rational step, or 1."""
    block = step["denominator"]
    if block is None:
        return 1.0
    total = block["constant_term"]
    for term in block["terms"]:
        value = k[term["slot"]]
        for idx, power in term.get("adsorbates", {}).items():
            value = value * theta[idx] ** power
        if term.get("sites"):
            value = value * theta_v ** term["sites"]
        if "gas" in term:
            name, power = term["gas"]
            value = value * y[gas_index[name]] ** power
        total = total + value
    return total


def compile_rhs(mech):
    """Build the coverage right-hand side for ANY microkinetic mechanism.

    Returns ``(dtheta_dt, rates)`` closed over the mechanism's structure. The
    structure is Python-level -- it is fixed once the specification is read -- so
    the returned functions trace cleanly under jit and the mechanism costs
    nothing at run time.

    This is what makes switching mechanisms free. Nothing downstream knows how
    many steps there are, which are reversible, or what the species are called.

    A mechanism with quasi-equilibrated steps has no right-hand side in this
    sense -- their rates are unknowns of an algebraic constraint, not functions
    of the state -- so it is REFUSED here, by name. Every other integrator in the
    library (the bed, the error-controlled solver, the gas twin) starts from this
    function, which makes this the one refusal that covers them all. The
    gradientless path handles such mechanisms through `compile_dae_rhs`.

    A mechanism on SEVERAL site types (`mechanism.site_pairs`) is computed here
    too, by `_compile_multisite_part`: coverages per own site type, rates per
    total site. The beds refuse it themselves (`mechanism.require_single_site`).
    """
    from .mechanism import require_kinetic_steps, require_mass_action_rates

    require_kinetic_steps(mech, "compile_rhs")
    require_mass_action_rates(mech, "compile_rhs", allow_denominator=True)
    return _compile_kinetic_part(mech, list(mech.steps))


def _compile_kinetic_part(mech, kinetic):
    """The mass-action body of `compile_rhs`, over the steps in ``kinetic``.

    Factored so the DAE path can build the kinetic half of its residual from
    EXACTLY the computation the plain path uses -- same loop, same operation
    order -- while skipping the equilibrated steps. For a mechanism without
    equilibrated steps ``kinetic`` is every step and this IS `compile_rhs`; the
    gradientless golden (`tests/test_gradientless_golden.py`) holds that
    bit-identical.

    ``rates`` returns one entry per step in ``kinetic``, in that order; the DAE
    path re-interleaves them with the multipliers in specification order.
    """
    from .mechanism import require_no_quasi_steady

    # The shared mass-action body reads a slot for every term; a quasi-steady
    # reference term has none (k[None] broadcasts under JAX). One refusal
    # here covers compile_rhs, the DAE path, and everything built on them.
    require_no_quasi_steady(mech, "the mass-action rate body")
    n_ads = len(mech.adsorbates)
    n_slots = mech.n_slots
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    # The no-projection Newton in `_make_step` leans on the residual being
    # polynomial in theta: smooth and finite for the slightly negative
    # excursions a damped iterate can make. Integer exponents guarantee that;
    # a fractional one would make theta**s NaN below zero, silently. Checked
    # over EVERY step, equilibrated ones included: their constraint rows are
    # polynomial for the same reason.
    for step in mech.steps:
        exponents = [step["sites_left"], step["sites_right"], step["rate_sites"],
                     *step["reactants"].values(), *step["products"].values()]
        for e in exponents:
            if float(e) != int(e):
                raise ValueError(
                    f"step {step.get('name', '?')!r} carries a non-integer "
                    f"exponent {e!r}; the projection-free implicit step "
                    "requires a polynomial residual (integer site counts and "
                    "stoichiometries)")
    # A NEGATIVE rate exponent (a step lumped through an equilibrated
    # intermediate: rate ~ theta_v**-1) is rational, not polynomial, and this
    # body must never see one: `compile_rhs` refuses it, and the gradientless
    # path solves such a mechanism through `compile_rational_rhs`, where the
    # denominator is CLEARED from the residual before Newton sees it.
    for step in kinetic:
        if step["rate_sites"] < 0:
            raise ValueError(
                f"step {step['name']!r} divides its rate by the vacancy (site exponent "
                f"{step['rate_sites']}); the mass-action body cannot evaluate it")
    # A rational DENOMINATOR (a Briggs-Haldane lump, `constant_term + sum Q m`)
    # is welcome here: bounded below by its constant term for non-negative
    # coverages, it is as ordinary as mass action for the implicit step, and
    # a mechanism without one computes exactly what it always did.

    # Several site types: a separate body, so a one-site mechanism never
    # traces a single different operation (the goldens hold that).
    if mech.multisite is not None:
        return _compile_multisite_part(mech, kinetic)

    def rates(theta, y, k):
        """Rate of progress of each step.

        The vacancy is the remainder rather than a state, so the site balance
        holds exactly by construction instead of being something the integrator
        has to conserve.
        """
        require_slot_count(k, n_slots, "the mass-action rate body")
        theta_v = 1.0 - jnp.sum(theta)
        out = []
        for step in kinetic:
            fwd = k[step["forward_index"]]
            for idx, stoich in step["reactants"].items():
                fwd = fwd * theta[idx] ** stoich
            fwd = fwd * theta_v ** step["rate_sites"]
            if step["gas_reactant"] is not None:
                fwd = fwd * y[gas_index[step["gas_reactant"]]]

            net = fwd
            if step["reverse_index"] is not None:
                rev = k[step["reverse_index"]]
                for idx, stoich in step["products"].items():
                    rev = rev * theta[idx] ** stoich
                rev = rev * theta_v ** step["sites_right"]
                if step["gas_product"] is not None:
                    rev = rev * y[gas_index[step["gas_product"]]]
                net = fwd - rev
            if step["denominator"] is not None:
                # One denominator for BOTH directions: the reversible
                # Briggs-Haldane law (k_p Pf - K_rev Pr) / (1 + Q m) shares it, and
                # that is what keeps the lumped step's equilibrium (net = 0 at
                # K_rev Pr = k_p Pf) independent of Q -- detailed balance on the
                # numerator alone.
                net = net / _denominator_at(step, theta, theta_v, y, k, gas_index)
            out.append(net)
        return jnp.stack(out)

    def dtheta_dt(theta, y, k):
        r = rates(theta, y, k)
        d = jnp.zeros(n_ads)
        for j, step in enumerate(kinetic):
            for idx, stoich in step["reactants"].items():
                d = d.at[idx].add(-stoich * r[j])
            for idx, stoich in step["products"].items():
                d = d.at[idx].add(stoich * r[j])
        return d

    return dtheta_dt, rates


def _site_groups(mech):
    """Adsorbate indices on each site type, in `multisite['sites']` order."""
    site = np.asarray(mech.multisite["adsorbate_site"], dtype=int)
    return [np.flatnonzero(site == w) for w in range(len(mech.multisite["sites"]))]


def _compile_multisite_part(mech, kinetic):
    """`_compile_kinetic_part` for several site types (`mechanism._parse_multisite`).

    ``theta`` holds each adsorbate's coverage as a fraction of its OWN site
    type; each type's vacancy is 1 minus its own coverages. A rate is per
    TOTAL site: ``weight * k * prod(activity) * prod(theta)``, the weight being
    f_a for a step on one site of type a and c_ab for a step on the ordered
    pair (a, b), the same in both directions. ``dtheta_dt`` divides each
    adsorbate's stoichiometric sum by its own type's site fraction. Mass
    action only (`_parse_multisite` refuses a rate_law, an equilibrated step
    and a quasi-steady species on several site types).
    """
    dtheta_dt, rates, _ = _multisite_bodies(mech, kinetic)
    return dtheta_dt, rates


def _multisite_bodies(mech, kinetic):
    """``(dtheta_dt, rates, directional_at)`` for several site types.

    ``directional_at(theta, vacancies, y, k)`` returns the forward and reverse
    rates of every step (zero reverse for an irreversible one) with each site
    type's vacancy SUPPLIED, in the mechanism's site order. ``rates`` is
    ``forward - reverse`` with the vacancies taken as 1 minus the coverages,
    computed in exactly the operation order it always was.
    """
    n_ads = len(mech.adsorbates)
    n_slots = mech.n_slots
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    groups = _site_groups(mech)
    fractions = np.asarray(mech.multisite["fractions"], dtype=float)
    # numpy, never jnp, for the same reason as the production coefficients:
    # a jnp constant built inside a trace would be closed over as a tracer.
    inv_fraction = 1.0 / fractions[np.asarray(mech.multisite["adsorbate_site"], dtype=int)]

    def vacancies(theta):
        return [1.0 - jnp.sum(theta[g]) if len(g) else jnp.asarray(1.0) for g in groups]

    def directional_at(theta, vac, y, k):
        """Forward and reverse rate of each step, per total site, vacancies supplied."""
        require_slot_count(k, n_slots, "the multi-site mass-action rate body")
        if len(vac) != len(groups):
            raise ValueError(f"{len(vac)} vacancies supplied for {len(groups)} site types")
        fwds, revs = [], []
        for step in kinetic:
            weight = step["site_weight"]
            fwd = weight * k[step["forward_index"]]
            for idx, stoich in step["reactants"].items():
                fwd = fwd * theta[idx] ** stoich
            for where, n in step["vacancies_left"].items():
                fwd = fwd * vac[where] ** n
            if step["gas_reactant"] is not None:
                fwd = fwd * y[gas_index[step["gas_reactant"]]]
            rev = jnp.zeros_like(fwd)
            if step["reverse_index"] is not None:
                rev = weight * k[step["reverse_index"]]
                for idx, stoich in step["products"].items():
                    rev = rev * theta[idx] ** stoich
                for where, n in step["vacancies_right"].items():
                    rev = rev * vac[where] ** n
                if step["gas_product"] is not None:
                    rev = rev * y[gas_index[step["gas_product"]]]
            fwds.append(fwd)
            revs.append(rev)
        return jnp.stack(fwds), jnp.stack(revs)

    def rates(theta, y, k):
        """Rate of progress of each step, per total site."""
        fwd, rev = directional_at(theta, vacancies(theta), y, k)
        return fwd - rev

    def dtheta_dt(theta, y, k):
        r = rates(theta, y, k)
        d = jnp.zeros(n_ads)
        for j, step in enumerate(kinetic):
            for idx, stoich in step["reactants"].items():
                d = d.at[idx].add(-stoich * r[j])
            for idx, stoich in step["products"].items():
                d = d.at[idx].add(stoich * r[j])
        return d * inv_fraction

    return dtheta_dt, rates, directional_at


def compile_multisite_rates(mech):
    """Rates of a several-site-type mechanism with each vacancy SUPPLIED.

    `compile_rhs` takes each type's vacancy as 1 minus its coverages. Near a
    saturated site type that subtraction keeps few significant digits, and a
    caller that carries the vacancy itself (a log-coverage solver, say) needs
    rates accurate to the last digit there. The analogue of
    `compile_rational_rhs`'s ``rates_at`` for several site types.

    Returns ``(rates_at, directional_at)``:
    ``rates_at(theta, vacancies, y, k)`` the net rate of every step and
    ``directional_at(theta, vacancies, y, k)`` its forward and reverse rates
    (gross rates), both per total site. ``vacancies`` is one value per site
    type, in the order of the mechanism's site declaration; ``theta`` as in
    `compile_rhs` (fractions of each adsorbate's own site type).
    """
    from .mechanism import require_kinetic_steps, require_mass_action_rates

    require_kinetic_steps(mech, "compile_multisite_rates")
    require_mass_action_rates(mech, "compile_multisite_rates")
    if mech.multisite is None:
        raise ValueError(f"{mech.spec_id} has one site type; use compile_rhs "
                         "(or compile_rational_rhs for a supplied vacancy)")
    _compile_kinetic_part(mech, list(mech.steps))  # the same checks compile_rhs makes
    _, _, directional_at = _multisite_bodies(mech, list(mech.steps))

    def rates_at(theta, vac, y, k):
        fwd, rev = directional_at(theta, vac, y, k)
        return fwd - rev

    return rates_at, directional_at


def _multisite_projection(mech):
    """``(project, inside)``: `_project` and the SDIRK2 simplex test, per site type.

    Each type is its own simplex (its coverages and its vacancy sum to one),
    so the globalisation clips and rescales each type separately, and a stage
    is inside when every type's vacancy is non-negative.
    """
    groups = [g for g in _site_groups(mech) if len(g)]

    def project(theta):
        theta = jnp.clip(theta, 0.0, 1.0)
        for g in groups:
            total = jnp.sum(theta[g])
            theta = theta.at[g].set(jnp.where(total > 1.0, theta[g] / total, theta[g]))
        return theta

    def inside(state):
        ok = jnp.min(state) >= -SDIRK2_SIMPLEX_TOL
        for g in groups:
            ok = ok & (1.0 - jnp.sum(state[g]) >= -SDIRK2_SIMPLEX_TOL)
        return ok

    return project, inside


def compile_rational_rhs(mech):
    """A mechanism with a lumped step: rates that divide by the vacancy.

    A step lumped through an equilibrated intermediate (`rate_law.site_exponent`
    < 0) has a rate ~ theta_v**-1: the site the equilibrium released before the
    slow step. That is the honest limit and it is singular at a full surface,
    so the SOLVE has to keep the vacancy positive by construction rather than
    by luck. Clearing the denominator (posing theta_v**p (x - theta) = dt N(x))
    was tried first and is the wrong trick here: it adds a spurious root
    manifold at theta_v = 0 that Newton finds from a clean surface at
    k1 = 10^3.4, because near saturation it weights the true dynamics by
    theta_v**p and solves N(x) = 0 instead. The trick that fits is the one stiff
    surface-kinetics solvers use for a positive quantity: carry the vacancy as
    z = ln theta_v, an unknown of the implicit step beside the coverages, with
    the site balance exp(z) + sum theta = 1 as an explicit equation. exp is
    entire, 1/theta_v is exp(-z), Newton cannot cross zero, and there are no
    extraneous roots -- see `_make_rational_step`.

    Returns ``(dtheta_dt, rates, rates_at)``: the rational right-hand side and
    per-step rates on the site balance (for production and certificates, on a
    trajectory whose roots all have theta_v > 0), and ``rates_at(theta,
    theta_v, y, k)`` with the vacancy supplied, which the step uses.
    """
    from .mechanism import require_kinetic_steps, require_single_site

    require_kinetic_steps(mech, "compile_rational_rhs")
    require_single_site(mech, "compile_rational_rhs (a lumped step)")
    if not any(s["rate_sites"] < 0 for s in mech.steps):
        raise ValueError(f"{mech.spec_id} has no lumped step; use compile_rhs")
    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    for step in mech.steps:
        for e in (step["sites_left"], step["sites_right"], step["rate_sites"],
                  *step["reactants"].values(), *step["products"].values()):
            if float(e) != int(e):
                raise ValueError(f"step {step['name']!r} carries a non-integer exponent {e!r}")

    def rates_at(theta, theta_v, y, k):
        require_slot_count(k, mech.n_slots, "the rational rate body")
        out = []
        for step in mech.steps:
            fwd = k[step["forward_index"]]
            for idx, stoich in step["reactants"].items():
                fwd = fwd * theta[idx] ** stoich
            fwd = fwd * theta_v ** step["rate_sites"]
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

    def stoich_sum(r):
        d = jnp.zeros(n_ads)
        for j, step in enumerate(mech.steps):
            for idx, stoich in step["reactants"].items():
                d = d.at[idx].add(-stoich * r[j])
            for idx, stoich in step["products"].items():
                d = d.at[idx].add(stoich * r[j])
        return d

    def rates(theta, y, k):
        return rates_at(theta, 1.0 - jnp.sum(theta), y, k)

    def dtheta_dt(theta, y, k):
        return stoich_sum(rates(theta, y, k))

    def dtheta_dt_at(theta, theta_v, y, k):
        return stoich_sum(rates_at(theta, theta_v, y, k))

    return dtheta_dt, rates, dtheta_dt_at


#: The vacancy the predictor floors ln theta_v at: 1e-15 of a monolayer, below
#: anything the data resolves; it seeds the guess only.
LOG_VACANCY_FLOOR = -34.5


def _make_rational_step(dtheta_dt, dtheta_dt_at, n_ads, budget=None, gate=None):
    """`_make_step` with the vacancy carried as z = ln theta_v.

    Unknowns ``x = [theta_next, z]``; rows: the backward-Euler balance of every
    coverage with the vacancy taken as exp(z), and the site balance
    exp(z) + sum theta_next - 1 = 0. Square, smooth, positive by construction:
    a globalising iterate can put theta at the simplex edge and z at -30
    without a single division. The IFT tangent is on the augmented Jacobian
    and unchanged in kind. The certificate is read on the RATIONAL residual at
    the site balance, so it is finite exactly when the root is a solution with
    theta_v > 0 -- the site-balance row makes the two vacancies agree there.
    """
    n_projected, n_polish = budget or (N_PROJECTED, N_POLISH)
    gate_projected, gate_polish = gate or (None, None)

    def _step(theta, y1, k, dt):
        theta_v0 = jnp.maximum(1.0 - jnp.sum(theta), jnp.exp(LOG_VACANCY_FLOOR))
        theta_guess = _project(theta + dt * dtheta_dt_at(theta, theta_v0, y1, k))
        z_guess = jnp.log(jnp.maximum(1.0 - jnp.sum(theta_guess), jnp.exp(LOG_VACANCY_FLOOR)))
        guess = jnp.concatenate([theta_guess, jnp.asarray([z_guess])])

        def residual(x):
            th, z = x[:n_ads], x[n_ads]
            theta_v = jnp.exp(z)
            balance = th - theta - dt * dtheta_dt_at(th, theta_v, y1, k)
            site = theta_v + jnp.sum(th) - 1.0
            return jnp.concatenate([balance, jnp.asarray([site])])

        def project(x):
            return jnp.concatenate([_project(x[:n_ads]),
                                    jnp.asarray([jnp.clip(x[n_ads], LOG_VACANCY_FLOOR, 0.0)])])

        def solve(f, x0):
            jac = jax.jacfwd(f)

            def projected(x, _):
                return project(x - jnp.linalg.solve(jac(x), f(x))), None

            def polish(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                damp = TRUST_RADIUS / (TRUST_RADIUS + jnp.linalg.norm(step))
                return x - damp * step, None

            x = _phase(lambda v: projected(v, None)[0], x0, n_projected, f, gate_projected)
            x = _phase(lambda v: polish(v, None)[0], x, n_polish, f, gate_polish)
            return x

        def tangent_solve(g, y):
            return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(y)), y)

        x = jax.lax.custom_root(residual, guess, solve, tangent_solve)
        th = x[:n_ads]
        resnorm = jax.lax.stop_gradient(
            jnp.max(jnp.abs(th - theta - dt * dtheta_dt(th, y1, k))))
        return th, resnorm

    return _step


def compile_dae_rhs(mech):
    """The pieces of the index-1 DAE for a mechanism with equilibrated steps.

    Returns ``(rhs_kin, rates_kin, S_eq, constraint)``:

    * ``rhs_kin(theta, y, k)`` and ``rates_kin(theta, y, k)`` -- the mass-action
      part over the KINETIC steps only, built by `_compile_kinetic_part`;
    * ``S_eq`` -- (n_ads, n_eq) net adsorbate stoichiometry of each equilibrated
      step, so the coverage balance is ``dtheta/dt = rhs_kin + S_eq @ r_eq`` with
      ``r_eq`` the unknown net rates;
    * ``constraint(theta, y, k)`` -- (n_eq,) the equilibrium relations, zero on
      the quasi-equilibrium manifold.

    **Quasi-equilibrium is an algebraic constraint, not a rate law.** In the
    limit k_i, k_-i -> inf at fixed K_i = k_i/k_-i the step's net rate is
    finite but no longer a function of the state: it is whatever the slow
    steps require to keep ``K_i * Pf_i(theta, y) = Pr_i(theta, y)`` true, where
    Pf and Pr are the mass-action products WITHOUT their constants. That is the
    Michaelis-Menten limit (Transtrum & Qiu 2016) and the species-pooling
    reduction of Radulescu et al. 2012, stated as a DAE: the rate is a Lagrange
    multiplier, the relation is the constraint, and with the site balance held
    by construction the system is index one whenever the equilibrated steps are
    stoichiometrically independent.

    The constraint is NORMALISED by ``1 + K``: ``(K Pf - Pr) / (1 + K)`` is
    bounded by ``max(Pf, Pr) <= 1`` for every K, so the backward-Euler
    certificate `resnorm` -- the max-abs residual over coverage rows AND
    constraint rows -- stays in coverage units and `NEWTON_ADMISSIBLE` means
    what it always meant. Without it a K of 1e10 would put the constraint row
    ten decades above the coverage rows and every solve would read as
    unconverged. The normaliser is numerical, not physical.
    """
    from .mechanism import require_kinetic_steps  # noqa: F401  (the sibling refusal)
    from .mechanism import require_single_site

    require_single_site(mech, "compile_dae_rhs (equilibrated steps)")
    positions = mech.equilibrated_steps
    if not positions:
        raise ValueError(f"{mech.spec_id} has no equilibrated step; use compile_rhs")
    kinetic = [s for i, s in enumerate(mech.steps) if i not in positions]
    equilibrated = [mech.steps[i] for i in positions]
    rhs_kin, rates_kin = _compile_kinetic_part(mech, kinetic)

    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    S = np.zeros((n_ads, len(equilibrated)))
    for col, step in enumerate(equilibrated):
        for idx, stoich in step["reactants"].items():
            S[idx, col] -= stoich
        for idx, stoich in step["products"].items():
            S[idx, col] += stoich
    # Dependent fast steps (a full cycle equilibrated) leave one multiplier
    # undetermined -- the augmented Jacobian is structurally singular, and the
    # equilibrium constants are not independent either (one is the product of
    # the others). Refuse rather than let Newton find a spurious root.
    rank = int(np.linalg.matrix_rank(S)) if S.size else 0
    if rank < len(equilibrated):
        raise ValueError(
            f"{mech.spec_id}: the equilibrated steps "
            f"{[s['name'] for s in equilibrated]} are stoichiometrically dependent "
            f"(rank {rank} of {len(equilibrated)}); equilibrating a closed cycle "
            "leaves a multiplier undetermined and its constants are not "
            "independent. Equilibrate a spanning subset.")

    def constraint(theta, y, k):
        require_slot_count(k, mech.n_slots, "the equilibrium constraint rows")
        theta_v = 1.0 - jnp.sum(theta)
        out = []
        for step in equilibrated:
            K = k[step["equilibrium_index"]]
            pf = 1.0
            for idx, stoich in step["reactants"].items():
                pf = pf * theta[idx] ** stoich
            pf = pf * theta_v ** step["sites_left"]
            if step["gas_reactant"] is not None:
                pf = pf * y[gas_index[step["gas_reactant"]]]
            pr = 1.0
            for idx, stoich in step["products"].items():
                pr = pr * theta[idx] ** stoich
            pr = pr * theta_v ** step["sites_right"]
            if step["gas_product"] is not None:
                pr = pr * y[gas_index[step["gas_product"]]]
            out.append((K * pf - pr) / (1.0 + K))
        return jnp.stack(out)

    # Index one at the clean surface, where every fit starts: the augmented
    # Jacobian [[I - dt J_kin, -S], [dg/dtheta, 0]] is nonsingular as dt -> 0
    # exactly when the Schur block (dg/dtheta) @ S is. A step whose constraint
    # has ZERO gradient on the clean surface -- both sides squared coverages,
    # `2 A* <=> 2 B*` -- cannot be started by Newton from there, and refusing at
    # compile time names it instead of letting the first step return a
    # non-solution with a loud certificate and no explanation.
    theta0 = jnp.zeros(n_ads)
    k_unit = jnp.ones(mech.n_slots)
    y_unit = jnp.ones(len(mech.gas))
    schur = np.asarray(jax.jacfwd(constraint)(theta0, y_unit, k_unit)) @ S
    if int(np.linalg.matrix_rank(schur)) < len(equilibrated):
        raise ValueError(
            f"{mech.spec_id}: the equilibrium constraints of "
            f"{[s['name'] for s in equilibrated]} are singular on the clean surface "
            "(the DAE is not index one there), so the integrator cannot start from "
            "the surface every fit starts from")

    return rhs_kin, rates_kin, jnp.asarray(S), constraint


#: The two-phase Newton budget, fixed rather than a convergence loop so the
#: whole trajectory compiles into one `lax.scan` and stays differentiable.
#: Phase one GLOBALISES: projected Newton, whose clipping keeps the iterate in
#: the physical basin (measured: at a forcing switch the unguarded iteration
#: runs off to theta ~ [-0.95, 2.67, ...] and ping-pongs near a spurious
#: attractor forever). Phase two POLISHES: damped, UNPROJECTED Newton from the
#: globalised point, so the returned value is a genuine root of the residual --
#: which is what `custom_root`'s implicit-function-theorem tangent linearises.
#: An unconverged or projected iterate makes primal and tangent inconsistent:
#: the measured 2026-08-29 defect (AD Jacobian ~3e-2 absolute error at a
#: saturated optimum, soft singular values fabricated 40x too small).
#: Measured with 6+6 on a stiff switching trajectory (dt*k ~ 2e3): worst
#: residual 6e-13, coverages interior, FD-vs-AD per-column agreement 5e-5,
#: h-sweep cleanly second-order to 4e-9. Retuning any of these constants
#: changes what the solver computes: that is a new solver id, never an edit.
#: THE BUDGET IS PART OF THE SOLVER'S NAME, because changing it changes the
#: trajectory. 6+6 was validated at `dt*k ~ 2e3` and is NOT enough at the
#: constants real campaigns actually fit: measured 2026-09-04 at the fitted
#: per-temperature optima of a PRBS campaign, the worst backward-Euler residual
#: came back orders of magnitude above the admissibility threshold of 1e-6 at
#: most temperatures. Most of the trajectories were not solutions of the
#: equations.
#:
#: THE CONSEQUENCE IS NOT CONFINED TO DERIVATIVES. An unconverged trajectory is
#: free to fit the data better than any solution can, and the optimiser finds
#: that: at one temperature the unconverged point's RSS was well BELOW the
#: converged one at the same constants, while at another the converged point
#: was better, so the reported optimum was not even the best available. It also
#: explains why the AD-vs-FD audit kept disagreeing -- there is no correct
#: derivative of a trajectory that is not a root, so the IFT tangent linearises
#: a non-solution while finite differences probe a kink. Where the trajectory
#: converged natively the audit returns `ad-verified` with no arbitration at all.
#:
#: 20+20 converges to machine precision at every temperature and is STABLE at
#: 60+60 (the trajectories are identical), so it is a converged answer rather
#: than a bigger number.
NEWTON_BUDGETS = {
    "backward-euler-damped-6x6": (6, 6),
    "backward-euler-damped-20x20": (20, 20),
}

#: The higher-order gradientless solvers (2026-09-29). Each is a different
#: computation under its own hashed name.
#:
#: `sdirk2-damped-20x40`: Alexander's two-stage SDIRK (L-stable, stiffly
#: accurate, second order), each stage the backward-Euler step's own Newton
#: solve, so every algebraic path (lumped, quasi-steady, equilibrated) carries
#: over. Against an error-controlled reference on measured PRBS forcing it is
#: off by a small fraction of the residual sigma at the data grid where backward
#: Euler is off by about one sigma. The budget is 20 projected + 40 polish
#: iterations, not backward Euler's 20 + 20: the second stage starts from an
#: EXTRAPOLATED point, and at a reduced model's refit endpoint 20 + 20 left a
#: stage orders of magnitude short of the certificate that 20 + 30 and above
#: reach (2026-09-29). A step whose stages still miss the
#: admissibility certificate, or leave the simplex, is retaken by backward Euler
#: (`_scan_sdirk2`), so this solver never certifies worse than backward Euler.
#:
#: `kvaerno3-diffrax-rtol1e-3`: diffrax's Kvaerno3 (L-stable ESDIRK with an
#: embedded error estimate) under a PID controller at rtol 1e-3, forward-mode
#: derivatives. SDIRK2's accuracy at backward Euler's residual cost, with a
#: faster Jacobian. Mass-action (and Briggs-Haldane) mechanisms only: diffrax solves
#: ODEs, and an equilibrated extent or a scaled coverage is an algebraic unknown.
SDIRK2_SOLVER = "sdirk2-damped-20x40"

#: `sdirk2-gated-20x40` (2026-10-17): the SAME scheme, caps and retake rule
#: as `sdirk2-damped-20x40`, with each Newton phase stopped once it has
#: converged instead of always running to its cap: the projected phase exits at
#: max|f| <= GATED_PROJECTED_TOL, the polish at max|f| <= GATED_POLISH_TOL, and
#: either still stops at 20 / 40. Tangents are unchanged (`custom_root`'s IFT at
#: the returned root). Measured on a joint multi-temperature TST problem at its
#: optimum: the residual, the Jacobian and the whole joint fit each several
#: times faster, with the residual within rounding of the capped solve at a
#: fixed point. Stopping earlier moves the last
#: digits of the root, so this is a different computation under its own hashed
#: name, and the two tolerances are constants of that name, never
#: knobs. A FIXED smaller budget is not the same thing: at 10x10 SDIRK2's stage
#: gate retook different steps by backward Euler and the trace moved visibly.
SDIRK2_GATED_SOLVER = "sdirk2-gated-20x40"
GATED_PROJECTED_TOL = 1e-10
GATED_POLISH_TOL = 1e-14
#: solver name -> (projected-phase exit, polish exit); absent = run to the caps
GATED_TOLERANCES = {SDIRK2_GATED_SOLVER: (GATED_PROJECTED_TOL, GATED_POLISH_TOL)}
SDIRK2_SOLVERS = (SDIRK2_SOLVER, SDIRK2_GATED_SOLVER)
KVAERNO3_SOLVER = "kvaerno3-diffrax-rtol1e-3"
KVAERNO3_RTOL = 1e-3
SDIRK2_GAMMA = 1.0 - 1.0 / np.sqrt(2.0)
#: How far outside the simplex an SDIRK2 step may land before it is retaken by
#: backward Euler: rounding, not chemistry.
SDIRK2_SIMPLEX_TOL = 1e-9
MARCHING_SOLVERS = tuple(NEWTON_BUDGETS) + (SDIRK2_SOLVER, SDIRK2_GATED_SOLVER, KVAERNO3_SOLVER)


def _budget(solver):
    if solver in NEWTON_BUDGETS:
        return NEWTON_BUDGETS[solver]
    if solver in SDIRK2_SOLVERS:
        return (20, 40)
    raise ValueError(f"unknown gradientless solver {solver!r}; expected one of {list(MARCHING_SOLVERS)}")


def _gate(solver):
    """The solver's (projected, polish) exit tolerances, or None: run to the caps."""
    return GATED_TOLERANCES.get(solver)


def _phase(body, x, n, f, tol):
    """One Newton phase: `body` applied `n` times, or -- under a gate -- while
    max|f(x)| > `tol`, at most `n` times.

    Without a gate this is exactly the `lax.scan` every step used before
    2026-10-17, so a capped solver's program (and its goldens) does not move.
    A NaN residual fails `> tol` and ends a gated phase at once: a non-finite
    iterate never recovers under either phase, and the certificate reports it.
    """
    if tol is None:
        x, _ = jax.lax.scan(lambda x, _: (body(x), None), x, None, length=n)
        return x

    def cond(carry):
        x, i = carry
        return (i < n) & (jnp.max(jnp.abs(f(x))) > tol)

    x, _ = jax.lax.while_loop(cond, lambda c: (body(c[0]), c[1] + 1), (x, 0))
    return x


def _scan_sdirk2(call, state0, aux0, y, k, dt, inside_simplex=None):
    """March a stage solver `call(state, aux, y, k, c) -> (state, aux, res)` --
    the root of x - state - c f(x) -- as Alexander's SDIRK2.

    Stage 1 solves at t + gamma h; stage 2 starts from
    a2 = y_n + ((1 - gamma)/gamma)(Y1 - y_n), which is y_n + (1 - gamma) h f(Y1)
    written through the stage identity so the stiff rate is never evaluated
    explicitly (TR-BDF2's trapezoid stage does evaluate it, from the old state,
    and on a non-equilibrated surface that sent its stage to an unphysical root,
    many residual sigma away). The FIRST step is a backward-Euler step: from a clean
    surface stage 2's starting point extrapolates outside the simplex. The forcing
    at t + gamma h is the linear interpolant of the grid samples.

    A step whose result leaves the simplex, or whose stages miss the
    admissibility certificate, is retaken as a backward-Euler step (order
    reduction where the second-order step fails): the second stage starts from
    an extrapolated point and is the harder solve, so without the retake this
    scheme could certify WORSE than backward Euler on the same trajectory. No implicit Runge-Kutta method above
    first order preserves positivity at every step size (Bolley & Crouzeix 1978),
    and SDIRK2 does not: on an instantaneous square-wave front at saturating
    constants its second stage converged to a root with theta_O = -0.007 and
    theta_CO2* = -0.015 (2026-09-29), a solution of the scheme and not of the
    chemistry. On a measured PRBS feed at a fitted optimum no step left the
    simplex, so the fallback costs nothing where the data lives.

    ``inside_simplex(state)`` replaces the one-simplex test for a mechanism with
    several site types (`_multisite_projection`); None keeps the program as it
    was."""
    g = SDIRK2_GAMMA
    extra = (1.0 - g) / g

    def body(carry, pair):
        state, aux, worst, first = carry
        y0, y1 = pair

        def be(_):
            return call(state, aux, y1, k, dt)

        def two(_):
            s1, a1, r1 = call(state, aux, y0 + g * (y1 - y0), k, g * dt)
            s2, a2, r2 = call(state + extra * (s1 - state), a1, y1, k, g * dt)
            res = jnp.maximum(r1, r2)
            if inside_simplex is None:
                inside = (jnp.min(s2) >= -SDIRK2_SIMPLEX_TOL) & (1.0 - jnp.sum(s2) >= -SDIRK2_SIMPLEX_TOL)
            else:
                inside = inside_simplex(s2)
            good = inside & (res <= NEWTON_ADMISSIBLE)
            return jax.lax.cond(good, lambda _: (s2, a2, res), be, None)

        nxt, naux, res = jax.lax.cond(first, be, two, None)
        return (nxt, naux, jnp.maximum(worst, res), False), (nxt, naux)

    (_, _, worst, _), (states, auxes) = jax.lax.scan(
        body, (state0, aux0, 0.0, True), (y[:-1], y[1:]))
    return states, auxes, worst

#: The AXIAL bed's budget, pinned to what its own solver name denotes.
#:
#: `axial.py` calls `_make_step` for its node-local surface solve, and until
#: 2026-09-04 it passed no budget and inherited these module globals. Raising
#: the gradientless default therefore SILENTLY CHANGED THE AXIAL SOLVER while
#: its declared name -- `backward-euler-damped`, hashed into every axial
#: artifact id -- stayed the same: one name, two computations, which is the
#: worst failure available here (a stale artifact under an id that looks
#: correct). A golden-trajectory test caught it on the trajectory hash.
#:
#: READ THIS NARROWLY. It exists to preserve the IDENTITY of the hashed solver
#: name `backward-euler-damped` -- to keep it meaning what it has always meant --
#: and NOT to assert that 6+6 converges on the bed.
#:
#: An earlier version of this comment claimed the latter, on the evidence of the
#: golden fixtures' certificates (at machine precision). That is one fixture at
#: the reference model's constants and it does not generalise: an estimability
#: sweep on the bed found fitted constants where not one full fit solves the
#: equations, with certificates many orders above the threshold, and refining
#: the grid does not rescue them (the certificate is neither falling nor
#: monotone in the step while the objective barely moves). So the bed has a
#: non-solution attractor that a Newton budget cannot reach; that is what
#: `kvaerno5-diffrax` is for, and it is a different defect from the gradientless
#: step's, where 6+6 -> 20+20 took the residual to machine precision and held
#: it at 60+60.
#:
#: Whether the bed should keep 6+6 is that campaign's question. What this
#: constant guarantees is only that answering it is a deliberate act with a new
#: solver name, rather than a side effect of editing the gradientless default.
#: The two paths integrate different systems and are entitled to different
#: budgets; what they are not entitled to is sharing a mutable global.
AXIAL_NEWTON_BUDGET = (6, 6)

#: The converged backward-Euler budget. The 6x6 value is RETAINED and named so
#: every artifact minted before 2026-09-04 stays reproducible -- that is what a
#: solver id is for, and deleting it would strand them.
BACKWARD_EULER_SOLVER = "backward-euler-damped-20x20"

#: The default is SDIRK2 since 2026-09-29 (accuracy had been a repeated
#: footgun). Backward Euler is first order, and on a measured PRBS feed its
#: error at the switching fronts is close to one residual sigma -- a model-form
#: error of the integrator's making that the fit absorbs into the constants;
#: SDIRK2 at the same grid is an order of magnitude closer for twice the cost.
#: Kvaerno3 is as accurate and faster per Jacobian, but its adaptive step
#: selection makes the objective non-smooth at its tolerance: on an end-to-end
#: fit the derivative guards refused most columns and optimality stalled early,
#: where SDIRK2 kept every column. So it stays a named alternative.
DEFAULT_SOLVER = SDIRK2_SOLVER

#: The worst backward-Euler residual a trajectory may carry and still be read as
#: a solution. Matches the threshold the axial chain already gates on.
NEWTON_ADMISSIBLE = 1e-6

N_PROJECTED, N_POLISH = NEWTON_BUDGETS[BACKWARD_EULER_SOLVER]

#: Smooth trust limiter for the polish phase, in coverage units. The simplex
#: has diameter ~1, so no honest terminal update exceeds this; the limiter is
#: smooth in x and tends to 1 as the step shrinks, so quadratic convergence
#: survives while a near-singular Jacobian's 1e6-sized step cannot eject the
#: iterate from the basin the projected phase found.
TRUST_RADIUS = 0.5


def _make_step(dtheta_dt, budget=None, gate=None, project=None):
    """Close a single backward-Euler step over a mechanism's right-hand side.

    ``budget`` is the ``(projected, polish)`` iteration pair from
    `NEWTON_BUDGETS`; it is part of the solver's identity, never a tuning knob.

    Returns a step function ``(theta, y1, k, dt) -> (theta_next, resnorm)``
    where ``resnorm`` is the max-abs backward-Euler residual at the returned
    point -- the convergence certificate, carried out of every scan so an
    unconverged solve is visible instead of silent.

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

    **The returned point is a ROOT, not a projected iterate.** The old step
    clipped every Newton iterate into the simplex and stopped after four, which
    made the returned point a projected, unconverged fixed point rather than a
    root of the residual -- while `custom_root`'s tangent is the exact-root IFT.
    Tangents of a point the primal never visits: the 2026-08-29 audit measured
    the consequence at a saturated optimum (soft Jacobian columns 270-660%
    wrong, the primal micro-discontinuous with FD growing like 1/h). The cure
    keeps the projection's one virtue -- globalisation into the physical basin --
    as phase one, then abandons it for a damped, unprojected polish that
    actually converges. The polish is safe outside the simplex because the site
    exponents are integers (asserted in `compile_rhs`), so the residual is
    polynomial in theta: smooth and finite for the small excursions a damped
    terminal iterate can make. The converged root is path-independent, which is
    also what removes the old primal's micro-discontinuities: LU pivot branches
    and projection kinks only ever moved the warm start within the basin.

    ``project`` replaces `_project` for a mechanism with several site types
    (each type its own simplex, `_multisite_projection`); None is `_project`.
    """

    n_projected, n_polish = budget or (N_PROJECTED, N_POLISH)
    gate_projected, gate_polish = gate or (None, None)
    _project_here = _project if project is None else project

    def _step(theta, y1, k, dt):
        guess = _project_here(theta + dt * dtheta_dt(theta, y1, k))

        def residual(x):
            return x - theta - dt * dtheta_dt(x, y1, k)

        def solve(f, x0):
            jac = jax.jacfwd(f)

            def projected(x, _):
                return _project_here(x - jnp.linalg.solve(jac(x), f(x))), None

            def polish(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                damp = TRUST_RADIUS / (TRUST_RADIUS + jnp.linalg.norm(step))
                return x - damp * step, None

            x = _phase(lambda v: projected(v, None)[0], x0, n_projected, f, gate_projected)
            x = _phase(lambda v: polish(v, None)[0], x, n_polish, f, gate_polish)
            return x

        def tangent_solve(g, y):
            # g is the linearisation of the residual at the solution; solving it
            # IS the implicit-function-theorem derivative of the step.
            return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(y)), y)

        # DERIVATIVES GO THROUGH THE IMPLICIT FUNCTION THEOREM, NOT THE UNROLL.
        # The tangent is computed by solving the linearised residual AT the
        # solution rather than by differentiating through the unrolled
        # iterations. That distinction is load-bearing at a stiff corner: the
        # unrolled tangent recursion has its own stability boundary, separate
        # from backward Euler's, and past it the sensitivities grow a few tenths
        # of a percent per step -- invisible in any trajectory, e^300 over a
        # fitting window. Measured at a fitted optimum with one constant on its
        # upper bound: unrolled-AD Jacobian columns overflowed by over a hundred
        # decades while central finite differences of the same prediction were
        # small. The IFT tangent
        # inherits the primal's L-stability instead, because it is propagated by
        # the same (I - dt J)^{-1} that damps the state. The IFT is only honest
        # if the primal actually IS a root -- which is what the convergence of
        # this solve, certified by `resnorm`, now guarantees.
        x = jax.lax.custom_root(residual, guess, solve, tangent_solve)
        resnorm = jax.lax.stop_gradient(jnp.max(jnp.abs(residual(x))))
        return x, resnorm

    return _step


def _project(theta):
    """Clip coverages to [0, 1] and keep their sum below one site's worth.

    Applied to the initial guess and to the GLOBALISATION iterates only --
    never to the polish phase, whose converged, unprojected root is what the
    IFT tangent linearises. See `_make_step`.
    """
    theta = jnp.clip(theta, 0.0, 1.0)
    total = jnp.sum(theta)
    return jnp.where(total > 1.0, theta / total, theta)


#: The vacancy the DAE solve keeps while it globalises: the start and every
#: projected iterate are scaled onto ``sum theta <= 1 - margin`` rather than
#: onto the simplex edge. Measured 2026-09-29 on the reversible-full spec with
#: S2 and S3 equilibrated from a clean surface at k1 = 10^6.6: a start that
#: `_project` rescales onto theta_v = 0 EXACTLY sits on an edge where the S3
#: row (K3 theta_O2* theta_v - theta_O^2) has no derivative in any unknown --
#: every factor of both sides is zero -- so the first Newton Jacobian is
#: singular and the trajectory is NaN from step 1 at every K3 tried (1e-12.6
#: to 1e2). One part in a thousand of vacancy is enough for Newton; the polish
#: phase is unprojected and the root it converges to is the same, so this
#: changes where a solve GOES and never what it means. Mass-action steps keep
#: `_project`, bit for bit.
DAE_VACANCY_MARGIN = 1e-3


def _project_dae(theta):
    """`_project` with a positive vacancy: the DAE solve's globalisation."""
    theta = jnp.clip(theta, 0.0, 1.0)
    total = jnp.sum(theta)
    cap = 1.0 - DAE_VACANCY_MARGIN
    return jnp.where(total > cap, theta * (cap / total), theta)


def _project_augmented(x, n_ads):
    """`_project_dae` on the coverage rows; the extents are left where Newton put them.

    The residual is LINEAR in the extents (they enter as ``-S_eq @ xi`` and
    nowhere else), so the coverages of a Newton iterate never depend on the
    extents it started from: bounding them protects nothing. Until 2026-11-11
    they were clipped to one monolayer here, on the reasoning that an extent
    is ``dt * rate`` and no honest value exceeds one site's worth. That is
    false for a cycle: an equilibrated adsorption feeding a fast reaction
    turns the surface over many times in one step. Measured on a three-step
    Langmuir-Hinshelwood CO oxidation with CO adsorption equilibrated and an
    extent of tens of monolayers per step: every projected iterate was pinned
    at one, the polish phase's trust radius could not cover the rest within
    its budget, and the step returned the right coverages with the wrong
    multiplier and a certificate of order 100. A box on an extent must never
    bind on a physical rate. Globalisation only, exactly as `_project`.
    """
    return jnp.concatenate([_project_dae(x[:n_ads]), x[n_ads:]])


def _make_dae_step(rhs_kin, S_eq, constraint, n_ads, budget=None, gate=None):
    """One backward-Euler step of the index-1 DAE. Same Newton, more unknowns.

    Unknowns are ``x = [theta_next, xi]`` with ``xi_e = dt * r_e`` the EXTENT of
    each equilibrated step over the step, in coverage units like every other
    unknown (and unbounded: see `_project_augmented`). Rows are the coverage
    balance -- every species keeps its row, with the equilibrated steps'
    contribution ``S_eq @ xi`` -- and one constraint row per equilibrated step.
    The system is square, so `custom_root` and its implicit-function-theorem
    tangent are used unchanged; the tangent solve is on the augmented Jacobian.

    **The solve starts from the previous solution** -- the coverages the step
    starts from and the extents of the step before -- and NOT from an explicit
    Euler step through the kinetic steps, which is what the mass-action step
    uses and what this one used until 2026-11-11. Beside an equilibrated step
    an explicit step is not a prediction, and the Newton solve it started
    converged, with a clean certificate, to roots that are not the parent's
    limit. Two measured cases on a three-step Langmuir-Hinshelwood CO
    oxidation (CO adsorption, dissociative O2 adsorption, surface reaction):

    * CO adsorption equilibrated, from a clean surface. The explicit step put
      most of a monolayer of O* on a surface that the equilibrated CO* should
      already have covered; Newton then converged to a root just OUTSIDE the
      simplex (theta_CO* and the vacancy slightly negative, theta_O* slightly
      above one) and the trajectory stayed on the oxygen-covered surface, rate
      zero, where the six-constant parent at the same constants sits on the
      CO-covered reactive branch.
    * The surface reaction equilibrated (K theta_CO* theta_O* = y theta_v^2, a
      constraint with two branches), CO adsorption kinetic and fast. At a
      falling CO front the explicit step through the fast adsorption emptied
      the surface of CO*, and the solve crossed to the other branch in one
      step, again through a root with a negative vacancy.

    The previous solution is on the branch the trajectory is on, which is the
    whole of what a start has to be: the residual and the budget are unchanged,
    so a solve that reached the parent's limit before reaches the same root,
    and this changes where a solve STARTS and never what it means. From a
    clean surface the start is the clean surface, where `compile_dae_rhs` has
    already required the augmented Jacobian to be nonsingular. A clean surface
    is not on the equilibrium manifold; backward Euler's first step resolves
    that (it is L-stable, the algebraic variable jumps), and the certificate
    says whether it converged.

    Returns ``(theta_next, xi_next, resnorm)``.
    """
    n_projected, n_polish = budget or (N_PROJECTED, N_POLISH)
    gate_projected, gate_polish = gate or (None, None)

    def _step(theta, xi, y1, k, dt):
        guess = jnp.concatenate([_project_dae(theta), xi])

        def residual(x):
            th, ext = x[:n_ads], x[n_ads:]
            balance = th - theta - dt * rhs_kin(th, y1, k) - S_eq @ ext
            return jnp.concatenate([balance, constraint(th, y1, k)])

        def solve(f, x0):
            jac = jax.jacfwd(f)

            def projected(x, _):
                return _project_augmented(x - jnp.linalg.solve(jac(x), f(x)), n_ads), None

            def polish(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                damp = TRUST_RADIUS / (TRUST_RADIUS + jnp.linalg.norm(step))
                return x - damp * step, None

            x = _phase(lambda v: projected(v, None)[0], x0, n_projected, f, gate_projected)
            x = _phase(lambda v: polish(v, None)[0], x, n_polish, f, gate_polish)
            return x

        def tangent_solve(g, y):
            return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(y)), y)

        x = jax.lax.custom_root(residual, guess, solve, tangent_solve)
        resnorm = jax.lax.stop_gradient(jnp.max(jnp.abs(residual(x))))
        return x[:n_ads], x[n_ads:], resnorm

    return _step


#: Compiled integrators, keyed by the mechanism's DOCUMENT (canonical JSON) and the
#: solver name. Every fitter, reduction rung and design candidate used to compile its
#: own copy of the same program for the same mechanism -- a fresh trace and XLA
#: compile each time. The compiled functions are pure in their arguments, and the
#: document is everything the structure is built from, so a hit returns exactly the
#: program a miss would build. Bounded: least recently used entries are dropped.
_INTEGRATOR_CACHE: "dict[tuple[str, str], tuple]" = {}
_INTEGRATOR_CACHE_SIZE = 32


def _integrator_key(mech, solver) -> tuple[str, str]:
    import json

    return json.dumps(mech.document, sort_keys=True, default=str), str(solver)


def compile_integrator(mech, solver=DEFAULT_SOLVER):
    """``(integrate, production)`` for one mechanism and solver, compiled once.

    See `_compile_integrator` for what they compute; this caches it per
    (mechanism document, solver) so callers that build the same integrator many
    times share one compiled program.
    """
    key = _integrator_key(mech, solver)
    hit = _INTEGRATOR_CACHE.pop(key, None)
    if hit is None:
        hit = _compile_integrator(mech, solver)
    _INTEGRATOR_CACHE[key] = hit                    # most recently used last
    while len(_INTEGRATOR_CACHE) > _INTEGRATOR_CACHE_SIZE:
        _INTEGRATOR_CACHE.pop(next(iter(_INTEGRATOR_CACHE)))
    return hit


def _compile_integrator(mech, solver=DEFAULT_SOLVER):
    """Compile ``(integrate, production)`` for one mechanism.

    `integrate(k, y, dt, theta0)` returns ``(trajectory, newton_residual_max)``;
    `y` is (n_grid, n_gas) measured mole fractions -- the catalyst is taken to
    see the outlet composition, a differential reactor. The second element is
    the worst backward-Euler residual over the whole trajectory: the
    convergence certificate for every implicit solve, surfaced so an
    unconverged step degrades loudly instead of silently.

    `production(k, y, dt, theta0, species)` returns the net per-site production
    rate of one gas species, summed over every step that releases or consumes it.
    Derived from the mechanism rather than hard-coded to one step, so a mechanism
    with two CO2-producing routes is handled without touching this file.
    With ``with_certificate=True`` it returns ``(trace, newton_residual_max)``
    from the SAME integration: a fitter that gates every trial point on the
    certificate used to integrate each trajectory twice, once for the trace and
    once for the certificate -- half the cost of every joint residual (measured
    2026-10-16). The default keeps the program
    that every golden was recorded on, unchanged.

    A mechanism with quasi-equilibrated steps takes the DAE path
    (`compile_dae_rhs`, `_make_dae_step`) under the SAME solver name: the
    Newton budget is what the name denotes, and the algebraic rows are a
    property of the mechanism, hashed through its specification. For a
    mechanism without such steps this function is what it was, bit for bit.
    """
    if solver == KVAERNO3_SOLVER:
        return _compile_kvaerno3_integrator(mech)
    if mech.quasi_steady:
        return _compile_quasi_steady_integrator(mech, solver)
    lumped = any(s["rate_sites"] < 0 for s in mech.steps)
    if mech.equilibrated_steps and lumped:
        raise ValueError(
            f"{mech.spec_id} carries both an equilibrated step and a lumped step; the "
            "cleared-denominator DAE that combines them is a named follow-up. Lump "
            "after the last equilibration, or equilibrate before the lump.")
    if mech.equilibrated_steps:
        return _compile_dae_integrator(mech, solver)
    if lumped:
        dtheta_dt, rates, dtheta_dt_at = compile_rational_rhs(mech)
        step_fn = _make_rational_step(dtheta_dt, dtheta_dt_at, len(mech.adsorbates),
                                      _budget(solver), _gate(solver))
    elif mech.multisite is not None:
        # Several site types: the same Newton, each type its own simplex.
        dtheta_dt, rates = compile_rhs(mech)
        project, inside_simplex = _multisite_projection(mech)
        step_fn = _make_step(dtheta_dt, _budget(solver), _gate(solver), project)
    else:
        dtheta_dt, rates = compile_rhs(mech)
        step_fn = _make_step(dtheta_dt, _budget(solver), _gate(solver))
    if mech.multisite is None:
        inside_simplex = None
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    if solver in SDIRK2_SOLVERS:
        def call(state, aux, yv, k, c):
            nxt, res = step_fn(state, yv, k, c)
            return nxt, aux, res

        @jax.jit
        def integrate(k, y, dt, theta0):
            traj, _aux, worst = _scan_sdirk2(call, theta0, jnp.zeros(0), y, k, dt,
                                             inside_simplex)
            return jnp.vstack([theta0[None, :], traj]), worst
    else:
        @jax.jit
        def integrate(k, y, dt, theta0):
            def body(carry, y1):
                theta, worst = carry
                nxt, res = step_fn(theta, y1, k, dt)
                return (nxt, jnp.maximum(worst, res)), nxt

            (_, worst), traj = jax.lax.scan(body, (theta0, 0.0), y[1:])
            return jnp.vstack([theta0[None, :], traj]), worst

    # ONE compiled program per observed species. Until 2026-09-29 this built a
    # fresh `jax.jit` on every call, so every residual evaluation re-traced and
    # re-compiled the whole integration: 137 XLA compiles and 17.5 of 46 s of a
    # short per-temperature fit (profiled). Same computation, compiled once.
    _compiled = {}

    def production(k, y, dt, theta0, species, with_certificate=False):
        key = (species, bool(with_certificate))
        if key in _compiled:
            return _compiled[key](k, y, dt, theta0)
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
        # NUMPY, never jnp: this runs on the FIRST call for a key, and if that
        # call is inside a trace (a fitter's jacfwd under jit), a jnp array made
        # here is a tracer that the cached program then closes over -- every later
        # transform of it raises UnexpectedTracerError (found 2026-10-17, when the
        # joint fitter's first plain call moved inside its Jacobian).
        coeff = np.asarray(coeffs, dtype=float)

        @jax.jit
        def _run(k, y, dt, theta0):
            traj, worst = integrate(k, y, dt, theta0)

            def at(theta, y1):
                return rates(theta, y1, k)

            r = jax.vmap(at)(traj, y)
            return (r @ coeff, worst) if with_certificate else r @ coeff

        _compiled[key] = _run
        return _run(k, y, dt, theta0)

    return integrate, production


def _production_coefficients(mech, species):
    """Net stoichiometric coefficient of one gas species in each step."""
    if species not in mech.gas:
        raise ValueError(f"{species!r} is not a gas species of this mechanism "
                         f"{list(mech.gas)}")
    coeffs = []
    for step in mech.steps:
        c = 0
        if step["gas_product"] == species:
            c += 1
        if step["gas_reactant"] == species:
            c -= 1
        coeffs.append(float(c))
    return np.asarray(coeffs, dtype=float)       # numpy: see the plain path's `coeff`


def _compile_dae_integrator(mech, solver):
    """`compile_integrator` for a mechanism with equilibrated steps.

    Same returned API. `integrate` carries the extents through the scan and
    drops them; `production` keeps them, because for an equilibrated step the
    multiplier IS the rate -- there is no rate law to evaluate on the
    trajectory afterwards. Rates are assembled in specification order so
    `production`'s stoichiometric sum is the same sum as on the plain path.

    Row 0 of the extents is zero by convention: no step has been taken, and on
    a surface that is off the manifold the instantaneous rate of a fast step is
    not defined. A fit never reads the first sample of a run for that reason.
    """
    rhs_kin, rates_kin, S_eq, constraint = compile_dae_rhs(mech)
    n_ads = len(mech.adsorbates)
    n_eq = len(mech.equilibrated_steps)
    step_fn = _make_dae_step(rhs_kin, S_eq, constraint, n_ads, _budget(solver), _gate(solver))
    kinetic_positions = [i for i in range(len(mech.steps)) if i not in mech.equilibrated_steps]
    order = np.argsort(list(kinetic_positions) + list(mech.equilibrated_steps))
    sdirk = solver in SDIRK2_SOLVERS

    @jax.jit
    def integrate_full(k, y, dt, theta0):
        """(trajectory, equilibrated RATES, certificate). Backward Euler's extent
        over a step is dt times the rate; an SDIRK2 stage's is c times the rate at
        the stage, with c = dt on the first (backward-Euler) step and gamma dt
        after, so the stage solve is wrapped to carry the RATE -- the scheme is
        stiffly accurate, so the last stage's rate is the rate at the new point."""
        if sdirk:
            def call(state, rate, yv, k, c):
                nxt, nxi, res = step_fn(state, rate * c, yv, k, c)
                return nxt, nxi / c, res

            traj, r_eq, worst = _scan_sdirk2(call, theta0, jnp.zeros(n_eq), y, k, dt)
        else:
            def body(carry, y1):
                theta, xi, worst = carry
                nxt, nxi, res = step_fn(theta, xi, y1, k, dt)
                return (nxt, nxi, jnp.maximum(worst, res)), (nxt, nxi)

            (_, _, worst), (traj, extents) = jax.lax.scan(
                body, (theta0, jnp.zeros(n_eq), 0.0), y[1:])
            r_eq = extents / dt
        traj = jnp.vstack([theta0[None, :], traj])
        r_eq = jnp.vstack([jnp.zeros((1, n_eq)), r_eq])
        return traj, r_eq, worst

    @jax.jit
    def integrate(k, y, dt, theta0):
        traj, _extents, worst = integrate_full(k, y, dt, theta0)
        return traj, worst

    # ONE compiled program per observed species. Until 2026-09-29 this built a
    # fresh `jax.jit` on every call, so every residual evaluation re-traced and
    # re-compiled the whole integration: 137 XLA compiles and 17.5 of 46 s of a
    # short per-temperature fit (profiled). Same computation, compiled once.
    _compiled = {}

    def production(k, y, dt, theta0, species, with_certificate=False):
        key = (species, bool(with_certificate))
        if key in _compiled:
            return _compiled[key](k, y, dt, theta0)
        coeff = _production_coefficients(mech, species)

        @jax.jit
        def _run(k, y, dt, theta0):
            traj, r_eq, worst = integrate_full(k, y, dt, theta0)

            def at(theta, y1):
                return rates_kin(theta, y1, k)

            r_kin = jax.vmap(at)(traj, y)
            r_all = jnp.concatenate([r_kin, r_eq], axis=1)[:, order]
            return (r_all @ coeff, worst) if with_certificate else r_all @ coeff

        _compiled[key] = _run
        return _run(k, y, dt, theta0)

    return integrate, production


# ------------------------------------------------ quasi-steady species

#: The clip of ln w in the globalisation phase. A scaled coverage is measured
#: in the units of its reference term, so its magnitude is set by that
#: constant, not by the physics: with a derived reverse of 1e-13 as the unit
#: (CO2* on a joint fit, 2026-09-29) w sits near e^-40, and the vacancy's floor
#: of -34.5 clipped the solve off its root on the first step (certificate
#: 1e-2). The range only stops a projected iterate from overflowing exp.
LOG_SCALED_FLOOR = -230.0
LOG_SCALED_CEIL = 230.0

#: The largest move of any log unknown (ln w, ln theta_v) in one GLOBALISING
#: Newton iteration. Where w is small its rows are flat in ln w, and an
#: unlimited step sent ln w from 0 to 208 on the first step of a joint CO2*
#: child (2026-09-29), after which every rate was 1e89. Three e-folds per
#: iteration is a trust region in log coordinates; the unprojected polish phase
#: is untouched, so it changes where a solve goes, never what it converges to.
LOG_STEP_LIMIT = 3.0

#: Newton iterations on the algebraic rows alone (coverages held at the
#: predictor) that seed ln w before the full solve. In w, not ln w: for a row
#: linear in w (every vacancy-limit row with single-site adsorption) one
#: iteration is exact, where Newton in ln w walks one e-fold per iteration.
N_QSS_GUESS = 12


def compile_quasi_steady_rhs(mech):
    """Rates for a mechanism with quasi-steady species (`mechanism.quasi_steady`).

    In the limit a species X has coverage zero and a SCALED coverage w_X is an
    unknown: each rate term carrying theta_X^p reads w_X^p instead, with its
    constant already divided by the reference's (the specification carries k /
    k_ref^p), and the reference term reads its constant as 1. For the vacancy
    the remaining coverages sum to one exactly -- the saturated surface -- and
    no term reads 1 - sum(theta); for an adsorbate X the vacancy is the
    remainder of the others, since theta_X is zero.

    Returns ``(rates, dtheta_full, states, q_rows, q_vac)``: ``rates(theta_s, w,
    y, k)`` per step in specification order; ``dtheta_full`` the stoichiometric
    sum over EVERY adsorbate (the quasi-steady ones' entries are their
    algebraic balances); ``states`` the indices of the adsorbates that remain
    states; ``q_rows`` maps a quasi-steady adsorbate's index to its position in
    w; ``q_vac`` the vacancy's position in w, or None.
    """
    if not mech.quasi_steady:
        raise ValueError(f"{mech.spec_id} declares no quasi-steady species; use compile_rhs")
    from .mechanism import require_single_site

    require_single_site(mech, "compile_quasi_steady_rhs")
    if mech.equilibrated_steps:
        raise ValueError(f"{mech.spec_id}: quasi-steady species beside equilibrated steps are "
                         "a named follow-up")
    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    q_rows = {q["index"]: j for j, q in enumerate(mech.quasi_steady) if q["index"] is not None}
    q_vac = next((j for j, q in enumerate(mech.quasi_steady) if q["index"] is None), None)
    states = [a for a in range(n_ads) if a not in q_rows]
    position = {a: j for j, a in enumerate(states)}
    for step in mech.steps:
        for e in (step["sites_left"], step["sites_right"], step["rate_sites"],
                  *step["reactants"].values(), *step["products"].values()):
            if float(e) != int(e):
                raise ValueError(f"step {step['name']!r} carries a non-integer exponent {e!r}")

    def term(step, direction, theta_s, w, y, k, theta_v=None):
        if direction == "forward":
            value = 1.0 if step["forward_unit"] else k[step["forward_index"]]
            species, sites, gas = step["reactants"], step["rate_sites"], step["gas_reactant"]
        else:
            value = 1.0 if step["reverse_unit"] else k[step["reverse_index"]]
            species, sites, gas = step["products"], step["sites_right"], step["gas_product"]
        for idx, stoich in species.items():
            if idx in q_rows:
                value = value * w[q_rows[idx]] ** stoich
            else:
                value = value * theta_s[position[idx]] ** stoich
        if sites:
            if q_vac is not None:
                value = value * w[q_vac] ** sites
            else:
                vac = (1.0 - jnp.sum(theta_s)) if theta_v is None else theta_v
                value = value * vac ** sites
        if gas is not None:
            value = value * y[gas_index[gas]]
        return value

    def rates(theta_s, w, y, k, theta_v=None):
        require_slot_count(k, mech.n_slots, "the quasi-steady rate body")
        out = []
        for step in mech.steps:
            net = term(step, "forward", theta_s, w, y, k, theta_v)
            if step["reversible"]:
                net = net - term(step, "reverse", theta_s, w, y, k, theta_v)
            out.append(net)
        return jnp.stack(out)

    def dtheta_full(theta_s, w, y, k, theta_v=None):
        r = rates(theta_s, w, y, k, theta_v)
        d = jnp.zeros(n_ads)
        for j, step in enumerate(mech.steps):
            for idx, stoich in step["reactants"].items():
                d = d.at[idx].add(-stoich * r[j])
            for idx, stoich in step["products"].items():
                d = d.at[idx].add(stoich * r[j])
        return d

    return rates, dtheta_full, states, q_rows, q_vac


def _make_quasi_steady_step(parts, n_q, budget=None, gate=None):
    """One backward-Euler step with the quasi-steady species' ln w as unknowns.

    Unknowns ``x = [theta_s, z]``, z = ln w (positive by construction, the
    log-variable rule for a quantity that must stay positive). Rows: the
    backward-Euler balance of every remaining adsorbate; for each quasi-steady
    ADSORBATE its balance times dt (an extent, so the certificate reads in
    coverage units); for the vacancy the site balance sum(theta_s) - 1. These
    are exactly the parent's backward-Euler equations in the limit: the
    parent's balance of X reads theta_X' - theta_X - dt f_X = 0 with both
    coverages O(1/lambda), which leaves dt f_X(w) = 0, and its site balance
    loses the vacancy. So the child is the limit of the parent's DISCRETE
    step, not only of its ODE -- which is what the limit tests measure.

    Where the vacancy is NOT quasi-steady it is carried too, as one more
    unknown z_v = ln theta_v with the site balance exp(z_v) + sum theta_s = 1
    as a row (`_make_rational_step`'s trick). Measured 2026-09-29: vanishing O*
    on a reduced fit at its refit point (an adsorption constant at its cap, a
    nearly saturated surface) with the vacancy as a remainder gave a certificate
    that overflowed -- every O* producer carries theta_v, and a tiny remainder
    is where Newton on the coverages cannot resolve it. In log it is ordinary.

    A clean surface is not on the manifold when the vacancy is quasi-steady
    (the sum is zero, not one); backward Euler's first step fills it, the
    discrete image of the instantaneous initial layer, and the certificate says
    whether that solve converged.

    The returned z carries ln theta_v last when it is an unknown; the caller
    sizes its carry with `quasi_steady_carry`.
    """
    rates, dtheta_full, states, q_rows, q_vac = parts
    n_s = len(states)
    carry_vac = q_vac is None
    q_species = sorted(q_rows, key=lambda a: q_rows[a])
    n_projected, n_polish = budget or (N_PROJECTED, N_POLISH)
    gate_projected, gate_polish = gate or (None, None)
    idx = jnp.asarray(states)

    def algebraic(theta_s, theta_prev, w, theta_v, y1, k, dt):
        d = dtheta_full(theta_s, w, y1, k, theta_v)
        out = [None] * n_q
        for a in q_species:
            out[q_rows[a]] = dt * d[a]
        if q_vac is not None:
            # with the coverages held, the SUM of the balance rows under the
            # site balance: 1 - sum(theta_prev) - dt sum(f_s) = 0
            out[q_vac] = 1.0 - jnp.sum(theta_prev) - dt * jnp.sum(d[idx])
        return jnp.stack(out)

    def _step(theta_s, z, y1, k, dt):
        w_prev = jnp.exp(z[:n_q])
        v_prev = jnp.exp(z[n_q]) if carry_vac else None
        pred = theta_s + dt * dtheta_full(theta_s, w_prev, y1, k, v_prev)[idx]
        if q_vac is not None:
            pred = jnp.clip(pred, 0.0, 1.0)
            total = jnp.sum(pred)
            pred = jnp.where(total > 0.0, pred / jnp.where(total > 0.0, total, 1.0),
                             jnp.full(n_s, 1.0 / n_s))
            v_guess = None
        else:
            # the DAE's margin at the guess only; the solve carries ln theta_v
            pred = _project_dae(pred)
            v_guess = jnp.maximum(1.0 - jnp.sum(pred), jnp.exp(LOG_VACANCY_FLOOR))

        def seed(w, _):
            g = algebraic(pred, theta_s, w, v_guess, y1, k, dt)
            jac = jax.jacfwd(lambda v: algebraic(pred, theta_s, v, v_guess, y1, k, dt))(w)
            delta = jnp.linalg.solve(jac, g)
            nxt = jnp.clip(w - delta, 0.1 * w, 1e3 * w)
            return jnp.where(jnp.isfinite(nxt), nxt, w), None

        w_guess, _ = jax.lax.scan(seed, w_prev, None, length=N_QSS_GUESS)
        z_guess = jnp.log(jnp.maximum(w_guess, jnp.exp(LOG_SCALED_FLOOR)))
        parts_guess = [pred, z_guess]
        if carry_vac:
            parts_guess.append(jnp.log(v_guess)[None])
        guess = jnp.concatenate(parts_guess)

        def residual(x):
            th, zz = x[:n_s], x[n_s:n_s + n_q]
            w = jnp.exp(zz)
            theta_v = jnp.exp(x[n_s + n_q]) if carry_vac else None
            d = dtheta_full(th, w, y1, k, theta_v)
            balance = th - theta_s - dt * d[idx]
            rows = [None] * n_q
            for a in q_species:
                rows[q_rows[a]] = dt * d[a]
            if q_vac is not None:
                rows[q_vac] = jnp.sum(th) - 1.0
            out = [balance, jnp.stack(rows)]
            if carry_vac:
                out.append((theta_v + jnp.sum(th) - 1.0)[None])
            return jnp.concatenate(out)

        def project(x):
            parts = [_project(x[:n_s]), jnp.clip(x[n_s:n_s + n_q], LOG_SCALED_FLOOR, LOG_SCALED_CEIL)]
            if carry_vac:
                parts.append(jnp.clip(x[n_s + n_q:], LOG_VACANCY_FLOOR, 0.0))
            return jnp.concatenate(parts)

        def solve(f, x0):
            jac = jax.jacfwd(f)

            def projected(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                step = step.at[n_s:].set(jnp.clip(step[n_s:], -LOG_STEP_LIMIT, LOG_STEP_LIMIT))
                return project(x - step), None

            def polish(x, _):
                step = jnp.linalg.solve(jac(x), f(x))
                damp = TRUST_RADIUS / (TRUST_RADIUS + jnp.linalg.norm(step))
                return x - damp * step, None

            x = _phase(lambda v: projected(v, None)[0], x0, n_projected, f, gate_projected)
            x = _phase(lambda v: polish(v, None)[0], x, n_polish, f, gate_polish)
            return x

        def tangent_solve(g, yv):
            return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(yv)), yv)

        x = jax.lax.custom_root(residual, guess, solve, tangent_solve)
        resnorm = jax.lax.stop_gradient(jnp.max(jnp.abs(residual(x))))
        return x[:n_s], x[n_s:], resnorm

    return _step


def _compile_quasi_steady_integrator(mech, solver):
    """`compile_integrator` for a mechanism with quasi-steady species.

    Same returned API. The trajectory has every adsorbate's column, the
    quasi-steady ones identically zero; `production` reads the rates on the
    carried ln w, because a term through a vanished species has no value on
    the coverages alone. Row 0 reads w at the floor: on a clean surface every
    rate is zero, as it is in the parent.
    """
    parts = compile_quasi_steady_rhs(mech)
    rates, _dtheta_full, states, _q_rows, _q_vac = parts
    n_ads = len(mech.adsorbates)
    n_q = len(mech.quasi_steady)
    step_fn = _make_quasi_steady_step(parts, n_q, _budget(solver), _gate(solver))
    idx = jnp.asarray(states)
    n_z = n_q + (1 if _q_vac is None else 0)

    @jax.jit
    def integrate_full(k, y, dt, theta0):
        th0 = theta0[idx]

        def body(carry, y1):
            theta_s, z, worst = carry
            nxt, nz, res = step_fn(theta_s, z, y1, k, dt)
            return (nxt, nz, jnp.maximum(worst, res)), (nxt, nz)

        # ln w starts at 0 (a predictor seed only); a carried ln theta_v starts
        # at ln(1 - sum theta0), the clean surface's vacancy.
        z0 = jnp.zeros(n_z)
        if n_z > n_q:
            z0 = z0.at[n_q].set(jnp.log(jnp.maximum(1.0 - jnp.sum(th0), jnp.exp(LOG_VACANCY_FLOOR))))
        if solver in SDIRK2_SOLVERS:
            traj_s, zs, worst = _scan_sdirk2(step_fn, th0, z0, y, k, dt)
        else:
            (_, _, worst), (traj_s, zs) = jax.lax.scan(body, (th0, z0, 0.0), y[1:])
        traj_s = jnp.vstack([th0[None, :], traj_s])
        # w is ZERO on a clean surface (exp(-inf)): every rate through a
        # vanished species vanishes there, as in the parent. A finite floor
        # here times a scaled constant of 1e17 read as a spurious rate.
        row0 = jnp.full((1, n_z), -jnp.inf)
        if n_z > n_q:
            row0 = row0.at[0, n_q].set(z0[n_q])
        zs = jnp.vstack([row0, zs])
        traj = jnp.zeros((traj_s.shape[0], n_ads)).at[:, idx].set(traj_s)
        return traj, traj_s, zs, worst

    @jax.jit
    def integrate(k, y, dt, theta0):
        traj, _s, _z, worst = integrate_full(k, y, dt, theta0)
        return traj, worst

    # ONE compiled program per observed species. Until 2026-09-29 this built a
    # fresh `jax.jit` on every call, so every residual evaluation re-traced and
    # re-compiled the whole integration: 137 XLA compiles and 17.5 of 46 s of a
    # short per-temperature fit (profiled). Same computation, compiled once.
    _compiled = {}

    def production(k, y, dt, theta0, species, with_certificate=False):
        key = (species, bool(with_certificate))
        if key in _compiled:
            return _compiled[key](k, y, dt, theta0)
        coeff = _production_coefficients(mech, species)

        @jax.jit
        def _run(k, y, dt, theta0):
            _traj, traj_s, zs, worst = integrate_full(k, y, dt, theta0)
            if n_z > n_q:
                r = jax.vmap(lambda th, z, y1: rates(th, jnp.exp(z[:n_q]), y1, k,
                                                     jnp.exp(z[n_q])))(traj_s, zs, y)
            else:
                r = jax.vmap(lambda th, z, y1: rates(th, jnp.exp(z), y1, k))(traj_s, zs, y)
            return (r @ coeff, worst) if with_certificate else r @ coeff

        _compiled[key] = _run
        return _run(k, y, dt, theta0)

    return integrate, production



def import_diffrax(solver: str):
    """diffrax, or a refusal naming the solver that needs it and the install line.

    diffrax is an optional dependency (the `adaptive` extra): the error-controlled
    solvers are registered and hashed by name, and a bare `import diffrax` used to
    surface as a ModuleNotFoundError traceback from inside a fit."""
    try:
        import diffrax
    except ImportError as exc:
        raise ValueError(
            f"solver {solver!r} needs diffrax, which is not installed: "
            "pip install 'tcat-kinetics[adaptive]'") from exc
    return diffrax


def _compile_kvaerno3_integrator(mech):
    """`compile_integrator` on diffrax Kvaerno3 under a PID controller.

    Same API. The forcing is the linear interpolant of the grid samples (the
    backward-Euler step reads the right-hand sample; an error-controlled solver
    needs a function of time). The certificate is 0 for a successful, finite
    solve and +inf otherwise, so the fitters' 1e-6 gate reads it unchanged; an
    error-controlled solver's rejected steps are cost, not failure,
    and a failed stage solve can leave `sol.result` successful with NaN output,
    hence the finiteness test. Forward-mode derivatives
    (`diffrax.ForwardMode`), which is what every fitter here takes.
    """
    diffrax = import_diffrax(KVAERNO3_SOLVER)

    from .adaptive import _fail_soft

    _fail_soft()
    dtheta_dt, rates = compile_rhs(mech)          # refuses equilibrated, lumped, quasi-steady
    n_ads = len(mech.adsorbates)
    solver = diffrax.Kvaerno3()
    controller = diffrax.PIDController(rtol=KVAERNO3_RTOL, atol=KVAERNO3_RTOL * 1e-3)

    def _solve(k, y, dt, theta0):
        times = jnp.arange(y.shape[0]) * dt

        def forcing(t):
            return jax.vmap(lambda col: jnp.interp(t, times, col), in_axes=1)(y)

        term = diffrax.ODETerm(lambda t, th, args: dtheta_dt(th, forcing(t), args))
        sol = diffrax.diffeqsolve(
            term, solver, t0=0.0, t1=times[-1], dt0=dt * 1e-3, y0=theta0, args=k,
            saveat=diffrax.SaveAt(ts=times), stepsize_controller=controller,
            adjoint=diffrax.ForwardMode(), max_steps=400_000, throw=False)
        ok = (sol.result == diffrax.RESULTS.successful) & jnp.isfinite(sol.ys).all()
        return sol.ys, jnp.where(ok, 0.0, jnp.inf)

    @jax.jit
    def integrate(k, y, dt, theta0):
        traj, cert = _solve(k, y, dt, theta0)
        return traj, jax.lax.stop_gradient(cert)

    _compiled = {}

    def production(k, y, dt, theta0, species, with_certificate=False):
        key = (species, bool(with_certificate))
        if key in _compiled:
            return _compiled[key](k, y, dt, theta0)
        coeff = _production_coefficients(mech, species)

        @jax.jit
        def _run(k, y, dt, theta0):
            traj, cert = _solve(k, y, dt, theta0)
            out = jax.vmap(lambda th, y1: rates(th, y1, k))(traj, y) @ coeff
            return (out, jax.lax.stop_gradient(cert)) if with_certificate else out

        _compiled[key] = _run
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

    _mech.require_mass_action_rates(mech, "the discopt cross-check (verify_against_discopt)")
    _mech.require_single_site(mech, "the discopt cross-check (verify_against_discopt)")
    if mech.equilibrated_steps:
        # discopt's evaluator sets kf = kr = 0 for an equilibrated step and
        # imposes no relation (`numeric._reject_equilibrated`), so there is no
        # independent reference to compare against. The DAE path's cross-check
        # is the LIMIT test in tests/test_equilibrated.py: the parent mechanism
        # at k_-i = 10^m, k_i = K 10^m, which discopt CAN integrate, converging
        # to the child as m grows.
        raise ValueError(
            f"{mech.spec_id}: discopt cannot integrate quasi-equilibrated steps "
            f"({[mech.steps[i]['name'] for i in mech.equilibrated_steps]}); verify "
            "the DAE path against the parent mechanism's large-rate limit instead")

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
        traj, _worst = integrate(jnp.asarray(k), y, dt, jnp.asarray(theta_ours))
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
