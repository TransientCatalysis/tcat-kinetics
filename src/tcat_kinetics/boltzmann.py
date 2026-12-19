"""Equilibrium (Boltzmann) coverages of a surface under a gas it cannot react.

The standard initial guess of microkinetic solvers (CatMAP seeds its steady-state
root-finding this way): each adsorbate's coverage relative to the free site is set
by its free energy against the chemical potentials of the gases it forms from,

    theta_X / theta_* = exp(-(G_X - sum_g n_g mu_g) / kT),

with the vacancy closing the site balance. A thermodynamically consistent
mechanism carries those free energies in its constants: under mass action every
reversible step at equilibrium is ONE LINEAR ROW in ``x_X = ln(theta_X/theta_*)``,

    sum_products nu x - sum_reactants nu x = ln(k_f / k_r) + ln y_in - ln y_out,

because a step conserves sites, so the vacancy powers cancel. The rows are solved
once per call by a pseudo-inverse fixed when the mechanism and the set of gases
present are known, so the guess is a smooth function of the constants and a fit's
Jacobian runs through it.

When the gas present can drive no net reaction (a carrier stream: O2 in He with the
CO valve shut), detailed balance makes the steady state EXACTLY this equilibrium,
and the guess is the answer rather than a guess. Where it is not exact -- a species
the rows leave undetermined, a carrier that does react -- the caller polishes it and
certifies the result; nothing here claims a steady state.

Species the gas present cannot form at all (CO* under a CO-free carrier: every step
that makes it needs CO, or needs a reverse step that does not exist) start at zero.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

# Coverages of a strongly bound adsorbate sit within 1e-30 of one: float32 would
# round the vacancy to zero. The library's other numeric modules do the same.
jax.config.update("jax_enable_x64", True)


def equilibrium_guess(mech, present):
    """``guess(k, activity) -> theta`` for the gases named in ``present``.

    ``present`` is the set of gas names whose activity is positive. It fixes the
    structure (which adsorbates can form, which rows hold), so it is a Python-level
    argument and the returned function traces cleanly under jit. ``activity`` must
    be positive for every gas in ``present``; the others are never read.

    Returns the function and a description ``{"formed", "rows", "determined"}``
    for reports and tests: the adsorbates the gas can form, the steps whose
    equilibrium was imposed, and whether the rows fix every formed adsorbate.
    """
    from .mechanism import require_kinetic_steps, require_single_site

    require_kinetic_steps(mech, "the equilibrium (Boltzmann) guess")
    require_single_site(mech, "the equilibrium (Boltzmann) guess")
    present = set(present)
    unknown = present - set(mech.gas)
    if unknown:
        raise ValueError(f"present gases {sorted(unknown)} are not in the mechanism's "
                         f"gas list {list(mech.gas)}")
    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}

    def available(adsorbates, gas):
        return all(i in formed for i in adsorbates) and (gas is None or gas in present)

    # Which adsorbates the gas can make at all: a fixed point over every direction a
    # step can run (forward always, reverse only when the step has one).
    formed: set[int] = set()
    changed = True
    while changed:
        changed = False
        for step in mech.steps:
            directions = [(step["reactants"], step["gas_reactant"], step["products"])]
            if step["reverse_index"] is not None:
                directions.append((step["products"], step["gas_product"], step["reactants"]))
            for inputs, gas, outputs in directions:
                if available(inputs, gas) and not set(outputs) <= formed:
                    formed |= set(outputs)
                    changed = True
    order = sorted(formed)
    column = {i: j for j, i in enumerate(order)}

    rows, coeffs = [], []
    for s, step in enumerate(mech.steps):
        if step["reverse_index"] is None or step.get("denominator") is not None:
            continue
        if not (available(step["reactants"], step["gas_reactant"])
                and available(step["products"], step["gas_product"])):
            continue
        # The vacancy powers must cancel for the row to be linear in x; under a
        # site-conserving step with the usual rate law they do.
        left = sum(step["reactants"].values()) + step["rate_sites"]
        right = sum(step["products"].values()) + step["sites_right"]
        if left != right:
            continue
        a = np.zeros(len(order))
        for i, nu in step["reactants"].items():
            a[column[i]] -= nu
        for i, nu in step["products"].items():
            a[column[i]] += nu
        rows.append(s)
        coeffs.append(a)
    A = np.array(coeffs).reshape(len(rows), len(order))
    determined = bool(len(order) == 0 or np.linalg.matrix_rank(A) == len(order))
    pinv = jnp.asarray(np.linalg.pinv(A)) if len(order) else None

    def guess(k, activity):
        if not order:
            return jnp.zeros(n_ads)
        b = []
        for s in rows:
            step = mech.steps[s]
            value = jnp.log(k[step["forward_index"]]) - jnp.log(k[step["reverse_index"]])
            if step["gas_reactant"] is not None:
                value = value + jnp.log(activity[gas_index[step["gas_reactant"]]])
            if step["gas_product"] is not None:
                value = value - jnp.log(activity[gas_index[step["gas_product"]]])
            b.append(value)
        x = pinv @ jnp.stack(b) if rows else jnp.zeros(len(order))
        # theta_X = exp(x_X) theta_*, theta_* = 1 / (1 + sum exp x): in log space,
        # so a strongly bound species (x ~ 100) neither overflows nor underflows.
        lse = jnp.logaddexp(0.0, jnp.log(jnp.sum(jnp.exp(x - jnp.max(x)))) + jnp.max(x))
        return jnp.zeros(n_ads).at[jnp.asarray(order)].set(jnp.exp(x - lse))

    return guess, {"formed": [mech.adsorbates[i] for i in order],
                   "rows": [mech.steps[s]["name"] for s in rows],
                   "determined": determined}
