"""A one-dimensional axially-dispersed packed-bed reactor, differentiable.

The differential treatment in `integrate.py` has no reactor in it: the catalyst is
taken to see the measured outlet composition, the gas is an input rather than a
state, and the observable is a per-site rate times a fitted scale. That is a
defensible low-conversion approximation. It is not what the reference analysis
fitted: this bed model and its closures are a port of Penn State's MATLAB reactor
model, whose constants are the comparison target. A rate constant fitted under a
differential model is not the same quantity as one fitted under a dispersed plug-flow
model, so without this module that comparison cannot be made -- any discrepancy is
unattributable between the fit and the reactor model.

    eps dC_i/dt = D_L,i d2C_i/dz2 - d(u C_i)/dz + rho_bed sum_j nu_ij r_j
        dtheta/dt = (1/Ct) sum_j nu_aj r_j                    at every node

**Scheme: Strang split, Crank-Nicolson transport around a backward-Euler surface.**
Both halves are chosen against a measured failure, not by preference.

`integrate.py` rejects the trapezoid rule globally and is right to: it is not
L-stable, and on the stiff surface modes its amplification factor tends to -1, so the
fast coverages ring instead of relaxing and the Newton solve diverges. That argument
is about the *surface*. On the transport half it inverts. Backward Euler applied to
advection carries a numerical diffusion of ``u^2 dt / 2``, and on a dilute lab bed at
the data grid's step that is **several times the physical dispersion** -- the model would quietly
become a smeared CSTR, producing a plausible fit for a reason that has nothing to do
with the bed. Crank-Nicolson has none: it is non-dissipative, so `dt` is set by
accuracy rather than by a numerical-diffusion floor.

So transport gets CN and the surface gets backward Euler, and each half is solved
where its own stability argument holds.

**Why this is fast enough to fit with.** The transport operator is linear and, with
the velocity frozen at its feed value, constant -- so its Crank-Nicolson propagator is
formed once, outside the optimiser, and every timestep of every function evaluation is
a matrix-vector product against a cached array. Nothing about it depends on a fitted
constant. What remains per step is `n_nodes` independent surface Newton solves, which
`vmap` handles as one batched operation. The velocity is not really constant -- the
injector pulse changes the total flow by several percent -- so the difference is carried
explicitly, as a correction to a term whose own timescale is the bed transit time. That is not stiff
and does not need to be inside the implicit solve.

Everything stays inside `lax.scan` with fixed iteration counts because `fit.py`,
`campaign.py` and `design.py` all take `jax.jacfwd` straight through the trajectory.
An adaptive step or a convergence loop would break that, and the exact sensitivities
are the main thing this implementation has over the reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import jax
import jax.numpy as jnp
import numpy as np

from . import transport as _tr
from .integrate import AXIAL_NEWTON_BUDGET, _make_step, compile_rhs

jax.config.update("jax_enable_x64", True)

#: Convection discretisations. `upwind2` is the reference implementation's and the
#: default; `upwind1` exists to make numerical diffusion visible in the convergence
#: study rather than only arguable, and `centred` to show it going unstable.
CONVECTION_SCHEMES = ("upwind2", "upwind1", "centred")

#: Outlet closures. Both are zero-gradient in the dispersion term; they differ in
#: whether the last cell convects.
#:
#: `psu` reproduces the reference exactly, INCLUDING its dropped convection term at
#: node n -- which leaves that cell without an outflow and so does not conserve mass
#: there. It is the default because reproducing the reference model's constants requires
#: reproducing its discretisation, and a silent correction would make the comparison meaningless.
#: `convective` keeps the upwind outflow and is the defensible one. The difference is
#: measured, not argued: see tests/test_axial.py.
OUTLET_CLOSURES = ("psu", "convective")


@dataclass(frozen=True)
class Bed:
    """Packed-bed geometry and loading.

    This is experiment metadata, not model choice -- it belongs to the dataset, and
    the `bed` block added to the protocol schema on this branch is where it comes
    from. None of it existed in any tcat record before: the numbers lived only in
    the reference MATLAB drivers.
    """

    length_m: float
    diameter_m: float
    void_fraction: float
    particle_diameter_m: float
    catalyst_mass_kg: float
    site_density_mol_per_kg: float

    @property
    def area_m2(self) -> float:
        return pi * self.diameter_m ** 2 / 4.0

    @property
    def volume_m3(self) -> float:
        return self.area_m2 * self.length_m

    @property
    def bulk_density_kg_per_m3(self) -> float:
        """Catalyst mass per unit BED volume, not per unit solid volume.

        This is the factor that couples a per-kilogram surface rate to a per-cubic-
        metre gas concentration, so getting it per-solid would inflate every rate by
        the reciprocal of the solid fraction.
        """
        return self.catalyst_mass_kg / self.volume_m3

    def __post_init__(self):
        if not 0.0 < self.void_fraction < 1.0:
            raise ValueError(
                f"void_fraction must be in (0, 1), got {self.void_fraction}"
            )
        for name in ("length_m", "diameter_m", "particle_diameter_m",
                     "catalyst_mass_kg", "site_density_mol_per_kg"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")


@dataclass(frozen=True)
class AxialGrid:
    """The spatial discretisation. Part of the hypothesis, so it is hashed."""

    n_nodes: int = 41
    convection: str = "upwind2"
    outlet: str = "psu"

    def __post_init__(self):
        if self.n_nodes < 3:
            raise ValueError(
                f"n_nodes must be at least 3 for a second-order stencil, got "
                f"{self.n_nodes}"
            )
        if self.convection not in CONVECTION_SCHEMES:
            raise ValueError(
                f"convection scheme {self.convection!r} is not implemented; this "
                f"spoke implements {list(CONVECTION_SCHEMES)}"
            )
        if self.outlet not in OUTLET_CLOSURES:
            raise ValueError(
                f"outlet closure {self.outlet!r} is not implemented; this spoke "
                f"implements {list(OUTLET_CLOSURES)}"
            )

    def spacing(self, length_m: float) -> float:
        return length_m / (self.n_nodes - 1)


def transport_matrix(dispersion: float, velocity: float, grid: AxialGrid,
                     length_m: float, void_fraction: float):
    """The linear transport operator for one species: ``dC/dt = A C + b C_inlet``.

    `C` is the unknown vector at nodes 1..n-1; node 0 is the inlet and enters through
    `b` as a Dirichlet value rather than as an unknown. Returns ``(A, b)`` as numpy
    arrays -- they depend on geometry and gas properties only, never on a fitted
    constant, so they are built once in double precision and cached.

    `velocity` is the SUPERFICIAL velocity; the interstitial one, which is what
    advects, is `velocity / void_fraction`.
    """
    n = grid.n_nodes
    dz = grid.spacing(length_m)
    u = velocity / void_fraction
    n_unk = n - 1
    A = np.zeros((n_unk, n_unk))
    b = np.zeros(n_unk)

    def add(row_node, col_node, value):
        """Scatter into A, routing node 0 into the inlet vector b instead."""
        if col_node == 0:
            b[row_node - 1] += value
        else:
            A[row_node - 1, col_node - 1] += value

    for i in range(1, n):
        last = i == n - 1
        # Dispersion: centred everywhere, mirrored at the outlet so dC/dz = 0.
        if last:
            add(i, i, -2.0 * dispersion / dz ** 2)
            add(i, i - 1, 2.0 * dispersion / dz ** 2)
        else:
            add(i, i, -2.0 * dispersion / dz ** 2)
            add(i, i - 1, dispersion / dz ** 2)
            add(i, i + 1, dispersion / dz ** 2)

        # Convection.
        if last and grid.outlet == "psu":
            continue                      # the reference drops it here; see OUTLET_CLOSURES
        if grid.convection == "centred" or (grid.convection == "upwind2" and i == 1):
            # A second-order upwind stencil needs two upstream nodes and node 1 has
            # one, so the reference falls back to centred there. Reproduced.
            if last:
                add(i, i, -u / dz)        # no downstream node to centre against
                add(i, i - 1, u / dz)
            else:
                add(i, i + 1, -u / (2 * dz))
                add(i, i - 1, u / (2 * dz))
        elif grid.convection == "upwind1" or i == 1:
            add(i, i, -u / dz)
            add(i, i - 1, u / dz)
        else:
            add(i, i, -3.0 * u / (2 * dz))
            add(i, i - 1, 4.0 * u / (2 * dz))
            add(i, i - 2, -u / (2 * dz))
    return A, b


def gradient_matrix(grid: AxialGrid, length_m: float):
    """First-derivative operator ``dC/dz`` at nodes 1..n-1, acting on the FULL field.

    Shape ``(n-1, n)`` -- it needs node 0, because the upwind stencils reach upstream
    and near the inlet that is the boundary value. Uses the same stencil as the
    convective term in `transport_matrix`, so the explicit velocity correction below
    is consistent with the implicit transport it corrects rather than being a second,
    differently-discretised advection.
    """
    n = grid.n_nodes
    dz = grid.spacing(length_m)
    G = np.zeros((n - 1, n))
    for i in range(1, n):
        last = i == n - 1
        if last and grid.outlet == "psu":
            continue                      # that cell has no convective term to correct
        if grid.convection == "centred" or (grid.convection == "upwind2" and i == 1):
            if last:
                G[i - 1, i] += 1.0 / dz
                G[i - 1, i - 1] += -1.0 / dz
            else:
                G[i - 1, i + 1] += 1.0 / (2 * dz)
                G[i - 1, i - 1] += -1.0 / (2 * dz)
        elif grid.convection == "upwind1" or i == 1:
            G[i - 1, i] += 1.0 / dz
            G[i - 1, i - 1] += -1.0 / dz
        else:
            G[i - 1, i] += 3.0 / (2 * dz)
            G[i - 1, i - 1] += -4.0 / (2 * dz)
            G[i - 1, i - 2] += 1.0 / (2 * dz)
    return G


def cn_propagator(A: np.ndarray, b: np.ndarray, dt: float):
    """Crank-Nicolson propagator over `dt`: ``C <- P C + q C_inlet``.

    Formed once and reused for every step and every optimiser iteration -- the whole
    reason the split is worth its splitting error. A dense solve of an (n-1)-square
    system at n <= 101 costs a millisecond once; doing it per step would dominate.

    The inlet is held at its step-midpoint value, which keeps the scheme second order.
    """
    n = A.shape[0]
    identity = np.eye(n)
    left = identity - 0.5 * dt * A
    P = np.linalg.solve(left, identity + 0.5 * dt * A)
    q = np.linalg.solve(left, dt * b)
    return P, q


def build_operators(mech, bed: Bed, grid: AxialGrid, *, temperature_K: float,
                    pressure_Pa: float, feed_mol_frac: dict, total_flow_m3_s: float,
                    dt: float, carrier: str = "He", tracer: str | None = None,
                    injector_fraction: float | None = None,
                    injector_species: str | None = None):
    """Everything about the bed that does not depend on a fitted constant.

    Split out from `compile_axial_integrator` because the tracer simulation (which has
    no mechanism at all) needs exactly this and nothing else, and because it is what
    the grid-convergence study sweeps.
    """
    species = list(mech.gas)
    extra = [s for s in ([carrier] + ([tracer] if tracer else [])) if s not in species]
    binary = _tr.binary_diffusivity_matrix(species + extra, temperature_K, pressure_Pa)

    y = np.array([float(feed_mol_frac.get(s, 0.0)) for s in species + extra])
    # The carrier is the balance. Naming it explicitly rather than inferring it keeps
    # a feed that does not sum to one from silently becoming a diffusivity error.
    y[species.__len__() + extra.index(carrier)] = max(0.0, 1.0 - y.sum()
                                                      + y[len(species) + extra.index(carrier)])
    molecular = _tr.wilke_mixture_diffusivity(y, binary)[:len(species)]

    us0 = total_flow_m3_s / bed.area_m2
    dispersion = _tr.axial_dispersion(molecular, us0, bed.particle_diameter_m,
                                      bed.void_fraction)

    half = []
    for d in dispersion:
        A, b = transport_matrix(float(d), us0, grid, bed.length_m, bed.void_fraction)
        half.append(cn_propagator(A, b, dt / 2.0))
    P = jnp.asarray(np.stack([p for p, _ in half]))
    q = jnp.asarray(np.stack([v for _, v in half]))
    return {
        "species": species,
        "gradient": jnp.asarray(gradient_matrix(grid, bed.length_m)),
        "void_fraction": bed.void_fraction,
        "dispersion": dispersion,
        "superficial_velocity": us0,
        "P_half": P,
        "q_half": q,
        "concentration_total": pressure_Pa / (mech.gas_constant * temperature_K),
        "temperature_K": temperature_K,
        "pressure_Pa": pressure_Pa,
        "dt": dt,
        # The injector delivers CO and its argon tracer together, so the CO
        # concentration stands for a stream 1/f_inj times larger. Without this the
        # non-inert total is understated and the expansion correction with it.
        "injector_fraction": (1.0 if injector_fraction is None
                              else float(injector_fraction)),
        "injector_species": injector_species,
        "inert_feed_fraction": _inert_feed_fraction(
            species, feed_mol_frac, injector_species,
            1.0 if injector_fraction is None else float(injector_fraction)),
    }


def _inert_feed_fraction(species, feed_mol_frac, injector_species, injector_fraction):
    """Mole fraction of the conserved carrier at the feed.

    Helium passes through untouched, so the ratio of its feed fraction to its local
    fraction is exactly the factor by which the gas has expanded or contracted. That
    ratio is what sets the local velocity.
    """
    inert = 1.0
    for name in species:
        value = float(feed_mol_frac.get(name, 0.0))
        inert -= value / injector_fraction if name == injector_species else value
    return inert


def simulate_tracer(bed: Bed, grid: AxialGrid, inlet, dt: float, *,
                    dispersion: float, total_flow_m3_s: float):
    """Outlet response of an inert tracer. No chemistry, no fitted parameters.

    This is the cheapest possible falsification of the whole approach. Argon is
    co-fed with CO, does not react, and is already ingested -- so its outlet trace
    measures the bed's transport and nothing else, and the dispersion coefficient
    that predicts it is computed rather than fitted. If this does not reproduce the
    argon channel, no amount of kinetics will rescue what is built on top.

    `inlet` is the tracer inlet on the integration grid, one value per step.
    """
    us0 = total_flow_m3_s / bed.area_m2
    A, b = transport_matrix(dispersion, us0, grid, bed.length_m, bed.void_fraction)
    # One full step here rather than two halves: with no reaction there is nothing to
    # split around, so Strang would just be the same propagator applied twice.
    P, q = cn_propagator(A, b, dt)
    inlet = np.asarray(inlet, dtype=float)
    c = np.zeros(A.shape[0])
    out = np.empty(len(inlet))
    out[0] = 0.0
    for step in range(1, len(inlet)):
        # Midpoint inlet keeps the scheme second order in time.
        c = P @ c + q * 0.5 * (inlet[step] + inlet[step - 1])
        out[step] = c[-1]
    return out


#: How the superficial velocity is treated.
#:
#: `psu-variable` reproduces the reference: opening the injector raises the total
#: molar flow, so the velocity rises with it and each species is additionally
#: convected by the resulting expansion gradient. On a pulsed-injector rig that is a
#: swing of several percent, and it lands hardest on oxygen -- the most abundant
#: species, and the one whose inlet is diluted by the pulse rather than driven by it.
#:
#: `frozen` holds the velocity at its feed value. Cheaper, and wrong by that swing.
#: Kept because it isolates how much of the fit depends on the correction.
VELOCITY_MODES = ("psu-variable", "frozen")

#: What one unit of rate means, and therefore the units of every constant.
#:
#: `per-catalyst-mass` is the reference implementation's convention: rates in
#: mol/(kg s), coverages evolving as r/Ct. `per-site` makes the rates turnover
#: frequencies -- coverages evolve as r directly, and the measured site density
#: moves into the gas-coupling factor. The physics is identical; what changes is
#: which numbers the optimiser sees, and per-site makes them UNIT-IDENTICAL to the
#: differential treatment's, so the two reactors can be compared by subtraction.
RATE_BASES = ("per-catalyst-mass", "per-site")


def compile_axial_integrator(mech, bed: Bed, grid: AxialGrid, operators: dict,
                             velocity: str = "psu-variable",
                             rate_basis: str = "per-catalyst-mass"):
    """Compile ``(integrate, outlet)`` for one mechanism on one bed.

    `integrate(k, inlet, theta0, c0)` returns the gas field, coverage field, and worst Newton residual over
    the run, both in the model's own units (concentrations, mol/m3). `outlet(k,
    inlet, theta0, c0, species)` returns the outlet-node MOLE FRACTION of one gas
    species.

    Mole fraction specifically, and not the mechanism's activity basis: the activity
    basis is an internal convention that fixes the units of the rate constants, while
    the mole fraction is what the instrument reports. Returning the latter is what
    lets `fit.py` score an axial model and a differential one against the same
    measured trace without knowing which reactor ran -- and the differential path
    already predicts a mole fraction.

    The mechanism is not built in: `compile_rhs` is reused verbatim from the
    differential path, so adding a step or un-reversing one costs nothing here either.
    """
    if velocity not in VELOCITY_MODES:
        raise ValueError(
            f"velocity mode {velocity!r} is not implemented; this spoke implements "
            f"{list(VELOCITY_MODES)}"
        )
    if rate_basis not in RATE_BASES:
        raise ValueError(
            f"rate_basis {rate_basis!r} is not implemented; this spoke implements "
            f"{list(RATE_BASES)}"
        )
    dtheta_dt, rates = compile_rhs(mech)

    # The expansion correction is advective and EXPLICIT, so it carries a Courant
    # condition that the implicit transport half does not. Above Courant ~1 the
    # trajectory goes to NaN with no other symptom -- and because a NaN residual just
    # makes a multistart attempt fail, the optimiser would quietly report "start 3:
    # non-finite cost" and carry on with a silently coarser model. Refuse instead,
    # and say which knob to turn: note that REFINING the grid makes this worse, which
    # is the opposite of the usual instinct.
    if velocity == "psu-variable":
        courant = (operators["superficial_velocity"] / bed.void_fraction
                   * operators["dt"] / grid.spacing(bed.length_m))
        if courant > 0.9:
            raise ValueError(
                f"Courant number {courant:.2f} exceeds 0.9: the explicit expansion "
                f"correction is unstable at n_nodes={grid.n_nodes} with "
                f"dt={operators['dt']:.4g} s. Either lower dt below "
                f"{0.9 * grid.spacing(bed.length_m) * bed.void_fraction / operators['superficial_velocity']:.4g} s "
                f"or COARSEN the grid below n_nodes="
                f"{int(1 + 0.9 * bed.length_m * bed.void_fraction / (operators['superficial_velocity'] * operators['dt']))}. "
                "velocity='frozen' removes the constraint and about 4% of the "
                "oxygen response with it."
            )
    n_ads = len(mech.adsorbates)
    n_gas = len(mech.gas)
    n_unk = grid.n_nodes - 1
    site_density = bed.site_density_mol_per_kg

    # Per-catalyst-mass: dtheta/dt = (1/Ct) sum nu r, rates in mol/(kg s).
    # Per-site: dtheta/dt = sum nu r directly, rates as turnover frequencies; the
    # site density then shows up in the GAS coupling instead (below), because the
    # bed still holds Ct moles of sites per kilogram whatever units the rates use.
    surface_divisor = site_density if rate_basis == "per-catalyst-mass" else 1.0

    def surface_rhs(theta, activity, k):
        return dtheta_dt(theta, activity, k) / surface_divisor

    step_surface = jax.vmap(_make_step(surface_rhs, AXIAL_NEWTON_BUDGET), in_axes=(0, 0, None, None))

    # Net stoichiometric coefficient of each gas species in each step, derived from
    # the mechanism rather than hard-coded -- a second CO2-producing route needs no
    # change here.
    nu = np.zeros((len(mech.steps), n_gas))
    index = {name: i for i, name in enumerate(mech.gas)}
    for j, step in enumerate(mech.steps):
        if step["gas_product"] is not None:
            nu[j, index[step["gas_product"]]] += 1.0
        if step["gas_reactant"] is not None:
            nu[j, index[step["gas_reactant"]]] -= 1.0
    nu = jnp.asarray(nu)

    P = operators["P_half"]
    q = operators["q_half"]
    dt = operators["dt"]
    c_total = operators["concentration_total"]
    # The gas balance is per cubic metre of GAS: the bulk density converts from
    # per-kilogram, the void fraction removes the solid, and under per-site rates
    # the site density converts turnovers back to moles.
    coupling = bed.bulk_density_kg_per_m3 / bed.void_fraction
    if rate_basis == "per-site":
        coupling = coupling * site_density

    basis = mech.activity_basis
    if basis == "mole_fraction":
        to_activity = lambda c: c / c_total
    elif basis == "partial_pressure":
        rt = mech.gas_constant * operators["temperature_K"]
        to_activity = lambda c: c * rt
    elif basis == "concentration":
        to_activity = lambda c: c
    else:
        raise ValueError(
            f"activity_basis {basis!r} is not implemented by the axial reactor; "
            "implemented bases are mole_fraction, partial_pressure, concentration"
        )

    G = operators["gradient"]
    void = operators["void_fraction"]
    us0 = operators["superficial_velocity"]
    inert_feed = operators["inert_feed_fraction"]
    f_inj = operators["injector_fraction"]
    # Weight that turns the species vector into the non-inert total. The injected
    # species stands in for its whole stream, tracer and balance gas included.
    weight = jnp.asarray([
        (1.0 / f_inj) if name == operators["injector_species"] else 1.0
        for name in mech.gas
    ])

    def expansion(c_full):
        """Explicit correction for a velocity that is not constant along the bed.

        Two pieces, both from writing the conservative flux ``d(u C)/dz`` out
        non-conservatively: the deviation of the local velocity from the frozen one
        acting on ``dC/dz``, and the gas expanding or contracting as moles are added
        by the injector and removed by reaction.

        Explicit because it is not stiff -- it is a few-percent correction to a term
        whose own timescale is the 57 ms transit -- and because keeping it out of the
        implicit operator is what lets that operator be factorised once.
        """
        non_inert = c_full @ weight
        inert_local = c_total - non_inert
        u_local = us0 * c_total * inert_feed / inert_local        # (n_node,)
        grad_c = G @ c_full                                        # (n_unk, n_gas)
        grad_total = G @ non_inert                                 # (n_unk,)
        u_in = u_local[1:]
        drift = -(u_in - us0)[:, None] / void * grad_c
        expand = -(c_full[1:] / void) * (u_in / inert_local[1:] * grad_total)[:, None]
        return drift + expand

    def transport_half(c, inlet_mid):
        # (species, node, node) x (node, species) -> (node, species)
        return jnp.einsum("snm,ms->ns", P, c) + q.T * inlet_mid

    def react(c, theta, k):
        """One full reaction step, node-local.

        The surface is solved implicitly (it is stiff: at the fitted site count one
        monolayer turns over in about 7 ms) and the gas explicitly against the new
        coverages (it is not: conversion is a few percent over a 57 ms transit). The
        two are split rather than coupled because coupling them would make every
        Newton solve (n_gas + n_ads)-dimensional for no accuracy that survives the
        splitting error already present.
        """
        activity = to_activity(c)
        theta_new, res = step_surface(theta, activity, k, dt)
        r = jax.vmap(lambda th, a: rates(th, a, k))(theta_new, activity)
        c_new = c + dt * coupling * (r @ nu)
        if velocity == "psu-variable":
            c_new = c_new.at[1:].add(dt * expansion(c))
        return c_new, theta_new, jnp.max(res)

    def advance(k, carry, inlet_mid):
        """One Strang step: transport half, node-local reaction, transport half."""
        c, theta, worst = carry
        c = transport_half(c, inlet_mid)
        # Node 0 is the Dirichlet inlet and carries no gas unknown, but it does
        # carry catalyst, so its coverage still evolves against the inlet gas.
        c_full = jnp.vstack([inlet_mid[None, :], c])
        c_full, theta, res = react(c_full, theta, k)
        c = transport_half(c_full[1:], inlet_mid)
        return c, theta, jnp.maximum(worst, res)

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        """inlet is (n_step, n_gas) CONCENTRATIONS at node 0.

        Returns ``(gas field, coverage field, newton_residual_max)`` -- the last
        is the worst implicit-solve residual over every node and step, the
        convergence certificate for the stiff surface half.
        """
        mid = 0.5 * (inlet[1:] + inlet[:-1])

        def body(carry, inlet_mid):
            c, theta, worst = advance(k, carry, inlet_mid)
            return (c, theta, worst), (c, theta)

        (_, _, worst), (cs, thetas) = jax.lax.scan(body, (c0, theta0, 0.0), mid)
        return (jnp.concatenate([c0[None, ...], cs]),
                jnp.concatenate([theta0[None, ...], thetas]),
                worst)

    @jax.jit
    def integrate_outlet(k, inlet, theta0, c0):
        """The same trajectory, stacking only the outlet node's gas.

        A fit scores the outlet and nothing else, yet `integrate` stacks the whole
        (n_step, n_node, n_species) gas and coverage fields -- and `jacfwd` carries
        one copy per tangent. Same `advance`, same carry, same arithmetic; only
        what the scan writes out differs, so the outlet trace is bit-identical to
        `integrate(...)[0][:, -1, :]` (the golden test holds it there).

        Returns ``(outlet concentrations (n_step, n_gas), newton_residual_max)``.
        """
        mid = 0.5 * (inlet[1:] + inlet[:-1])

        def body(carry, inlet_mid):
            c, theta, worst = advance(k, carry, inlet_mid)
            return (c, theta, worst), c[-1]

        (_, _, worst), last = jax.lax.scan(body, (c0, theta0, 0.0), mid)
        return jnp.concatenate([c0[-1][None, :], last]), worst

    @jax.jit
    def outlet_all(k, inlet, theta0, c0):
        """Outlet MOLE FRACTION of every gas species, ``(n_step, n_gas)``, from ONE
        integration that keeps only the outlet row.

        Built once per compiled integrator and exposed as ``outlet.all``. A fitter
        scoring CO and CO2 used to call ``outlet`` twice and integrate the whole
        trajectory twice -- and each call built a fresh ``jax.jit`` wrapper, so it
        re-traced as well. Slicing one array is bit-identical to what the two
        calls returned (the golden test proves it) and costs one trajectory.
        """
        last, _ = integrate_outlet(k, inlet, theta0, c0)
        return last / c_total

    def outlet(k, inlet, theta0, c0, species):
        if species not in index:
            raise ValueError(
                f"{species!r} is not a gas species of this mechanism "
                f"{list(mech.gas)}"
            )
        column = index[species]

        return outlet_all(k, inlet, theta0, c0)[:, column]

    outlet.all = outlet_all
    outlet.with_certificate = integrate_outlet
    return integrate, outlet


def clean_bed(mech, grid: AxialGrid):
    """A bed at rest: clean surface everywhere, no gas anywhere.

    The reference starts here too and then feeds a period of steady inlet before the
    measured window, so the initial condition is conditioned away rather than fitted.
    """
    return (jnp.zeros((grid.n_nodes, len(mech.adsorbates))),
            jnp.zeros((grid.n_nodes - 1, len(mech.gas))))


# --------------------------------------------------------------------------- #
# Quasi-steady gas: the circx reduction with the roles swapped
# --------------------------------------------------------------------------- #

def gas_affine_terms(mech):
    """Decompose net gas production as an AFFINE function of the gas activities.

    Every elementary rate touches at most one gas species and is linear in that
    species' activity at fixed coverages, so the net production of gas species g
    at one node is exactly ``q_g(theta, k) + sum_l G_gl(theta, k) a_l`` -- no
    approximation. This is what makes the quasi-steady gas solve a LINEAR
    system: the nonlinearity of the kinetics lives entirely in the coverages.

    Returns ``affine(theta, k) -> (q, G)`` with q (n_gas,) and G (n_gas, n_gas),
    JAX-traceable, derived from the mechanism's structure like `compile_rhs`.
    """
    import jax.numpy as jnp

    from .mechanism import require_kinetic_steps, require_mass_action_rates

    # Reads the slots directly rather than through `compile_rhs`, so it needs
    # the refusal itself: an equilibrated step's rate is not affine in anything.
    require_kinetic_steps(mech, "the quasi-steady gas decomposition (gas_affine_terms)")
    require_mass_action_rates(mech, "the quasi-steady gas decomposition (gas_affine_terms)")
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    n_gas = len(mech.gas)

    def affine(theta, k):
        theta_v = 1.0 - jnp.sum(theta)
        q = [0.0] * n_gas
        G = [[0.0] * n_gas for _ in range(n_gas)]
        for step in mech.steps:
            fwd = k[step["forward_index"]]
            for idx, stoich in step["reactants"].items():
                fwd = fwd * theta[idx] ** stoich
            fwd = fwd * theta_v ** step["sites_left"]
            rev = None
            if step["reverse_index"] is not None:
                rev = k[step["reverse_index"]]
                for idx, stoich in step["products"].items():
                    rev = rev * theta[idx] ** stoich
                rev = rev * theta_v ** step["sites_right"]

            reactant = step["gas_reactant"]
            product = step["gas_product"]
            # Forward direction: consumes `reactant` linearly, produces `product`
            # as a constant (a step never carries two gas species).
            if reactant is not None:
                r = gas_index[reactant]
                G[r][r] = G[r][r] - fwd
                if product is not None:
                    G[gas_index[product]][r] = G[gas_index[product]][r] + fwd
            elif product is not None:
                q[gas_index[product]] = q[gas_index[product]] + fwd
            # Reverse direction mirrors it: it consumes the step's gas PRODUCT
            # linearly and PRODUCES the step's gas reactant -- desorption's
            # k_r * theta term is a positive source of the species the forward
            # direction adsorbs. (Getting this sign wrong collapses every pure
            # product channel while barely moving the reactant channels, whose
            # outlets are dominated by unconverted feed -- measured before it
            # was believed.)
            if rev is not None:
                if product is not None:
                    p = gas_index[product]
                    G[p][p] = G[p][p] - rev
                    if reactant is not None:
                        G[gas_index[reactant]][p] = G[gas_index[reactant]][p] + rev
                elif reactant is not None:
                    q[gas_index[reactant]] = q[gas_index[reactant]] + rev
        return jnp.stack([jnp.asarray(v) for v in q]), \
            jnp.stack([jnp.stack([jnp.asarray(v) for v in row]) for row in G])

    return affine


def compile_axial_qss_integrator(mech, bed: Bed, grid: AxialGrid, operators: dict,
                                 rate_basis: str = "per-catalyst-mass"):
    """The quasi-steady-gas axial integrator: march coverages, SOLVE the gas.

    The circx reduction with the roles swapped. It was written on the premise
    that the gas transits the bed in tens of milliseconds while the coverages
    relax over SECONDS, so the gas is the fast state to eliminate. **That premise
    is false on the bed it was written for, and it is why this solver is a measured
    null** (errors of tens of percent of range, not shrinking with dt;
    `test_the_qss_gas_solver_is_the_measured_null_it_claims_to_be`).
    Measured 2026-09-27 on a reference trajectory of that bed: the surface modes
    at fixed gas relax in milliseconds; the slowest coupled gas-surface mode of a
    lumped node is about a tenth of a second; the site inventory fills in
    milliseconds at the CO feed rate; and theta_CO* finishes rising BEFORE the
    inlet CO edge does. The coverages are slaved to their gas; what is slow is the
    inlet edge. So eliminating the gas throws away the coupling that sets the
    response, and the reduction worth trying is the circx direction after all
    (eliminate the fast surface, march the gas). Kept because the null is
    measured and tested, not because the hierarchy below holds. Here the
    COVERAGES are marched and the GAS profile is eliminated: at each step the axial transport-reaction balance
    ``0 = A c + b c_in + kappa (q + G a)`` is solved exactly -- and it is LINEAR,
    because every rate is affine in its gas activity at fixed coverages
    (`gas_affine_terms`), so there is no inner Newton and no root to track.

    Two consequences pay for the approximation:

    - **No Courant limit.** Nothing advects in time, so dt is set by surface
      accuracy alone -- 10-25x fewer steps than the transient-gas integrator at
      the same fidelity of the fitted channels.
    - **The stiff gas timescale is gone from the march.** The bed transit no
      longer constrains anything; it is resolved exactly, in space, every step.

    The gas the surface sees lags one step behind the coverages (the coverages
    step against the previous instant's profile, then the profile is re-solved).
    The lag error scales with dt times the RATE OF CHANGE of the gas, which is
    set by the inlet's band limit -- at a step well inside the instrument's scan
    cycle it is second-order small, and it is MEASURED against the transient
    integrator in the tests rather than argued here.

    Velocity is FROZEN at the feed value in this mode (the expansion correction
    is what makes the full model nonlinear in c). On the bed it was measured on
    that costs a few percent of the OXYGEN response and under one percent on the
    fitted channels; the fits exclude oxygen. A lagged-velocity refinement is the natural next step if that ever
    binds.
    """
    import jax
    import jax.numpy as jnp

    if rate_basis not in RATE_BASES:
        raise ValueError(
            f"rate_basis {rate_basis!r} is not implemented; this spoke implements "
            f"{list(RATE_BASES)}"
        )
    dtheta_dt, rates = compile_rhs(mech)
    affine = gas_affine_terms(mech)
    n_gas = len(mech.gas)
    n_unk = grid.n_nodes - 1
    site_density = bed.site_density_mol_per_kg
    surface_divisor = site_density if rate_basis == "per-catalyst-mass" else 1.0
    coupling = bed.bulk_density_kg_per_m3 / bed.void_fraction
    if rate_basis == "per-site":
        coupling = coupling * site_density
    c_total = operators["concentration_total"]

    basis = mech.activity_basis
    if basis == "mole_fraction":
        activity_scale = 1.0 / c_total
    elif basis == "partial_pressure":
        activity_scale = mech.gas_constant * operators["temperature_K"]
    elif basis == "concentration":
        activity_scale = 1.0
    else:
        raise ValueError(f"activity_basis {basis!r} is not implemented")

    # STEADY per-species transport operators: the same stencils as the transient
    # integrator's, used as a boundary-value problem rather than time-stepped.
    steady = [transport_matrix(float(d), operators["superficial_velocity"],
                               grid, bed.length_m, bed.void_fraction)
              for d in operators["dispersion"]]
    A_block = jnp.asarray(np.stack([a for a, _ in steady]))    # (n_gas, n_unk, n_unk)
    b_block = jnp.asarray(np.stack([b for _, b in steady]))    # (n_gas, n_unk)

    def surface_rhs(theta, activity, k):
        return dtheta_dt(theta, activity, k) / surface_divisor

    step_surface = jax.vmap(_make_step(surface_rhs, AXIAL_NEWTON_BUDGET), in_axes=(0, 0, None, None))
    affine_nodes = jax.vmap(affine, in_axes=(0, None))

    def solve_gas(theta, inlet_row, k):
        """The stacked linear system over every interior node and species.

        Unknown x is c flattened (node-major); the transport blocks are
        species-diagonal, the reaction blocks node-diagonal, so the assembled
        matrix is small and dense (n_unk*n_gas square -- 60x60 at 21 nodes) and
        one factorisation per evaluation is cheap.
        """
        # Node 0 carries catalyst too: its reactions consume from the inlet
        # composition itself, which the Dirichlet condition holds fixed -- the
        # same convention as the transient integrator's react() on node 0.
        q_nodes, G_nodes = affine_nodes(theta[1:], k)          # interior nodes
        size = n_unk * n_gas

        # Transport: rows are (node i, species g); A couples nodes within g.
        M = jnp.zeros((size, size))
        rhs = jnp.zeros(size)
        node_ids = jnp.arange(n_unk)
        for g in range(n_gas):
            rows = node_ids * n_gas + g
            M = M.at[jnp.ix_(rows, rows)].add(A_block[g])
            rhs = rhs.at[rows].add(-b_block[g] * inlet_row[g])
        # Reaction: node-diagonal blocks, converted from activity to
        # concentration units.
        for i_local in range(n_unk):
            rows = i_local * n_gas + jnp.arange(n_gas)
            M = M.at[jnp.ix_(rows, rows)].add(
                coupling * activity_scale * G_nodes[i_local])
            rhs = rhs.at[rows].add(-coupling * q_nodes[i_local])
        solution = jnp.linalg.solve(M, rhs)
        return solution.reshape(n_unk, n_gas)

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        """Same signature and same field shapes as the transient integrator."""
        def body(carry, inlet_row):
            theta, c, worst = carry
            c_full = jnp.vstack([inlet_row[None, :], c])
            activity = c_full * activity_scale
            theta_new, res = step_surface(theta, activity, k, operators["dt"])
            c_new = solve_gas(theta_new, inlet_row, k)
            return (theta_new, c_new, jnp.maximum(worst, jnp.max(res))), \
                (c_new, theta_new)

        (_, _, worst), (cs, thetas) = jax.lax.scan(body, (theta0, c0, 0.0),
                                                   inlet[1:])
        return (jnp.concatenate([c0[None, ...], cs]),
                jnp.concatenate([theta0[None, ...], thetas]),
                worst)

    gas_index = {name: i for i, name in enumerate(mech.gas)}

    @jax.jit
    def outlet_all(k, inlet, theta0, c0):
        """Outlet MOLE FRACTION of every gas species, ``(n_step, n_gas)``, from ONE
        integration.

        Built once per compiled integrator and exposed as ``outlet.all``. A fitter
        scoring CO and CO2 used to call ``outlet`` twice and integrate the whole
        trajectory twice -- and each call built a fresh ``jax.jit`` wrapper, so it
        re-traced as well. Slicing one array is bit-identical to what the two
        calls returned (the golden test proves it) and costs one trajectory.
        """
        gas, _, _ = integrate(k, inlet, theta0, c0)
        return gas[:, -1, :] / c_total

    def outlet(k, inlet, theta0, c0, species):
        if species not in gas_index:
            raise ValueError(
                f"{species!r} is not a gas species of this mechanism "
                f"{list(mech.gas)}"
            )
        column = gas_index[species]

        return outlet_all(k, inlet, theta0, c0)[:, column]

    outlet.all = outlet_all
    return integrate, outlet


def compile_axial_lincn_integrator(mech, bed: Bed, grid: AxialGrid,
                                   operators: dict,
                                   rate_basis: str = "per-catalyst-mass"):
    """Transient gas stepped as ONE LINEAR Crank-Nicolson solve per step.

    The measured verdict on the full quasi-steady-gas reduction
    (`compile_axial_qss_integrator`) is that it is too crude for this data: the
    bed's holdup reaches the record as a PHASE shift -- the tracer
    reconstruction itself displaces the inlet by one residence time -- and a
    band-limit argument about amplitudes does not license deleting a delay.
    Its errors are dt-independent (tens of percent of range on the fitted
    channels), and the tests keep that verdict honest.

    What the linearity insight does buy is this integrator. At fixed coverages
    every rate is affine in the gas activities (`gas_affine_terms`), so gas
    transport AND reaction can be advanced together, fully implicitly, as one
    linear solve -- no Newton in the gas, no splitting error between transport
    and gas-phase reaction, and, decisively, NO COURANT BOUND: the 2 ms
    timestep of the Strang integrator exists only because its expansion
    correction is explicit at the full velocity. Here the only explicit
    advective piece is the expansion DEVIATION (about 7% of the velocity, whose
    own stability bound is ~35 ms at 21 nodes), so the timestep is set by
    accuracy at the gas timescale -- 8-15 ms -- rather than by stability at
    2 ms. Same fields, same interface, ~4-7x fewer steps.

    Scheme per step: coverages first (the existing node-local L-stable backward
    Euler against the current gas), then the gas by Crank-Nicolson on
    ``eps-folded dC/dt = A c + b c_in + kappa (q + G a) + expansion(c_lagged)``
    with q, G at the NEW coverages and the expansion term lagged one step. The
    per-step linear system is small and dense ((n_nodes-1) x n_gas square);
    factoring it each step is what buying out the Courant bound costs.
    """
    import jax
    import jax.numpy as jnp

    if rate_basis not in RATE_BASES:
        raise ValueError(
            f"rate_basis {rate_basis!r} is not implemented; this spoke implements "
            f"{list(RATE_BASES)}"
        )
    dtheta_dt, _rates = compile_rhs(mech)
    affine = gas_affine_terms(mech)
    n_gas = len(mech.gas)
    n_unk = grid.n_nodes - 1
    site_density = bed.site_density_mol_per_kg
    surface_divisor = site_density if rate_basis == "per-catalyst-mass" else 1.0
    coupling = bed.bulk_density_kg_per_m3 / bed.void_fraction
    if rate_basis == "per-site":
        coupling = coupling * site_density
    c_total = operators["concentration_total"]
    dt = operators["dt"]

    basis = mech.activity_basis
    if basis == "mole_fraction":
        activity_scale = 1.0 / c_total
    elif basis == "partial_pressure":
        activity_scale = mech.gas_constant * operators["temperature_K"]
    elif basis == "concentration":
        activity_scale = 1.0
    else:
        raise ValueError(f"activity_basis {basis!r} is not implemented")

    steady = [transport_matrix(float(d), operators["superficial_velocity"],
                               grid, bed.length_m, bed.void_fraction)
              for d in operators["dispersion"]]
    size = n_unk * n_gas
    # The species-diagonal transport operator, assembled once on the stacked
    # (node-major, species-minor) unknown ordering.
    A_full = np.zeros((size, size))
    b_full = np.zeros((size, n_gas))
    for g, (A_g, b_g) in enumerate(steady):
        rows = np.arange(n_unk) * n_gas + g
        A_full[np.ix_(rows, rows)] = A_g
        b_full[rows, g] = b_g
    A_full = jnp.asarray(A_full)
    b_full = jnp.asarray(b_full)
    identity = jnp.eye(size)

    # Expansion-deviation machinery, lagged: identical physics to the Strang
    # integrator's explicit correction, evaluated at the previous step's field.
    G_grad = operators["gradient"]
    void = operators["void_fraction"]
    us0 = operators["superficial_velocity"]
    inert_feed = operators["inert_feed_fraction"]
    f_inj = operators["injector_fraction"]
    weight = jnp.asarray([
        (1.0 / f_inj) if name == operators["injector_species"] else 1.0
        for name in mech.gas
    ])

    def expansion(c_full):
        non_inert = c_full @ weight
        inert_local = c_total - non_inert
        u_local = us0 * c_total * inert_feed / inert_local
        grad_c = G_grad @ c_full
        grad_total = G_grad @ non_inert
        u_in = u_local[1:]
        drift = -(u_in - us0)[:, None] / void * grad_c
        expand = -(c_full[1:] / void) * (u_in / inert_local[1:]
                                         * grad_total)[:, None]
        return drift + expand

    def surface_rhs(theta, activity, k):
        return dtheta_dt(theta, activity, k) / surface_divisor

    step_surface = jax.vmap(_make_step(surface_rhs, AXIAL_NEWTON_BUDGET), in_axes=(0, 0, None, None))
    affine_nodes = jax.vmap(affine, in_axes=(0, None))

    @jax.jit
    def integrate(k, inlet, theta0, c0):
        def body(carry, scanned):
            theta, c, worst = carry
            inlet_now, inlet_next = scanned
            c_full = jnp.vstack([inlet_now[None, :], c])
            activity = c_full * activity_scale
            theta_new, res = step_surface(theta, activity, k, dt)
            worst = jnp.maximum(worst, jnp.max(res))

            q_nodes, G_nodes = affine_nodes(theta_new[1:], k)
            reaction = jnp.zeros((size, size))
            q_flat = jnp.zeros(size)
            for i_local in range(n_unk):
                rows = i_local * n_gas + jnp.arange(n_gas)
                reaction = reaction.at[jnp.ix_(rows, rows)].add(
                    coupling * activity_scale * G_nodes[i_local])
                q_flat = q_flat.at[rows].add(coupling * q_nodes[i_local])
            M = A_full + reaction

            inlet_mid = 0.5 * (inlet_now + inlet_next)
            constant = b_full @ inlet_mid + q_flat \
                + expansion(c_full).reshape(size)
            c_flat = c.reshape(size)
            right = (identity + 0.5 * dt * M) @ c_flat + dt * constant
            c_new = jnp.linalg.solve(identity - 0.5 * dt * M, right)
            c_new = c_new.reshape(n_unk, n_gas)
            return (theta_new, c_new, worst), (c_new, theta_new)

        scanned = (inlet[:-1], inlet[1:])
        (_, _, worst), (cs, thetas) = jax.lax.scan(body, (theta0, c0, 0.0),
                                                   scanned)
        return (jnp.concatenate([c0[None, ...], cs]),
                jnp.concatenate([theta0[None, ...], thetas]),
                worst)

    gas_index = {name: i for i, name in enumerate(mech.gas)}

    @jax.jit
    def outlet_all(k, inlet, theta0, c0):
        """Outlet MOLE FRACTION of every gas species, ``(n_step, n_gas)``, from ONE
        integration.

        Built once per compiled integrator and exposed as ``outlet.all``. A fitter
        scoring CO and CO2 used to call ``outlet`` twice and integrate the whole
        trajectory twice -- and each call built a fresh ``jax.jit`` wrapper, so it
        re-traced as well. Slicing one array is bit-identical to what the two
        calls returned (the golden test proves it) and costs one trajectory.
        """
        gas, _, _ = integrate(k, inlet, theta0, c0)
        return gas[:, -1, :] / c_total

    def outlet(k, inlet, theta0, c0, species):
        if species not in gas_index:
            raise ValueError(
                f"{species!r} is not a gas species of this mechanism "
                f"{list(mech.gas)}"
            )
        column = gas_index[species]

        return outlet_all(k, inlet, theta0, c0)[:, column]

    outlet.all = outlet_all
    return integrate, outlet
