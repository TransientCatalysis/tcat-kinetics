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

Everything stays inside `lax.scan` with a fixed step because `fit.py`,
`campaign.py` and `design.py` all take `jax.jacfwd` straight through the trajectory,
and the exact sensitivities are the main thing this implementation has over the
reference. The node-local Newton solve may stop at convergence
(`backward-euler-gated-20x20`, `SURFACE_STEPS`) without breaking that: its tangent
is the implicit-function-theorem solve at the returned root, never the unrolled
iterations, so how many iterations reached the root does not enter a derivative.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import jax
import jax.numpy as jnp
import numpy as np

from . import boltzmann as _boltzmann
from . import transport as _tr
from .integrate import (AXIAL_NEWTON_BUDGET, GATED_POLISH_TOL, GATED_PROJECTED_TOL,
                        _make_step, compile_rhs)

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
#: `convective` keeps the upwind outflow and is the defensible one, and the DEFAULT
#: for a specification that names no closure: a spec that wants the reference's
#: discretisation says `outlet: psu`. The difference is measured, not argued: see
#: tests/test_axial.py.
OUTLET_CLOSURES = ("psu", "convective")
DEFAULT_OUTLET = "convective"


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
    outlet: str = DEFAULT_OUTLET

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
                    injector_species: str | None = None,
                    carrier_mol_frac: dict | None = None):
    """Everything about the bed that does not depend on a fitted constant.

    ``carrier_mol_frac`` is the composition of the steady stream alone -- what the
    reactor is fed with the injector valve shut. Only `bed_start="carrier"` reads it;
    mechanism gases it does not name are absent from it.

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
        "carrier_mol_frac": (None if carrier_mol_frac is None else
                             np.array([float(carrier_mol_frac.get(s, 0.0)) for s in species])),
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
#: The velocity mode for a specification that names none. `psu-variable` is a
#: physical model (the total flow does change with the pulse), not the reference's
#: non-conservative outlet cell, and `frozen` removes most of the oxygen response.
DEFAULT_VELOCITY = "psu-variable"

#: What one unit of rate means, and therefore the units of every constant.
#:
#: `per-catalyst-mass` is the reference implementation's convention: rates in
#: mol/(kg s), coverages evolving as r/Ct. `per-site` makes the rates turnover
#: frequencies -- coverages evolve as r directly, and the measured site density
#: moves into the gas-coupling factor. The physics is identical; what changes is
#: which numbers the optimiser sees, and per-site makes them UNIT-IDENTICAL to the
#: differential treatment's, so the two reactors can be compared by subtraction.
RATE_BASES = ("per-catalyst-mass", "per-site")

#: The node-local surface solve, by the solver name a bed artifact is minted under:
#: name -> ((projected, polish) iteration caps, (projected, polish) exit
#: tolerances or None to run to the caps). Each entry is a different computation,
#: so its numbers are constants of the name, never knobs.
#:
#: `backward-euler-damped` is the bed's original solve, 6 projected + 6 damped
#: polish iterations always run to the end (`integrate.AXIAL_NEWTON_BUDGET`). It is
#: kept bit for bit: every axial artifact so far is minted under it.
#:
#: `backward-euler-gated-20x20` (2026-12-18, tcat-kinetics#7) is the same backward-
#: Euler step with each phase stopped once it has converged, at most 20 + 20, with
#: the exit tolerances of the gradientless `sdirk2-gated-20x40`. The 6 + 6 budget
#: runs out as `dt` shrinks: on the example bed's synthetic stress case at
#: 0.094 ms one node's local solve was left at a defect of 3.7e-4 that three more
#: iterations take below 5e-17 (Gabriel, tcat-kinetics#7), and the measured case in
#: #7 failed the same way at the same step while its outlet had stopped moving.
#: So the certificate was right that those solves had not converged; the
#: budget was too small to finish them. Converged steps cost what they did
#: before, since a gated phase exits as soon as its residual is under tolerance.
SURFACE_STEPS = {
    "backward-euler-damped": (AXIAL_NEWTON_BUDGET, None),
    "backward-euler-gated-20x20": ((20, 20), (GATED_PROJECTED_TOL, GATED_POLISH_TOL)),
}
DEFAULT_SURFACE_STEP = "backward-euler-damped"

#: What the bed holds when the integration begins (`compile_axial_integrator`'s
#: `bed_start`). Part of what a fit computes: the start changes the trajectory, so
#: a caller that hashes a solver name or parameter must map it to one value here.
#:
#: `clean`: no gas anywhere and a bare surface, then the measured inlet is switched
#: on. The reference's convention, and the default. Its first feed front enters an
#: empty tube, which is the sharpest front a run ever sees: `upwind2`/`centred`
#: transport undershoots it, the surface solve is then fed a negative gas activity,
#: and every certificate failure of tcat-kinetics#7's real-data sweep that was not a
#: Newton budget lived in that first half second.
#:
#: `carrier`: the bed as a reactor that has run on its CARRIER stream alone for a
#: long time -- the injector valve shut, which is what precedes a recorded PRBS run.
#: The gas is the carrier composition (`build_operators`' ``carrier_mol_frac``,
#: declared by the run, never read off the reconstructed inlet) at every node. The
#: surface is the equilibrium of the reversible steps under that gas -- the Boltzmann
#: coverages of `boltzmann.equilibrium_guess`, which a carrier that drives no net
#: reaction makes EXACT -- or, where it is not exact, a hold of `CARRIER_HOLD_STEPS`
#: backward-Euler steps from it, from the run's `dt`, each `CARRIER_HOLD_GROWTH`
#: times the last, under a PROJECTED-ONLY Newton (`CARRIER_HOLD_BUDGET`), so no hold
#: iterate leaves the simplex: whichever of the two has the smaller start residual.
#: That residual -- the surface rate and the gas source, each as its change over one
#: transit of the bed, and any distance of the coverages outside the simplex -- joins
#: the certificate: a carrier that reacts, or a start that is not physical, is
#: refused rather than started from.
#:
#: `feed` (contract 0.14.0, withdrawn the same day) started from the first
#: RECONSTRUCTED inlet row. Measured rows carry trace CO from the tracer shift, under
#: which uniform gas is no steady state, and its unprojected hold could reach a root
#: outside the simplex (O2* -7e-6, O* 1.000008). Both are why the start is now the
#: declared carrier, from the closed-form equilibrium.
BED_STARTS = ("clean", "carrier")
DEFAULT_BED_START = "clean"
#: The carrier hold's constants. Part of what `carrier` means, never knobs: 48
#: doublings from a 1 ms step reach ~1e11 s, past any relaxation a surface has; the
#: budget is 20 projected Newton iterations and no unprojected polish, whatever
#: `surface_step` the run then marches with, so `carrier` names one state under either.
CARRIER_HOLD_STEPS = 48
CARRIER_HOLD_GROWTH = 2.0
CARRIER_HOLD_BUDGET = (20, 0)


def compile_axial_integrator(mech, bed: Bed, grid: AxialGrid, operators: dict,
                             velocity: str = "psu-variable",
                             rate_basis: str = "per-catalyst-mass",
                             surface_step: str = DEFAULT_SURFACE_STEP,
                             bed_start: str = DEFAULT_BED_START):
    """Compile ``(integrate, outlet)`` for one mechanism on one bed.

    `bed_start` names what the bed holds when the run begins (`BED_STARTS`). Under
    `carrier` neither ``theta0`` nor ``c0`` is read: the gas is the operators'
    ``carrier_mol_frac`` at every node and the surface its polished equilibrium. `integrate.start(k, inlet,
    theta0, c0)` returns the ``(theta, c, residual)`` the run begins from, and the
    residual is folded into every certificate.

    `surface_step` names the node-local Newton solve (`SURFACE_STEPS`); it is part
    of the bed solver's identity, so a caller that hashes a solver name must map
    that name to exactly one value here.

    `integrate.feasibility(k, inlet, theta0, c0)` re-runs the same trajectory and
    reports, per step, how far it leaves the physical region after each split
    stage (see its docstring). It is a diagnostic, not part of the certificate: the Newton
    certificate says the equations were solved, and this says whether the state
    they were solved at is a state of the chemistry.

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
    if surface_step not in SURFACE_STEPS:
        raise ValueError(
            f"surface_step {surface_step!r} is not implemented; this spoke implements "
            f"{list(SURFACE_STEPS)}"
        )
    if bed_start == "carrier" and operators.get("carrier_mol_frac") is None:
        raise ValueError(
            "bed_start 'carrier' needs the carrier stream's composition: pass "
            "carrier_mol_frac to build_operators (the run declares it)")
    if bed_start not in BED_STARTS:
        raise ValueError(
            f"bed_start {bed_start!r} is not implemented; this spoke implements "
            f"{list(BED_STARTS)}"
        )
    from .mechanism import require_single_site

    # The node-local solve projects onto ONE simplex (`_make_step`'s default),
    # and the bed has no multi-site golden: refused until both exist.
    require_single_site(mech, "the axial bed (compile_axial_integrator)")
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

    budget, gate = SURFACE_STEPS[surface_step]
    step_surface = jax.vmap(_make_step(surface_rhs, budget, gate), in_axes=(0, 0, None, None))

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

    #: The gas residence time of the bed at the feed velocity, s.
    transit = bed.length_m * void / us0
    if bed_start == "carrier":
        carrier_c = jnp.asarray(operators["carrier_mol_frac"] * c_total)
        present = [name for name, y in zip(mech.gas, operators["carrier_mol_frac"]) if y > 0]
        equilibrium, _info = _boltzmann.equilibrium_guess(mech, present)
        hold_step = _make_step(surface_rhs, CARRIER_HOLD_BUDGET, None)

    def start(k, inlet, theta0, c0):
        """``(theta, c, residual)`` the run begins from (`BED_STARTS`)."""
        if bed_start == "clean":
            return theta0, c0, jnp.asarray(0.0)
        activity = to_activity(carrier_c)

        def hold(carry, _):
            theta, h = carry
            theta, _res = hold_step(theta, activity, k, h)
            return (theta, h * CARRIER_HOLD_GROWTH), None

        def residual(theta):
            # The start's certificate: how far the coverages, and the gas as a mole
            # fraction, would move over ONE TRANSIT of the bed at that state -- zero
            # exactly at a steady state of the bed with uniform gas, and measured
            # over the transit, not a run step, so no step size hides a reactive
            # carrier -- and how far the state sits outside the simplex.
            surface_res = transit * jnp.max(jnp.abs(surface_rhs(theta, activity, k)))
            gas_res = (transit * coupling
                       * jnp.max(jnp.abs(rates(theta, activity, k) @ nu)) / c_total)
            outside = jnp.maximum(jnp.max(-theta), jnp.sum(theta) - 1.0)
            return jnp.maximum(jnp.maximum(surface_res, gas_res), jnp.maximum(outside, 0.0))

        guess = equilibrium(k, activity)
        (held, _), _ = jax.lax.scan(hold, (guess, dt), None, length=CARRIER_HOLD_STEPS)
        # The better of the two, by the certificate itself. Under a carrier that
        # drives no net reaction the equilibrium IS the steady state, and the hold's
        # long backward-Euler steps can only lose it: with a reverse constant near
        # 1e17 (a weakly bound O* fitted unbounded) the Newton matrix at h ~ 1e11 s
        # is conditioned past double precision and walked the exact equilibrium to
        # a residual of 3e4. The hold earns its place where the guess is not the
        # steady state (rows that leave a species undetermined, a carrier that
        # reacts), and there it is kept.
        r_guess, r_held = residual(guess), residual(held)
        theta = jnp.where(r_held < r_guess, held, guess)
        return (jnp.tile(theta[None, :], (grid.n_nodes, 1)),
                jnp.tile(carrier_c[None, :], (n_unk, 1)),
                jnp.minimum(r_guess, r_held))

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
        theta0, c0, worst0 = start(k, inlet, theta0, c0)
        mid = 0.5 * (inlet[1:] + inlet[:-1])

        def body(carry, inlet_mid):
            c, theta, worst = advance(k, carry, inlet_mid)
            return (c, theta, worst), (c, theta)

        (_, _, worst), (cs, thetas) = jax.lax.scan(body, (c0, theta0, worst0), mid)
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
        theta0, c0, worst0 = start(k, inlet, theta0, c0)
        mid = 0.5 * (inlet[1:] + inlet[:-1])

        def body(carry, inlet_mid):
            c, theta, worst = advance(k, carry, inlet_mid)
            return (c, theta, worst), c[-1]

        (_, _, worst), last = jax.lax.scan(body, (c0, theta0, worst0), mid)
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

    def worst_outside(c, theta):
        """(most negative gas mole fraction, most negative coverage, largest
        coverage sum above one) of one state; each is 0 when the state is
        physical, so a max over a trajectory is 0 exactly when every state was."""
        return (jnp.maximum(0.0, -jnp.min(c) / c_total),
                jnp.maximum(0.0, -jnp.min(theta)),
                jnp.maximum(0.0, jnp.max(jnp.sum(theta, axis=-1)) - 1.0))

    @jax.jit
    def feasibility(k, inlet, theta0, c0):
        """How far the trajectory leaves the physical region, step by step.

        Replays `advance` stage by stage -- the same functions in the same order,
        so the states are the ones `integrate` visits -- and returns four arrays of
        one value per step (aligned with `inlet[1:]`, the states `integrate`
        returns after row 0), each the worst excursion over the bed's nodes:

        - ``gas_after_transport``: most negative gas mole fraction after either
          transport half. A non-monotone stencil (`upwind2`, `centred`) under-
          shoots at a sharp front, and from a clean bed the first feed front is
          as sharp as it gets.
        - ``gas_after_reaction`` / ``surface_after_reaction``: the same for the
          gas and the coverages after the reaction step. A negative gas activity
          fed to the surface solve can give a converged root with negative
          coverages, and the Newton certificate passes it, because it IS a root
          of the discrete equations -- and not the only one: on the synthetic
          stress case of tcat-kinetics#7 the two `SURFACE_STEPS` certified
          different roots (coverage minima -0.37 and -0.12) at the same step.
        - ``surface_sum_excess``: largest coverage sum above one.

        Every value is 0 on a physical state. Per step, not a single maximum,
        because where it happens decides what it means: on the invented golden
        bed the first front into the clean bed is the worst excursion (gas to
        -0.9% of the total, coverages to -1.4% in the first 0.5 s) while each
        later pulse edge dips about ten times less, so an excursion confined to
        a fit's buffer and one inside its scored window are different findings,
        and the caller is the one that knows the window. Costs one more
        integration.
        """
        theta0, c0, _ = start(k, inlet, theta0, c0)
        mid = 0.5 * (inlet[1:] + inlet[:-1])

        def body(carry, inlet_mid):
            c, theta = carry
            c = transport_half(c, inlet_mid)
            g1, _, _ = worst_outside(c, theta)
            c_full = jnp.vstack([inlet_mid[None, :], c])
            c_full, theta, _ = react(c_full, theta, k)
            g2, s2, sum2 = worst_outside(c_full, theta)
            c = transport_half(c_full[1:], inlet_mid)
            g3, _, _ = worst_outside(c, theta)
            return (c, theta), jnp.stack([jnp.maximum(g1, g3), g2, s2, sum2])

        _, per_step = jax.lax.scan(body, (c0, theta0), mid)
        return dict(zip(("gas_after_transport", "gas_after_reaction",
                         "surface_after_reaction", "surface_sum_excess"), per_step.T))

    integrate.feasibility = feasibility
    integrate.start = jax.jit(start)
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
