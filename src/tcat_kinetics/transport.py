"""Gas transport properties and bed geometry for a packed-bed reactor.

Structure in code, every number from a named correlation -- the same convention
`calibrate.py` follows for the instrument chain, and for the same reason: a
correlation coefficient buried in an expression is invisible to anyone deciding
whether it applies to their bed.

**These functions are the reference implementation's, not a textbook's**: a port of
the transport closures in Penn State's MATLAB reactor model. Where a choice existed,
the reference's is taken, because the comparison is against its fitted constants and a
different dispersion correlation would silently change what "reproduce their fit" means. Where their choice looks questionable it is implemented
and flagged in the docstring rather than quietly improved -- see `axial_dispersion`.

Everything here is plain numpy on scalars and arrays. No JAX, no state: the axial
solver calls these once to build its operator, and the values do not depend on any
fitted parameter, so they never need to be differentiated through.
"""

from __future__ import annotations

import numpy as np

#: Fuller-Schettler-Giddings atomic/molecular diffusion volumes, cm^3/mol.
#: Values as they appear in Penn State's `odefun5step.m`; the He and Ar entries are the
#: monatomic-gas table values, the rest are molecular sums.
DIFFUSION_VOLUME = {
    "He": 2.88,
    "Ar": 16.1,
    "O2": 16.6,
    "CO": 18.9,
    "CO2": 26.9,
}

#: Molar masses, g/mol. Only used inside the Fuller sqrt, so two figures would do;
#: kept exact because the same dict is the obvious place to look them up.
MOLAR_MASS = {
    "He": 4.0,
    "Ar": 40.0,
    "O2": 32.0,
    "CO": 28.0,
    "CO2": 44.0,
}

#: Aluminium density, kg/m^3. The wool is the bed's bulk; the catalyst is 5% of its
#: mass, so this number sets the void fraction more than the catalyst density does.
ALUMINIUM_DENSITY = 2.71e3

#: Tag recorded in provenance so a fit made under one set of correlations is not
#: silently compared with a fit made under another. Bump it when any formula here
#: changes -- not when a docstring does.
SOURCE_TAG = "transport-fuller-wilke-edwards-2026-08-27"

STANDARD_PRESSURE_PA = 101325.0


def binary_diffusivity(a: str, b: str, temperature_K: float,
                       pressure_Pa: float) -> float:
    """Fuller-Schettler-Giddings binary diffusivity, m^2/s.

    The cgs form (D in cm^2/s, P in atm) with a 1e-4 conversion at the end, which is
    how the correlation is published and how the reference codes it. Writing it in SI directly
    would fold the 1e-3 and the 1e-4 into one opaque prefactor.
    """
    for name in (a, b):
        if name not in DIFFUSION_VOLUME:
            raise KeyError(
                f"no Fuller diffusion volume for {name!r}; known species are "
                f"{sorted(DIFFUSION_VOLUME)}"
            )
    inv_mass = 1.0 / MOLAR_MASS[a] + 1.0 / MOLAR_MASS[b]
    volume_term = (DIFFUSION_VOLUME[a] ** (1 / 3) + DIFFUSION_VOLUME[b] ** (1 / 3)) ** 2
    p_atm = pressure_Pa / STANDARD_PRESSURE_PA
    return 1e-3 * temperature_K ** 1.75 * np.sqrt(inv_mass) / p_atm / volume_term * 1e-4


def binary_diffusivity_matrix(species, temperature_K: float,
                              pressure_Pa: float) -> np.ndarray:
    """Symmetric (n, n) matrix of binary diffusivities, m^2/s. Diagonal is inf.

    Self-diffusion is never used -- the Wilke rule sums over j != i -- and inf on the
    diagonal makes that structural rather than something the caller has to remember
    to skip.
    """
    names = list(species)
    n = len(names)
    d = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            value = binary_diffusivity(names[i], names[j], temperature_K, pressure_Pa)
            d[i, j] = d[j, i] = value
    return d


def wilke_mixture_diffusivity(mole_fractions: np.ndarray,
                              binary: np.ndarray) -> np.ndarray:
    """Effective diffusivity of each species into the mixture, m^2/s.

    Wilke's rule, ``D_i,m = (1 - y_i) / sum_{j != i} y_j / D_ij``.

    `mole_fractions` may be (n_species,) or (..., n_species); the trailing axis is
    species. The axial solver evaluates this per node, so the vectorised form is the
    common case, not a convenience.
    """
    y = np.asarray(mole_fractions, dtype=float)
    if y.shape[-1] != binary.shape[0]:
        raise ValueError(
            f"mole_fractions has {y.shape[-1]} species on its last axis but the "
            f"binary matrix is {binary.shape[0]}x{binary.shape[1]}"
        )
    # inf on the diagonal zeroes the self term without a mask.
    denominator = np.tensordot(y, 1.0 / binary, axes=([-1], [0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1.0 - y) / denominator


def axial_dispersion(molecular: np.ndarray, superficial_velocity: float,
                     particle_diameter: float, void_fraction: float) -> np.ndarray:
    """Axial dispersion coefficient, m^2/s.

    ``D_L = (0.45 + 0.55 eps) D_m + d_p u_s / (2 eps)`` -- a tortuosity-corrected
    molecular term plus a mechanical term at the asymptotic particle Peclet of 2.

    **Note what this is not.** The mechanical term is conventionally written with the
    *interstitial* velocity, ``d_p u_i / 2 = d_p u_s / (2 eps)``, which is what this
    reduces to; the reference writes it as ``2 * 0.5 * (d_p/2) * u_s / eps`` and the two agree.
    On a dilute bed of fine particles in a helium carrier the mechanical term is a
    small fraction of the total -- such a bed's dispersion is almost entirely molecular
    -- so the correlation choice is nearly inert here and would not be on a denser,
    heavier-carrier bed.
    """
    if not 0.0 < void_fraction < 1.0:
        raise ValueError(f"void_fraction must be in (0, 1), got {void_fraction}")
    mechanical = particle_diameter * superficial_velocity / (2.0 * void_fraction)
    return (0.45 + 0.55 * void_fraction) * np.asarray(molecular) + mechanical


def harmonic_mean_particle_diameter(diameters, volumes) -> float:
    """Volume-weighted harmonic mean particle diameter, m.

    The bed is a physical mixture -- 2.2 mg of catalyst dispersed in 44 mg of
    aluminium wool -- and the dispersion correlation takes one d_p. Harmonic weighting
    by volume is the specific-surface-preserving average, which is the right one for
    a term that scales with interfacial transport.
    """
    d = np.asarray(diameters, dtype=float)
    v = np.asarray(volumes, dtype=float)
    if d.shape != v.shape:
        raise ValueError(f"diameters {d.shape} and volumes {v.shape} differ in shape")
    return float(v.sum() / (v / d).sum())


def bed_void_fraction(catalyst_mass_kg: float, catalyst_density: float,
                      diluent_mass_kg: float, diluent_density: float,
                      bed_volume_m3: float) -> float:
    """Void fraction as one minus the solid volume fractions.

    Computed, not assumed. A literal void fraction carried over from a different,
    undiluted bed can differ from the computed number for a diluted one by tens of
    percent. Taking the literal would put the gas holdup out by as much
    and the residence time with it, which is the kind of error that looks like a
    kinetic result.
    """
    solid = (catalyst_mass_kg / catalyst_density
             + diluent_mass_kg / diluent_density) / bed_volume_m3
    void = 1.0 - solid
    if not 0.0 < void < 1.0:
        raise ValueError(
            f"computed void fraction {void:.4f} is not in (0, 1): the solids occupy "
            f"{solid:.4f} of the stated bed volume {bed_volume_m3:.4g} m^3"
        )
    return void


def dilution_velocity(superficial_velocity_feed: float, total_concentration: float,
                      feed_fractions: dict, local_concentrations: dict,
                      injector_fraction: float, injector_species: str) -> np.ndarray:
    """Superficial velocity corrected for the injector pulse, m/s.

    The pulsed stream is 50% CO / 5% Ar in He entering a 20% O2/He carrier, so
    switching the valve changes the *total* molar flow, not just the CO fraction.
    The correction is the ratio of inert (helium) mole fraction at the feed to inert
    mole fraction locally -- helium is conserved, so it fixes the velocity.

    `injector_species` and `injector_fraction` divide out the co-fed tracer: the
    injector delivers CO and Ar together at a fixed ratio, so ``C_CO / f_CO`` is the
    whole injected stream, not just its CO part.
    """
    inert_feed = 1.0
    for name, value in feed_fractions.items():
        inert_feed -= value / injector_fraction if name == injector_species else value
    inert_local = total_concentration
    for name, value in local_concentrations.items():
        inert_local -= value / injector_fraction if name == injector_species else value
    return superficial_velocity_feed * total_concentration * inert_feed / inert_local
