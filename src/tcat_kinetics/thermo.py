"""Gas-phase thermochemistry, and thermodynamic closure of a mechanism.

WHAT CLOSURE NEEDS AND WHAT IT DOES NOT. A step whose reverse constant is
"fixed by thermodynamic closure" needs dG(T) for that step, and the step has
adsorbates in it -- which no gas-phase table describes. The resolution is not
an adsorbate reference: around the closure cycle the adsorbate free energies
CANCEL, so the gas-phase tables pin the overall equilibrium constant while the
fitted equilibrium constants of the other reversible steps carry the adsorbate
thermochemistry implicitly. Concretely: the unconstrained reversible steps form
a linear system whose unknowns are the adsorbate formation free energies; the
fitted K's determine them; the constrained step's dG then follows by state
functions. The adsorbate enthalpies and entropies are therefore FITTED, not
looked up -- `adsorbate_free_energies` solves them back out per run, and
`adsorbate_thermochemistry` regresses dH and dS across a campaign's
temperatures. An independently measured adsorption enthalpy then becomes a
CHECK on the fit (a correlation with an independently measured catalyst
property), not a prerequisite for running it.

TWO GAS-PHASE SOURCES, NOT ONE. A reference network or compilation gives
formation enthalpies at a reference temperature; it does not give absolute
entropies and does not give heat capacities, so it cannot produce dG at
reaction temperature on its own. Since dG = dH - T dS, the Shomate
parameterisation below is half the calculation, not a refinement.

WHERE THE NUMBERS COME FROM, and why not ATcT yet. Every number in `SPECIES`
was read live from the NIST Chemistry WebBook (SRD 69) on 2026-08-25: CODATA
(Cox, Wagman et al. 1984) formation enthalpies and entropies, and the Shomate
coefficient sets with their stated temperature ranges. ATcT is the intended
upgrade -- its network solve gives mutually consistent values with smaller
uncertainties -- but atct.anl.gov sits behind an interactive browser challenge,
so its values must be transcribed by a person; numbers recalled from memory do
not go in this file. The CODATA-vs-ATcT difference for these three species is
below 0.05 kJ/mol, i.e. ~1% in K at these temperatures, against fitted rate
constants uncertain by decades. When ATcT values are transcribed, change
`SOURCE_TAG`: the tag is checked against the specification's constraint
`source` string, so a closure computed from different numbers cannot silently
share an artifact id with this one.

THE CONSISTENCY RULE the module encodes rather than documents: enthalpy
anchors and thermal functions are combined as dG(T) = sum nu * [dfH(298.15) +
(H(T)-H(298.15))] - T * sum nu * S(T), with the increments and entropies for
EVERY species from the same Shomate source. Pairing one source's 298 K
enthalpies with another's entropies mixes two thermal treatments, and the
residual looks exactly like a modelling error.

GRADUATION PATH. These numbers belong in a reference artifact with its own id
and uncertainties, like a cracking pattern -- they are revised independently of
everything that cites them. In this prototype they are code so the closure can
exist at all; the thermochemistry capability registry records the plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Appears in the specification's `constraint.source`. See module docstring.
SOURCE_TAG = "gas-thermo-codata-shomate-2026-08-25"

#: Standard pressure for K_p (Pa). CODATA/NIST tabulate at 1 bar.
STANDARD_PRESSURE_PA = 1.0e5

#: Default reactor pressure (Pa): the PRBS reactor this was written for runs at ambient.
AMBIENT_PRESSURE_PA = 101325.0

T_REF = 298.15
LN10 = float(np.log(10.0))

#: All values read live from the NIST Chemistry WebBook (SRD 69), 2026-08-25.
#: Enthalpies/entropies: CODATA (Cox, Wagman et al., 1984). Shomate: Chase 1998.
#: `s298` is CODATA and exists ONLY as a self-check on the Shomate fit -- the
#: computation always uses the Shomate S(T), including at 298.15 K, so that one
#: source supplies every thermal function (see the consistency rule above).
SPECIES = {
    "CO": {
        "formation_enthalpy_kJ": -110.53, "formation_enthalpy_sigma_kJ": 0.17,
        "s298": 197.660, "s298_sigma": 0.004,
        "shomate": [{"t_low_K": 298.0, "t_high_K": 1300.0,
                     "A": 25.56759, "B": 6.096130, "C": 4.054656,
                     "D": -2.671301, "E": 0.131021, "F": -118.0089,
                     "G": 227.3665, "H": -110.5271}],
    },
    "O2": {
        "formation_enthalpy_kJ": 0.0, "formation_enthalpy_sigma_kJ": 0.0,
        "s298": 205.152, "s298_sigma": 0.005,
        "shomate": [{"t_low_K": 100.0, "t_high_K": 700.0,
                     "A": 31.32234, "B": -20.23531, "C": 57.86644,
                     "D": -36.50624, "E": -0.007374, "F": -8.903471,
                     "G": 246.7945, "H": 0.0}],
    },
    "CO2": {
        "formation_enthalpy_kJ": -393.51, "formation_enthalpy_sigma_kJ": 0.13,
        "s298": 213.785, "s298_sigma": 0.010,
        "shomate": [{"t_low_K": 298.0, "t_high_K": 1200.0,
                     "A": 24.99735, "B": 55.18696, "C": -33.69137,
                     "D": 7.948387, "E": -0.136638, "F": -403.6075,
                     "G": 228.2431, "H": -393.5224}],
    },
}


# --------------------------------------------------------------------------- #
# Transition-state prefactor anchors
#
# Fitting (log10A, Ea) leaves the prefactor's MAGNITUDE and its temperature
# dependence both free, which is why a 14-decade box is the only statement
# available about it -- and why an optimiser can park a prefactor on that box's
# ceiling at a value transition-state theory forbids. Anchoring the prefactor
# instead and fitting the ENTROPY of activation says the same thing in
# coordinates where the physics is expressible:
#
#     k(T) = A_anchor(T) * exp(dS#/R) * exp(-dH#/RT)
#
# dS# = 0 is then textbook TST, and a sign constraint on dS# is a physical
# statement rather than a numerical guardrail.
# --------------------------------------------------------------------------- #

#: Boltzmann and Planck constants (CODATA 2018, exact SI definitions).
BOLTZMANN_J_PER_K = 1.380649e-23
PLANCK_J_S = 6.62607015e-34
ATOMIC_MASS_KG = 1.66053906660e-27

#: Molar masses (g/mol) of the gas species this module tabulates.
MOLAR_MASS = {"CO": 28.0101, "O2": 31.9988, "CO2": 44.0095, "Ar": 39.948,
              "He": 4.002602}

#: Area per active site, m^2. **The one assumption in the adsorption anchor**,
#: and it is declared rather than computed because nothing in the record
#: measures it: the manifest gives a site density per unit MASS, and converting
#: that to a density per unit AREA needs a specific surface area this campaign
#: never reported. 1e-19 m^2 is ~10 A^2, the conventional single-site area, and
#: it is what puts the collision-limited ceiling near 10^8 on the tree's own
#: rate basis. A specification may override it; the value it used is
#: part of what its fit means, so it is recorded in the spec rather than here.
SITE_AREA_M2 = 1.0e-19


def eyring_prefactor_log10(temperature_K: float) -> float:
    """log10(kT/h): the transition-state prefactor for a SURFACE step, per second.

    Exact given the temperature -- no assumption, no fitted content. 10^12.98 at
    459 K, which is the ceiling this project's bounds work already argued for
    every surface elementary step; that ceiling IS this anchor at dS# = 0.
    """
    return float(np.log10(BOLTZMANN_J_PER_K * float(temperature_K) / PLANCK_J_S))


def collision_prefactor_log10(species: str, temperature_K: float, *,
                              pressure_Pa: float = AMBIENT_PRESSURE_PA,
                              site_area_m2: float = SITE_AREA_M2) -> float:
    """log10 of the collision-limited adsorption prefactor for `species`.

    Per site, per unit MOLE FRACTION, per second -- the basis these constants
    use. The impingement flux at unit sticking is ``P / sqrt(2 pi m kT)`` per
    unit area per unit mole fraction (Hertz-Knudsen); multiplying by the area
    per site gives a per-site rate.

    Its temperature dependence is exactly ``T^-1/2`` at fixed pressure, which
    is the half of this the Arrhenius parameterisation could not express: there,
    a fitted constant prefactor absorbs whatever the true T-dependence is and
    reports the residue as a barrier.
    """
    if species not in MOLAR_MASS:
        raise KeyError(
            f"no molar mass for {species!r}; this module tabulates "
            f"{sorted(MOLAR_MASS)} and the collision anchor needs the mass")
    mass_kg = MOLAR_MASS[species] * 1.0e-3 / 6.02214076e23
    flux = float(pressure_Pa) / np.sqrt(
        2.0 * np.pi * mass_kg * BOLTZMANN_J_PER_K * float(temperature_K))
    return float(np.log10(flux * float(site_area_m2)))


def _coefficients(species: str, temperature_K: float) -> dict:
    """The Shomate set covering this temperature. REFUSES to extrapolate.

    Shomate coefficients are fitted per interval and extrapolation past an
    interval boundary is silent and wrong -- the polynomial keeps returning
    plausible numbers. CO-oxidation temperatures sit comfortably
    inside every range here; propane ODH temperatures may not, which is exactly
    when this refusal earns its keep.
    """
    if species not in SPECIES:
        raise ValueError(
            f"no thermochemistry for {species!r}; this module carries "
            f"{sorted(SPECIES)} ({SOURCE_TAG})"
        )
    for c in SPECIES[species]["shomate"]:
        if c["t_low_K"] <= temperature_K <= c["t_high_K"]:
            return c
    ranges = [(c["t_low_K"], c["t_high_K"]) for c in SPECIES[species]["shomate"]]
    raise ValueError(
        f"{species}: no Shomate range covers {temperature_K:.1f} K (have {ranges}). "
        "Refusing to extrapolate -- fit coefficients keep returning plausible "
        "numbers outside their range, silently."
    )


def enthalpy_increment(species: str, temperature_K: float) -> float:
    """H(T) - H(298.15) in J/mol, from the Shomate parameterisation."""
    c = _coefficients(species, temperature_K)
    t = temperature_K / 1000.0
    kj = (c["A"] * t + c["B"] * t**2 / 2 + c["C"] * t**3 / 3
          + c["D"] * t**4 / 4 - c["E"] / t + c["F"] - c["H"])
    return kj * 1000.0


def entropy(species: str, temperature_K: float) -> float:
    """Absolute standard entropy S(T) in J/mol/K at 1 bar."""
    c = _coefficients(species, temperature_K)
    t = temperature_K / 1000.0
    return (c["A"] * np.log(t) + c["B"] * t + c["C"] * t**2 / 2
            + c["D"] * t**3 / 3 - c["E"] / (2 * t**2) + c["G"])


def gas_gibbs(species: str, temperature_K: float) -> float:
    """dfH(298.15) + [H(T)-H(298.15)] - T*S(T), in J/mol.

    Not an absolute Gibbs energy -- the element reference terms are missing.
    That is deliberate and safe: every elementary step is element-balanced (the
    standard's schema and discopt both check it), so the references cancel in
    every step dG and every cycle this module ever evaluates.
    """
    if species not in SPECIES:
        raise ValueError(
            f"no thermochemistry for {species!r}; this module carries "
            f"{sorted(SPECIES)} ({SOURCE_TAG})"
        )
    data = SPECIES[species]
    return (data["formation_enthalpy_kJ"] * 1000.0
            + enthalpy_increment(species, temperature_K)
            - temperature_K * entropy(species, temperature_K))


def gas_gibbs_sigma(species: str, temperature_K: float) -> float:
    """One-sigma uncertainty on `gas_gibbs`, J/mol.

    Formation-enthalpy and entropy uncertainties combined in quadrature. The
    Shomate FIT error is not included because NIST does not state it; at these
    temperatures it is bounded by the S(298.15) self-check the tests run.
    """
    data = SPECIES[species]
    return float(np.hypot(data["formation_enthalpy_sigma_kJ"] * 1000.0,
                          temperature_K * data["s298_sigma"]))


def reaction_gibbs(stoichiometry: dict, temperature_K: float) -> tuple[float, float]:
    """(dG, sigma) in J/mol for a gas-phase reaction, e.g. {"CO": -1, "O2": -0.5, "CO2": 1}."""
    value = sum(nu * gas_gibbs(s, temperature_K) for s, nu in stoichiometry.items())
    sigma = float(np.sqrt(sum(
        (nu * gas_gibbs_sigma(s, temperature_K)) ** 2
        for s, nu in stoichiometry.items())))
    return float(value), sigma


# ------------------------------------------------------------------ closure


@dataclass(frozen=True)
class ClosureMap:
    """The compile-time structure of a mechanism's thermodynamic closure.

    Everything the derived constants need, reduced to one affine map: the
    derived log10 reverse constants are `offsets + weights @ log10(k_free)`.
    Affine because the adsorbate solve is linear in the log-K's, which is also
    what makes the delta-method uncertainty on a derived constant exact rather
    than approximate.

    `sigma_tables_log10` is the table-only contribution (decades): the part of
    the derived constant's uncertainty that no amount of kinetic data can
    shrink, kept separate from the fit's contribution so a report can say which
    is binding.
    """

    derived_names: tuple[str, ...]
    weights: np.ndarray            # (n_derived, n_free)
    offsets: np.ndarray            # (n_derived,)
    sigma_tables_log10: np.ndarray  # (n_derived,)
    adsorbate_transform: np.ndarray  # (n_ads, n_free): G_ads = RT*ln10*(this @ x) + adsorbate_offsets
    adsorbate_offsets: np.ndarray    # (n_ads,) J/mol
    temperature_K: float
    pressure_Pa: float
    source: str

    def extend_log10(self, log10_k_free):
        """Full slot vector (linear space) from free log10 constants. JAX-traceable."""
        import jax.numpy as jnp

        log10_k_free = jnp.asarray(log10_k_free)
        derived = 10.0 ** (jnp.asarray(self.offsets)
                           + jnp.asarray(self.weights) @ log10_k_free)
        return jnp.concatenate([10.0 ** log10_k_free, derived])

    def extend(self, k_free):
        """Same, from linear-space free constants."""
        import jax.numpy as jnp

        return self.extend_log10(jnp.log10(jnp.asarray(k_free)))


def _step_gas_terms(step) -> tuple[dict, float]:
    """(gas stoichiometry, gas mole-number change) of one elementary step."""
    stoich: dict[str, float] = {}
    delta_nu = 0.0
    if step["gas_reactant"] is not None:
        stoich[step["gas_reactant"]] = stoich.get(step["gas_reactant"], 0.0) - 1.0
        delta_nu -= 1.0
    if step["gas_product"] is not None:
        stoich[step["gas_product"]] = stoich.get(step["gas_product"], 0.0) + 1.0
        delta_nu += 1.0
    return stoich, delta_nu


def _adsorbate_row(step, n_ads) -> np.ndarray:
    row = np.zeros(n_ads)
    for idx, nu in step["products"].items():
        row[idx] += nu
    for idx, nu in step["reactants"].items():
        row[idx] -= nu
    return row


def closure_map(mech, temperature_K: float, *,
                pressure_Pa: float = AMBIENT_PRESSURE_PA) -> "ClosureMap | None":
    """Build the closure structure for one mechanism at one temperature.

    Returns None when the mechanism has no thermodynamic_closure step, so
    callers can branch once at compile time rather than per evaluation.

    THE SOLVE. Each unconstrained reversible step relates its fitted K to the
    species free energies; with the bare site as the (cancelling) reference,
    that is one linear equation in the adsorbate formation free energies. The
    system is solved by pseudo-inverse, and the constrained step's adsorbate
    row must be REPRESENTABLE in the row space of that system -- otherwise the
    pseudo-inverse would silently hand back a minimum-norm answer for a
    direction the data never determined, which is the exact failure mode this
    check exists to refuse. Overdetermined is fine (the least-squares solve is
    then itself a consistency test); underdetermined in a direction the closure
    needs is a loud error naming the adsorbates.

    ACTIVITY BASIS. The fitted constants are mole-fraction based at reactor
    pressure; the tables are at 1 bar. K_p = K_x * (P/P0)^dnu per step, applied
    per equation and inverted for the derived constant, so the correction
    cancels around a pressure-balanced cycle and matters only where it should.
    """
    closure_steps = [s for s in mech.steps
                     if s.get("constraint")
                     and s["constraint"]["kind"] == "thermodynamic_closure"]
    if not closure_steps and not mech.derived_terms:
        return None

    source = " / ".join(
        sorted({s["constraint"].get("source") or "" for s in closure_steps}))
    if closure_steps and SOURCE_TAG not in source:
        raise ValueError(
            f"{mech.spec_id}: the thermodynamic_closure constraint names "
            f"{source!r} as its source, but this module computes from "
            f"{SOURCE_TAG!r}. A closure whose thermochemistry does not match its "
            "declaration would put two computations on one artifact id -- update "
            "the specification's constraint.source or use matching data."
        )

    if mech.activity_basis != "mole_fraction":
        raise ValueError(
            f"{mech.spec_id}: closure is implemented for activity_basis "
            f"'mole_fraction', not {mech.activity_basis!r}"
        )

    R = mech.gas_constant
    RT = R * temperature_K
    log10_pressure_ratio = float(np.log10(pressure_Pa / STANDARD_PRESSURE_PA))
    n_ads = len(mech.adsorbates)
    n_free = mech.n_constants

    # One equation per unconstrained reversible step:
    #   A @ G_ads = -RT*ln10*(L @ x) - c
    # with x the free log10 constants, L the (fwd - rev) selector, and c the
    # gas free-energy and pressure-basis terms.
    rows_a, rows_l, offsets_c, sigmas_c, equation_steps = [], [], [], [], []
    for step in mech.steps:
        if step["equilibrium_index"] is not None and step["equilibrium_index"] < n_free:
            # A quasi-equilibrated step with a FREE K: one equation, selector +1
            # on the K slot (log10 K is the fitted quantity itself).
            selector = np.zeros(n_free)
            selector[step["equilibrium_index"]] = 1.0
        elif (step["reversible"] and step["reverse_index"] is not None
              and step["reverse_index"] < n_free):
            # A species limit's REFERENCE term has no constant: it is the unit of
            # the scaled coverage, log10 = 0 in the child's units. The scaled
            # constants satisfy the same equations with the vanished species' free
            # energy shifted by RT ln(lambda), which cancels around the cycle, so
            # closure holds in the child's units unchanged (tcat-reduce vanish).
            selector = np.zeros(n_free)
            if step["forward_index"] is not None:
                selector[step["forward_index"]] = 1.0
            selector[step["reverse_index"]] = -1.0
        elif (step["reversible"] and step["forward_index"] is not None and step["forward_index"] < n_free
              and step["reverse_index"] is None and getattr(mech, "quasi_steady", None)
              and not (step.get("constraint") and step["constraint"]["kind"] == "thermodynamic_closure")):
            # the same, with the REVERSE term as the unit
            selector = np.zeros(n_free)
            selector[step["forward_index"]] = 1.0
        else:
            continue  # a derived slot is an output here, not an equation
        gas_stoich, delta_nu = _step_gas_terms(step)
        gas_g, gas_sigma = reaction_gibbs(gas_stoich, temperature_K)
        rows_a.append(_adsorbate_row(step, n_ads))
        rows_l.append(selector)
        offsets_c.append(gas_g + delta_nu * RT * LN10 * log10_pressure_ratio)
        sigmas_c.append(gas_sigma)
        equation_steps.append(step)

    if closure_steps and not rows_a:
        raise ValueError(
            f"{mech.spec_id}: every reversible step is constrained, so no fitted "
            "equilibrium constant determines the adsorbate free energies and "
            "there is nothing to close against."
        )

    if rows_a:
        a = np.vstack(rows_a)
        selectors = np.vstack(rows_l)
        c = np.asarray(offsets_c)
        a_pinv = np.linalg.pinv(a)

    derived_names, weights, offsets, sigma_tables = [], [], [], []
    for step in closure_steps:
        row = _adsorbate_row(step, n_ads)
        residual = row - row @ a_pinv @ a
        if np.linalg.norm(residual) > 1e-9:
            undetermined = [name for name, r in zip(mech.adsorbates, residual)
                            if abs(r) > 1e-9]
            raise ValueError(
                f"{mech.spec_id}: step {step['name']!r} cannot be closed -- its "
                f"dG needs the free energy of {undetermined}, which no "
                "unconstrained reversible step determines. Free a step involving "
                "those adsorbates, or fit this step's reverse constant."
            )

        gas_stoich, delta_nu = _step_gas_terms(step)
        gas_g, gas_sigma = reaction_gibbs(gas_stoich, temperature_K)

        # dG_j = row @ G_ads + gas_g;  G_ads = a_pinv @ (-RT*ln10*(selectors@x) - c)
        # log10 K_x,j = -dG_j/(RT*ln10) - dnu_j*log10(P/P0)
        # log10 k_rev_j = log10 k_fwd_j - log10 K_x,j
        coeff = row @ a_pinv                       # (n_eq,)
        w = np.zeros(n_free)
        equilibrated = bool(step["constraint"].get("equilibrated"))
        if step["forward_index"] is not None:
            # log10 k_rev = log10 k_fwd - log10 K: the forward term
            w[step["forward_index"]] = 1.0
            sign = 1.0
        elif not equilibrated:
            # the forward is a species limit's UNIT reference: log10 k_fwd = 0 in
            # the child's units, so log10 k_rev = -log10 K
            sign = 1.0
        else:
            # a closure-equilibrated step: the derived slot IS log10 K
            sign = -1.0
        w -= coeff @ selectors                     # from the adsorbate solve
        constant = ((-coeff @ c + gas_g) / (RT * LN10)
                    + delta_nu * log10_pressure_ratio)
        if sign < 0:
            w = -w
            constant = -constant

        # Table-only sigma: the gas terms enter through c (via coeff) and
        # through gas_g directly; species sigmas are independent across the
        # equations only if no species repeats, which is not guaranteed -- so
        # propagate per SPECIES, not per equation.
        sensitivity: dict[str, float] = {}
        for eq_index, eq_step in enumerate(equation_steps):
            eq_gas, _ = _step_gas_terms(eq_step)
            for species, nu in eq_gas.items():
                sensitivity[species] = (sensitivity.get(species, 0.0)
                                        - coeff[eq_index] * nu)
        for species, nu in gas_stoich.items():
            sensitivity[species] = sensitivity.get(species, 0.0) + nu
        sigma_g = np.sqrt(sum(
            (weight * gas_gibbs_sigma(species, temperature_K)) ** 2
            for species, weight in sensitivity.items()))

        # The mechanism already named this slot ("k_4~closure" -- the ~closure
        # suffix keeps a derived constant from ever being mistaken for a fitted
        # one in a report); read the name off the slot rather than re-deriving
        # it here, so the two can never disagree.
        slot = step["equilibrium_index"] if (step["forward_index"] is None and equilibrated) else step["reverse_index"]
        derived_names.append(mech.derived_names[slot - n_free])
        weights.append(w)
        offsets.append(constant)
        sigma_tables.append(sigma_g / (RT * LN10))

    # Derived denominator constants: a ratio or product of two slots, each a
    # free constant (a unit vector) or a derived one (its row above). Affine in
    # the free log10 constants, like everything else here.
    by_name = {name: (w, c0, sg) for name, w, c0, sg in zip(derived_names, weights, offsets, sigma_tables)}
    for term in mech.derived_terms:
        parts = []
        for of in term["of"]:
            if of in mech.constant_names:
                unit = np.zeros(n_free); unit[mech.constant_names.index(of)] = 1.0
                parts.append((unit, 0.0, 0.0))
            elif of in by_name:
                parts.append(by_name[of])
            else:
                raise ValueError(
                    f"{mech.spec_id}: derived constant {term['name']!r} names {of!r}, which is "
                    "neither a free constant nor a closure-derived one")
        (w0, c0, s0), (w1, c1, s1) = parts
        signs = (1.0, -1.0) if term["kind"] == "ratio" else (1.0, 1.0)
        w = signs[0] * w0 + signs[1] * w1
        c0_ = signs[0] * c0 + signs[1] * c1
        sg = float(np.sqrt(s0 ** 2 + s1 ** 2))
        derived_names.append(term["name"]); weights.append(w); offsets.append(c0_); sigma_tables.append(sg)
        by_name[term["name"]] = (w, c0_, sg)
    if tuple(derived_names) != tuple(mech.derived_names):
        raise RuntimeError(f"closure_map emitted {derived_names} but the mechanism packs {mech.derived_names}")

    return ClosureMap(
        derived_names=tuple(derived_names),
        weights=np.vstack(weights),
        offsets=np.asarray(offsets),
        sigma_tables_log10=np.asarray(sigma_tables),
        # with no closure step the adsorbate free energies are not determined here
        adsorbate_transform=-(a_pinv @ selectors) if rows_a else np.zeros((n_ads, n_free)),
        adsorbate_offsets=-(a_pinv @ c) if rows_a else np.full(n_ads, np.nan),
        temperature_K=float(temperature_K),
        pressure_Pa=float(pressure_Pa),
        source=SOURCE_TAG,
    )


def derived_constants_report(mech, result, *,
                             pressure_Pa: float = AMBIENT_PRESSURE_PA) -> list[dict]:
    """The closure-derived constants of one fit, each with an interval.

    This is the number the deck promised: a closure constant computed rather
    than fitted, arriving with an uncertainty instead of the zero a pinned
    value carries. Two contributions, reported separately: the fit's (through
    the covariance of the constants the closure combines) and the tables'
    (which no kinetic data can shrink).
    """
    cmap = closure_map(mech, result.temperature_K, pressure_Pa=pressure_Pa)
    if cmap is None:
        return []
    x = np.asarray(result.log10_k, dtype=float)
    cov = np.asarray(result.covariance, dtype=float)[:mech.n_constants,
                                                     :mech.n_constants]
    out = []
    for name, w, c0, sig_t in zip(cmap.derived_names, cmap.weights,
                                  cmap.offsets, cmap.sigma_tables_log10):
        value = float(c0 + w @ x)
        var_fit = float(w @ cov @ w)
        out.append({
            "name": name,
            "log10_value": value,
            "stderr_fit_decades": float(np.sqrt(max(var_fit, 0.0))),
            "stderr_tables_decades": float(sig_t),
            "stderr_total_decades": float(np.sqrt(max(var_fit, 0.0) + sig_t**2)),
            "temperature_K": result.temperature_K,
            "source": cmap.source,
        })
    return out


def adsorbate_free_energies(mech, result, *,
                            pressure_Pa: float = AMBIENT_PRESSURE_PA) -> list[dict]:
    """The adsorbate formation free energies one fit implies, with intervals.

    G_ads is relative to the gas-phase species and a bare site at the run
    temperature, on the tables' 1 bar standard state -- i.e. the adsorption
    free energy ladder the fitted equilibrium constants carry implicitly, made
    explicit and anchored to the gas thermochemistry. These are FITTED
    quantities wearing thermodynamic units; comparing one against an
    independently measured adsorption enthalpy is a check on the mechanism.
    """
    cmap = closure_map(mech, result.temperature_K, pressure_Pa=pressure_Pa)
    if cmap is None:
        raise ValueError(
            f"{mech.spec_id} has no thermodynamic_closure step; without the gas "
            "anchor the fitted K's determine only free-energy DIFFERENCES."
        )
    RT_LN10 = mech.gas_constant * result.temperature_K * LN10
    x = np.asarray(result.log10_k, dtype=float)
    cov = np.asarray(result.covariance, dtype=float)[:mech.n_constants,
                                                     :mech.n_constants]
    out = []
    for name, t_row, g0 in zip(mech.adsorbates, cmap.adsorbate_transform,
                               cmap.adsorbate_offsets):
        value = float(g0 + RT_LN10 * (t_row @ x))
        var = float((RT_LN10**2) * (t_row @ cov @ t_row))
        out.append({
            "adsorbate": name,
            "G_formation_J_per_mol": value,
            "stderr_J_per_mol": float(np.sqrt(max(var, 0.0))),
            "temperature_K": result.temperature_K,
        })
    return out


def adsorbate_thermochemistry(mech, results, *,
                              pressure_Pa: float = AMBIENT_PRESSURE_PA) -> list[dict]:
    """Fitted dH_ads and dS_ads per adsorbate, from a campaign's temperatures.

    G(T) = dH - T*dS: a weighted linear regression of the per-run adsorbate
    free energies against temperature. This is the deliverable the closure
    workstream promised -- the adsorbate enthalpies and entropies are fitted
    from the kinetics, anchored to gas-phase tables, and arrive with intervals.
    Fewer than three temperatures with finite uncertainty returns nothing for
    that adsorbate rather than a two-point line wearing a regression's clothes.
    """
    per_run = [adsorbate_free_energies(mech, r, pressure_Pa=pressure_Pa)
               for r in results]
    out = []
    for j, name in enumerate(mech.adsorbates):
        rows = [(res.temperature_K, run[j]["G_formation_J_per_mol"],
                 run[j]["stderr_J_per_mol"])
                for res, run in zip(results, per_run)
                if np.isfinite(run[j]["stderr_J_per_mol"])
                and run[j]["stderr_J_per_mol"] > 0]
        if len(rows) < 3:
            continue
        T = np.array([r[0] for r in rows])
        g = np.array([r[1] for r in rows])
        w = 1.0 / np.array([r[2] for r in rows]) ** 2
        W = w.sum()
        t_bar, g_bar = (w * T).sum() / W, (w * g).sum() / W
        sxx = (w * (T - t_bar) ** 2).sum()
        if sxx <= 0:
            continue
        slope = (w * (T - t_bar) * (g - g_bar)).sum() / sxx
        intercept = g_bar - slope * t_bar
        dof = max(len(rows) - 2, 1)
        chi2 = float((w * (g - (intercept + slope * T)) ** 2).sum()) / dof
        slope_se = np.sqrt(chi2 / sxx)
        intercept_se = np.sqrt(chi2 * (1.0 / W + t_bar**2 / sxx))
        out.append({
            "adsorbate": name,
            "dH_kJ_per_mol": intercept / 1000.0,
            "dH_stderr_kJ_per_mol": intercept_se / 1000.0,
            "dS_J_per_mol_K": -slope,
            "dS_stderr_J_per_mol_K": slope_se,
            "n_temperatures": len(rows),
        })
    return out


# ----------------------------------------------------------------------------
# Extending a free constants vector by the closure. Moved here from the axial
# fitter on 2026-09-08: it is thermodynamics (which basis's closure applies, and
# an affine map in log10 space), and the simultaneous transcription in this same
# library needed it -- a kinetics module importing the fitter was the dependency
# pointing the wrong way. `closure_map` above is what it builds on.
# ----------------------------------------------------------------------------

def _make_mf_extend(mech, temperature_K):
    cmap = closure_map(mech, temperature_K)
    if cmap is None:
        return None
    import jax.numpy as jnp

    def extend_log10(log10_free):
        return jnp.log10(jnp.clip(cmap.extend_log10(log10_free), 1e-300, None))

    return extend_log10

def _pp_closure_extend(mech, temperature_K: float, pressure_Pa: float):
    """Extend free constants with the closed ones, on the PARTIAL-PRESSURE basis.

    `thermo.closure_map` speaks the mole-fraction basis. Rather than deriving a
    second closure from scratch -- and risking a silent algebra divergence -- the
    free constants are converted mf<->pp around the existing map: k_mf = k_pp * P
    for every constant whose rate multiplies a gas activity, unchanged otherwise.
    The conversion of each DERIVED constant is applied the same way on the way
    out. Verified against the reference model's own saved equilibrium constant and
    closed reverse constant before anything fits with it.
    """
    import copy

    import jax.numpy as jnp

    from tcat_kinetics import mechanism as _mech_mod

    # closure_map refuses a partial-pressure mechanism outright (it computes on
    # the mole-fraction basis). Build the mole-fraction TWIN of this mechanism --
    # same steps, same closure structure, different units on the constants -- and
    # convert around it. The twin never leaves this function.
    document = copy.deepcopy(mech.document)
    document["mechanism"]["activity_basis"] = "mole_fraction"
    twin = _mech_mod.from_document(document)
    cmap = closure_map(twin, temperature_K, pressure_Pa=pressure_Pa)
    if cmap is None:
        return None

    gas_order = np.zeros(mech.n_slots)
    for step in mech.steps:
        if step["gas_reactant"] is not None:
            gas_order[step["forward_index"]] = 1.0
        if step["reverse_index"] is not None and step["gas_product"] is not None:
            gas_order[step["reverse_index"]] = 1.0
    log10_p = float(np.log10(pressure_Pa))
    to_mf = jnp.asarray(gas_order[:mech.n_constants] * log10_p)
    from_mf = jnp.asarray(gas_order * log10_p)

    def extend_log10(log10_k_free_pp):
        # ClosureMap.extend_log10 returns LINEAR constants; recover logs safely.
        full_mf = cmap.extend_log10(log10_k_free_pp + to_mf)
        return jnp.log10(jnp.clip(full_mf, 1e-300, None)) - from_mf

    return extend_log10

def closure_extend(mech, temperature_K: float, pressure_Pa: float):
    """Free log10 constants -> the FULL slot vector, closure included, or None.

    The one place that decides which basis's closure applies. It was two copies
    of the same conditional at two call sites; the simultaneous transcription is
    the third caller and a third copy is how the two bases drift apart.

    The returned map is AFFINE in log10 space, in both bases, and that is a
    property callers may rely on: `ClosureMap` is affine by construction (the
    adsorbate solve is linear in the log-K's) and the partial-pressure wrapper
    only adds and subtracts constant column shifts around it.
    """
    if not mech.derived_names:
        return None
    if mech.activity_basis == "partial_pressure":
        return _pp_closure_extend(mech, temperature_K, pressure_Pa)
    return _make_mf_extend(mech, temperature_K)

